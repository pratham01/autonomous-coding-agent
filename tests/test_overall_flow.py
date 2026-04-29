#!/usr/bin/env python3
"""
Test the overall flow of the multi-agent system including self-improvement.
"""

import sys
import os
import asyncio
import time

# Add the directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

async def test_flow():
    from src.ai_native.main_agent import get_main_agent
    from src.agents.self_improver import self_improver
    from src.core.event_bus import get_event_bus, EventType
    
    main_agent = get_main_agent()
    bus = get_event_bus()
    
    # Listener for real-time progress
    def on_event(event):
        if event.type == EventType.TASK_EXECUTING:
            msg = event.data.get('message', '')
            phase = event.data.get('phase', '')
            print(f"  ⏳ [{phase}] {msg}")
        elif event.type == EventType.AGENT_STARTED:
            name = event.data.get('agent_name', '')
            print(f"  🤖 Agent {name} started...")
        elif event.type == EventType.TOOL_USED:
            tool = event.data.get('tool_name', '')
            print(f"  🛠️  Using tool: {tool}")

    bus.subscribe(EventType.TASK_EXECUTING, on_event)
    bus.subscribe(EventType.AGENT_STARTED, on_event)
    bus.subscribe(EventType.TOOL_USED, on_event)

    print("\n" + "="*60)
    print("🚀 STARTING OVERALL FLOW TEST (Terminal)")
    print("="*60 + "\n")

    tasks = [
        "What are the top 3 tech news today? Use web_search.",
        "Create a file 'hello_auto.py' that prints a greeting.",
        "Research current AI trends and summarize them.",
        "Check stats and suggest improvements."
    ]

    for i, task in enumerate(tasks):
        print(f"\n[{i+1}/{len(tasks)}] Task: {task}")
        start = time.time()
        
        try:
            # Setting a generous timeout for local Ollama
            result = await main_agent.execute(task)
            elapsed = time.time() - start
            
            print(f"\n  ✅ Success: {result.get('success', False)}")
            print(f"  ⏱️  Time: {elapsed:.2f}s")
            
            # Check for improvements in metadata
            meta = result.get('metadata', {})
            pending = meta.get('pending_improvements', [])
            if pending:
                print(f"  ✨ IMPROVEMENTS GENERATED: {len(pending)}")
                for imp in pending:
                    print(f"    - [{imp['type']}] {imp['description']}")
            
            # Check stats
            stats = self_improver.get_agent_stats("self_improving_main_agent")
            if stats:
                print(f"  📊 Global Stats: {stats['successful_executions']}/{stats['total_executions']} tasks completed")
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
        
        print("-" * 40)
        await asyncio.sleep(1)

    print("\n" + "="*60)
    print("✅ TEST COMPLETED")
    print("="*60 + "\n")

if __name__ == "__main__":
    try:
        asyncio.run(test_flow())
    except KeyboardInterrupt:
        print("\nTest stopped by user.")
