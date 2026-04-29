#!/usr/bin/env python3
import asyncio
import sys
import os

# Add the directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

async def test_dynamic_creation():
    from src.ai_native.main_agent import get_main_agent
    from src.core.event_bus import get_event_bus, EventType
    
    main_agent = get_main_agent()
    bus = get_event_bus()
    
    print("\n" + "="*60)
    print("🧪 TESTING DYNAMIC AGENT REGISTRATION")
    print("="*60 + "\n")

    # Listener for real-time progress
    def on_event(event):
        if event.type == EventType.TOOL_USED:
            tool = event.data.get('tool_name', '')
            if tool == 'register_dynamic_agent':
                print(f"  ✨ [SUCCESS] Agent registered: {event.data.get('arguments', {}).get('name')}")
            else:
                print(f"  🛠️  Using tool: {tool}")
        elif event.type == EventType.AGENT_STARTED:
            print(f"  🤖 Agent {event.data.get('agent_name')} started...")

    bus.subscribe(EventType.TOOL_USED, on_event)
    bus.subscribe(EventType.AGENT_STARTED, on_event)

    # Task that requires registering a new agent
    task = "Register a new specialized agent called 'crypto_expert' that can explain blockchain concepts, then use it to explain what a smart contract is."
    
    print(f"Task: {task}\n")
    
    try:
        result = await main_agent.execute(task)
        print(f"\nFinal Result Success: {result.get('success')}")
        print(f"Final Content: {result.get('content')[:300]}...")
        
        # Verify it exists in registry now
        from src.agents.agent_registry import agent_registry
        spec = agent_registry.get_agent_spec('crypto_expert')
        if spec:
            print(f"\n✅ VERIFIED: 'crypto_expert' is now a permanent part of the registry.")
            print(f"   Description: {spec.description}")
        else:
            print(f"\n❌ FAILED: 'crypto_expert' not found in registry.")
            
    except Exception as e:
        print(f"❌ Error during test: {e}")

if __name__ == "__main__":
    asyncio.run(test_dynamic_creation())
