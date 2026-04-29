#!/usr/bin/env python3
import asyncio
import sys
import os
import json

# Add the directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

async def test_manual_registration():
    from src.core.tool_registry import get_tool_registry
    from src.agents.agent_registry import agent_registry
    
    registry = get_tool_registry()
    
    print("\n" + "="*60)
    print("🧪 TESTING DYNAMIC AGENT REGISTRATION TOOL")
    print("="*60 + "\n")

    # Call the tool directly to verify it works
    print("Step 1: Calling register_dynamic_agent tool...")
    result = await registry.invoke_async(
        "register_dynamic_agent",
        {
            "name": "test_agent_alpha",
            "description": "A test agent for dynamic verification",
            "system_prompt": "You are a test agent.",
            "capabilities": ["search", "analyze"]
        },
        invoked_by="test_script"
    )
    
    print(f"Result: {json.dumps(result, indent=2)}")
    
    # Check agent registry
    print("\nStep 2: Checking agent_registry...")
    spec = agent_registry.get_agent_spec("test_agent_alpha")
    
    if spec:
        print(f"✅ SUCCESS: 'test_agent_alpha' found in registry!")
        print(f"   Capabilities: {[c.value for c in spec.capabilities]}")
        
        # Step 3: Spawn it
        print("\nStep 3: Spawning the new agent...")
        instance = agent_registry.spawn_agent("test_agent_alpha")
        if instance:
            print(f"✅ SUCCESS: Spawned instance {instance.id}")
            print(f"   System Prompt: {instance.agent_object.system_prompt}")
        else:
            print("❌ FAILED: Could not spawn instance")
    else:
        print("❌ FAILED: Agent type not registered")

if __name__ == "__main__":
    from src.core.builtin_tools import register_builtin_tools
    register_builtin_tools()
    asyncio.run(test_manual_registration())
