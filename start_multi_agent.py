#!/usr/bin/env python3
"""
Multi-Agent System Launcher
Quick way to start and test the multi-agent system
"""

import sys
import os

# Add the offline_tutor directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def check_ollama():
    """Check if Ollama is running and has models"""
    try:
        import ollama
        client = ollama.Client()
        models = client.list()
        available = [m["name"] for m in models.get("models", [])]

        if not available:
            print("⚠️  No Ollama models found!")
            print("   Run: ollama pull llama3:latest")
            return False

        print(f"✓ Ollama running with models: {available}")
        return True

    except Exception as e:
        print(f"✗ Ollama not running: {e}")
        print("   Start with: ollama serve")
        return False


def test_system():
    """Test the multi-agent system"""
    print("\n" + "="*50)
    print("Testing Multi-Agent System")
    print("="*50 + "\n")

    from src.multi_agent_system import MultiAgentSystem

    system = MultiAgentSystem()

    # List agents
    print("Available agents:")
    for agent in system.list_agents():
        print(f"  • {agent['name']}: {agent['description']}")
        print(f"    Capabilities: {agent['capabilities']}")
    print()

    # Test 1: Simple task
    print("Test 1: Simple task")
    print("-" * 30)
    result = system.execute_task("What is artificial intelligence?")
    print(f"Success: {result.success}")
    print(f"Time: {result.execution_time:.2f}s")
    print(f"Response: {result.content[:200]}...")
    print()

    # Test 2: Trending topics (complex)
    print("Test 2: Trending Topics (Complex)")
    print("-" * 30)
    result = system.execute_task("Fetch top 5 trending topics from GitHub", return_plan=True)
    print(f"Success: {result.success}")
    print(f"Time: {result.execution_time:.2f}s")

    if result.plan:
        print(f"Complexity: {result.plan.get('complexity')}")
        print("Subtasks:")
        for st in result.plan.get('sub_tasks', []):
            print(f"  - {st.get('description')} ({st.get('agent_type')})")

    print(f"\nResponse:\n{result.content}")
    print()

    print("="*50)
    print("All tests completed!")
    print("="*50)


def interactive_mode():
    """Run in interactive mode"""
    print("\n" + "="*50)
    print("Multi-Agent System - Interactive Mode")
    print("="*50)
    print("Type 'quit' or 'exit' to stop\n")

    from src.multi_agent_system import MultiAgentSystem

    system = MultiAgentSystem()

    while True:
        try:
            task = input("You: ").strip()

            if task.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            if not task:
                continue

            result = system.execute_task(task)
            print(f"\nAgent: {result.content}\n")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}\n")


def main():
    """Main launcher"""
    if len(sys.argv) > 1:
        if sys.argv[1] == "--test":
            if check_ollama():
                test_system()
        elif sys.argv[1] == "--interactive" or sys.argv[1] == "-i":
            if check_ollama():
                interactive_mode()
        else:
            print(f"Unknown option: {sys.argv[1]}")
            print("Usage: python start_multi_agent.py [--test|--interactive|-i]")
    else:
        # Default: check Ollama and run test
        if check_ollama():
            test_system()


if __name__ == "__main__":
    main()