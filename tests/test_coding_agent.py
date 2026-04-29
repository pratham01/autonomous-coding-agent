"""
Test script for CodingAgent
"""

import logging
import sys
import os

# Add project root to path
sys.path.append(os.getcwd())

from src.agents.coding_agent import CodingAgent
from src.agents.p2p_agent import ExecutionResult

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_coding_agent():
    print("Initializing CodingAgent...")
    agent = CodingAgent()
    
    # Test task 1: Code generation
    print("\n--- Task 1: Code Generation ---")
    task1 = "Write a Python function to calculate the Fibonacci sequence up to n terms."
    print(f"Request: {task1}")
    
    result1 = agent.execute(task1)
    if result1.success:
        print("\nResponse:")
        print(result1.content)
        print(f"\nModel used: {result1.metadata.get('model')}")
    else:
        print(f"\nError: {result1.error}")

    # Test task 2: Debugging
    print("\n--- Task 2: Debugging ---")
    task2 = """Fix the following Python code:
def calculate_average(numbers):
    total = sum(numbers)
    return total / len(numbers)

print(calculate_average([]))
"""
    print(f"Request: {task2}")
    
    result2 = agent.execute(task2)
    if result2.success:
        print("\nResponse:")
        print(result2.content)
        print(f"\nModel used: {result2.metadata.get('model')}")
    else:
        print(f"\nError: {result2.error}")

if __name__ == "__main__":
    test_coding_agent()
