"""
Coding Agent - Specialized in writing, debugging, and explaining code.
Uses specialized coding models via Ollama.
"""

from typing import Dict, List, Optional, Any
import logging
from src.agents.p2p_agent import P2PAgent, AgentCapability, ExecutionResult
from src.core.multi_llm_client import ModelRole

logger = logging.getLogger(__name__)

class CodingAgent(P2PAgent):
    """
    An agent specialized in coding tasks.
    It uses models preferred for code generation and provides 
    utilities for formatting and explaining code.
    """

    def __init__(
        self, 
        name: str = "coding_wizard",
        description: str = "Specialized agent for code generation, debugging, and explanation.",
        llm_client: Optional[Any] = None
    ):
        system_prompt = """You are a highly skilled Senior Software Engineer and Coding Assistant.
Your goal is to help users write clean, efficient, and well-documented code.

Capabilities:
1. Generate high-quality code in various programming languages (Python, JavaScript, TypeScript, Go, etc.).
2. Debug existing code and provide clear explanations of the fixes.
3. Refactor code for better readability, performance, and maintainability.
4. Explain complex technical concepts and algorithms in simple terms.
5. Provide best practices and architectural advice.

Guidelines:
- Always include comments in your code.
- Follow industry-standard naming conventions and style guides (e.g., PEP 8 for Python).
- If the request is ambiguous, ask for clarification.
- Provide examples of how to use the generated code.
- Focus on security and performance.
"""
        super().__init__(
            name=name,
            description=description,
            system_prompt=system_prompt,
            capabilities=[AgentCapability.CODE, AgentCapability.ANALYZE, AgentCapability.SUMMARIZE],
            llm_client=llm_client
        )
        self.model_role = ModelRole.CODE

    def execute(self, task: str, context: Optional[Dict[str, Any]] = None) -> ExecutionResult:
        """
        Execute a coding task with preference for coding models.
        """
        import time
        start_time = time.time()
        
        logger.info(f"CodingAgent {self.id} executing coding task: {task[:100]}...")
        
        # Check if task is about debugging or explaining
        task_lower = task.lower()
        if any(word in task_lower for word in ["debug", "error", "fix", "not working"]):
            # Add specific guidance for debugging
            task = f"DEBUGGING TASK:\n{task}\n\nPlease identify the issue, provide the fix, and explain what was wrong."
        elif any(word in task_lower for word in ["explain", "how does", "what is"]):
            # Add specific guidance for explanation
            task = f"EXPLANATION TASK:\n{task}\n\nPlease provide a clear, step-by-step explanation."

        # Build prompt with context
        full_prompt = self._build_prompt(task, context)
        
        # Call LLM with CODE role
        result = self.llm_client.generate_response(
            prompt=full_prompt,
            system_prompt=self.system_prompt,
            model_role=self.model_role,
            fallback=True
        )
        
        execution_time = time.time() - start_time
        
        exec_result = ExecutionResult(
            agent_id=self.id,
            success=result.get("success", False),
            content=result.get("content", ""),
            metadata={
                "model": result.get("model"),
                "model_role": self.model_role.value,
                "task": task,
                "context_provided": bool(context)
            },
            error=result.get("error"),
            execution_time=execution_time
        )
        
        self._execution_history.append(exec_result)
        return exec_result

    def format_code(self, code: str, language: str) -> str:
        """Utility to format code blocks for display"""
        return f"```{language}\n{code}\n```"
