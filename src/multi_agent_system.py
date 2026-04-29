"""
Multi-Agent System - Autonomous multi-agent coordination system
Truly autonomous: dynamically creates plans and agents based on task requirements
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import logging
import uuid
import time

from src.core.multi_llm_client import MultiLLMClient
from src.ai_native import get_main_agent

logger = logging.getLogger(__name__)


@dataclass
class TaskResult:
    """Final result from executing a task"""
    task_id: str
    original_task: str
    success: bool
    content: Any
    execution_time: float
    plan: Optional[Dict[str, Any]] = None
    agents_created: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "original_task": self.original_task,
            "success": self.success,
            "content": self.content,
            "execution_time": self.execution_time,
            "plan": self.plan,
            "agents_created": self.agents_created,
            "metadata": self.metadata
        }


class MultiAgentSystem:
    """
    Truly autonomous multi-agent system.
    Instead of pre-registered agents, this system:
    1. Analyzes any task
    2. Dynamically creates a plan
    3. Spawns agents as needed
    4. Executes and reflects
    """

    def __init__(self, enable_self_improvement: bool = True):
        # Use the self-improving main agent as the top-level orchestrator
        self.autonomous_agent = get_main_agent()
        self.llm_client = MultiLLMClient()

        # Configuration
        self.enable_self_improvement = enable_self_improvement

        logger.info("Initialized Autonomous Multi-Agent System")

    async def execute_task(
        self,
        task: str,
        context: Optional[Dict[str, Any]] = None,
        return_plan: bool = True
    ) -> TaskResult:
        """
        Execute a task using the autonomous agent.
        The agent will dynamically create its own plan and agents.
        """
        task_id = str(uuid.uuid4())[:8]
        start_time = time.time()

        logger.info(f"=== Starting task {task_id}: {task[:100]} ===")

        try:
            # Use the self-improving main agent to execute
            result = await self.autonomous_agent.execute(task, context)

            execution_time = time.time() - start_time

            task_result = TaskResult(
                task_id=task_id,
                original_task=task,
                success=result.get("success", False),
                content=result.get("content", ""),
                execution_time=execution_time,
                plan=result.get("plan") if return_plan else None,
                agents_created=result.get("agents_created", []),
                metadata=result.get("metadata", {})
            )

            logger.info(f"=== Task {task_id} completed in {execution_time:.2f}s, success={task_result.success} ===")

            return task_result

        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Task {task_id} failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return TaskResult(
                task_id=task_id,
                original_task=task,
                success=False,
                content=f"Error: {str(e)}",
                execution_time=execution_time,
                metadata={"error": str(e)}
            )

    def list_capabilities(self) -> List[Dict[str, Any]]:
        """List available capabilities (dynamic, not fixed agents)"""
        return [
            {"name": "fetch", "description": "Fetch external data"},
            {"name": "analyze", "description": "Analyze and process data"},
            {"name": "search", "description": "Search for information"},
            {"name": "scrape", "description": "Scrape web content"},
            {"name": "summarize", "description": "Summarize content"},
            {"name": "compare", "description": "Compare multiple items"},
            {"name": "report", "description": "Generate reports"},
            {"name": "code", "description": "Write or analyze code"},
        ]

    def get_agent_stats(self) -> Dict[str, Any]:
        """Get statistics about the autonomous agent"""
        state = self.autonomous_agent.get_state()
        return {
            "total_executions": len(self.autonomous_agent.execution_history),
            "capabilities": self.list_capabilities(),
            "agent_state": state
        }

    def cleanup(self) -> None:
        """Clean up resources"""
        self.autonomous_agent.created_agents.clear()
        logger.info("Cleaned up multi-agent system")


# Convenience function
async def execute(task: str, **kwargs) -> TaskResult:
    """Quick execute function"""
    system = MultiAgentSystem()
    return await system.execute_task(task, **kwargs)