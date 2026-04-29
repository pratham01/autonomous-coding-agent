"""
Task Analyzer - Analyzes tasks for complexity and determines execution plan
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import logging
import re

from src.core.multi_llm_client import MultiLLMClient, ModelRole
from src.agents.agent_registry import AgentRegistry, AgentCapability

logger = logging.getLogger(__name__)


class TaskComplexity(Enum):
    """Complexity levels for tasks"""
    SIMPLE = "simple"           # Single agent, straightforward
    MODERATE = "moderate"       # Few subagents, some coordination
    COMPLEX = "complex"         # Multiple subagents, significant coordination
    VERY_COMPLEX = "very_complex"  # Many agents, complex orchestration


@dataclass
class SubTask:
    """A subtask to be executed by a specific agent"""
    id: str
    description: str
    agent_type: str
    required_capability: Optional[AgentCapability] = None
    depends_on: List[str] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    priority: int = 1  # 1 = highest


@dataclass
class ExecutionPlan:
    """Complete execution plan for a task"""
    original_task: str
    complexity: TaskComplexity
    suggested_model_role: ModelRole
    sub_tasks: List[SubTask] = field(default_factory=list)
    requires_iteration: bool = False
    iteration_count: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_task": self.original_task,
            "complexity": self.complexity.value,
            "model_role": self.suggested_model_role.value,
            "sub_tasks": [
                {
                    "id": st.id,
                    "description": st.description,
                    "agent_type": st.agent_type,
                    "depends_on": st.depends_on
                }
                for st in self.sub_tasks
            ],
            "requires_iteration": self.requires_iteration,
            "iteration_count": self.iteration_count
        }


class TaskAnalyzer:
    """
    Analyzes tasks to determine complexity and create execution plans.
    Performs iterative analysis to refine understanding.
    """

    # Keywords that indicate different task requirements
    COMPLEXITY_KEYWORDS = {
        TaskComplexity.SIMPLE: [
            "what is", "tell me", "get", "fetch single", "find one"
        ],
        TaskComplexity.MODERATE: [
            "compare", "analyze", "find top", "list", "summarize"
        ],
        TaskComplexity.COMPLEX: [
            "trending topics", "research", "comprehensive", "full report"
        ],
        TaskComplexity.VERY_COMPLEX: [
            "multiple sources", "cross-reference", "detailed analysis"
        ]
    }

    # Keywords that indicate need for specific agents
    AGENT_KEYWORDS = {
        "github": AgentCapability.FETCH,
        "github trending": AgentCapability.SCRAPE,
        "reddit": AgentCapability.FETCH,
        "subreddit": AgentCapability.SCRAPE,
        "analyze": AgentCapability.ANALYZE,
        "compare": AgentCapability.COMPARE,
        "report": AgentCapability.REPORT,
        "summarize": AgentCapability.SUMMARIZE,
        "search": AgentCapability.SEARCH,
    }

    def __init__(
        self,
        llm_client: Optional[MultiLLMClient] = None,
        registry: Optional[AgentRegistry] = None
    ):
        self.llm_client = llm_client or MultiLLMClient()
        self.registry = registry

    def analyze(
        self,
        task: str,
        max_iterations: int = 2
    ) -> ExecutionPlan:
        """
        Analyze a task and create an execution plan.

        Args:
            task: The task description
            max_iterations: Maximum refinement iterations

        Returns:
            ExecutionPlan with sub-tasks and configuration
        """
        logger.info(f"Analyzing task: {task[:100]}...")

        # Initial analysis
        plan = self._initial_analysis(task)

        # Refine through iteration if needed
        if plan.requires_iteration or plan.complexity in [TaskComplexity.COMPLEX, TaskComplexity.VERY_COMPLEX]:
            plan = self._refine_analysis(task, plan, max_iterations)

        logger.info(f"Task analysis complete: complexity={plan.complexity.value}, subtasks={len(plan.sub_tasks)}")
        return plan

    def _initial_analysis(self, task: str) -> ExecutionPlan:
        """Perform initial task analysis"""
        task_lower = task.lower()

        # Determine complexity
        complexity = self._determine_complexity(task_lower)

        # Determine model role based on complexity
        model_role = self._determine_model_role(complexity)

        # Identify required sub-tasks
        sub_tasks = self._identify_subtasks(task_lower)

        # Check if iteration is needed
        requires_iteration = len(sub_tasks) > 2 or complexity in [
            TaskComplexity.COMPLEX,
            TaskComplexity.VERY_COMPLEX
        ]

        plan = ExecutionPlan(
            original_task=task,
            complexity=complexity,
            suggested_model_role=model_role,
            sub_tasks=sub_tasks,
            requires_iteration=requires_iteration,
            iteration_count=2 if requires_iteration else 1
        )

        return plan

    def _determine_complexity(self, task_lower: str) -> TaskComplexity:
        """Determine task complexity based on keywords"""
        # Check for very complex indicators first
        for keyword in self.COMPLEXITY_KEYWORDS[TaskComplexity.VERY_COMPLEX]:
            if keyword in task_lower:
                return TaskComplexity.VERY_COMPLEX

        # Check for complex indicators
        for keyword in self.COMPLEXITY_KEYWORDS[TaskComplexity.COMPLEX]:
            if keyword in task_lower:
                return TaskComplexity.COMPLEX

        # Check for moderate indicators
        for keyword in self.COMPLEXITY_KEYWORDS[TaskComplexity.MODERATE]:
            if keyword in task_lower:
                return TaskComplexity.MODERATE

        # Default to simple
        return TaskComplexity.SIMPLE

    def _determine_model_role(self, complexity: TaskComplexity) -> ModelRole:
        """Determine appropriate model role for complexity level"""
        role_mapping = {
            TaskComplexity.SIMPLE: ModelRole.FAST,
            TaskComplexity.MODERATE: ModelRole.DEFAULT,
            TaskComplexity.COMPLEX: ModelRole.REASONING,
            TaskComplexity.VERY_COMPLEX: ModelRole.REASONING
        }
        return role_mapping.get(complexity, ModelRole.DEFAULT)

    def _identify_subtasks(self, task_lower: str) -> List[SubTask]:
        """Identify required sub-tasks based on task content"""
        sub_tasks = []
        task_id_counter = 1

        # Check for GitHub-related tasks
        if "github" in task_lower or "repo" in task_lower:
            sub_tasks.append(SubTask(
                id=f"task_{task_id_counter}",
                description="Fetch GitHub trending repositories",
                agent_type="github_fetcher",
                required_capability=AgentCapability.FETCH,
                priority=1
            ))
            task_id_counter += 1

        # Check for Reddit-related tasks
        if "reddit" in task_lower or "subreddit" in task_lower:
            sub_tasks.append(SubTask(
                id=f"task_{task_id_counter}",
                description="Fetch Reddit trending posts",
                agent_type="reddit_fetcher",
                required_capability=AgentCapability.FETCH,
                priority=1
            ))
            task_id_counter += 1

        # Check for analysis tasks
        if "compare" in task_lower or "analyze" in task_lower:
            sub_tasks.append(SubTask(
                id=f"task_{task_id_counter}",
                description="Analyze and compare data from multiple sources",
                agent_type="analyzer",
                required_capability=AgentCapability.ANALYZE,
                priority=2
            ))
            task_id_counter += 1

        # Check for report/summary tasks
        if "report" in task_lower or "summarize" in task_lower or "summary" in task_lower:
            sub_tasks.append(SubTask(
                id=f"task_{task_id_counter}",
                description="Generate comprehensive report",
                agent_type="reporter",
                required_capability=AgentCapability.REPORT,
                priority=3
            ))
            task_id_counter += 1

        # If no specific subtasks identified, check for trending topics pattern
        if not sub_tasks and ("trending" in task_lower or "top 10" in task_lower or "top" in task_lower):
            # Default to trying GitHub and Reddit for trending topics
            if self.registry:
                available = self.registry.list_agent_types()
                agent_names = [a["name"] for a in available]

                if "github_fetcher" in agent_names:
                    sub_tasks.append(SubTask(
                        id=f"task_{task_id_counter}",
                        description="Fetch trending content from source",
                        agent_type="github_fetcher",
                        required_capability=AgentCapability.FETCH,
                        priority=1
                    ))
                    task_id_counter += 1

                if "analyzer" in agent_names:
                    sub_tasks.append(SubTask(
                        id=f"task_{task_id_counter}",
                        description="Analyze and compile results",
                        agent_type="analyzer",
                        required_capability=AgentCapability.ANALYZE,
                        priority=2
                    ))

        # Add dependency relationships
        if len(sub_tasks) > 1:
            for i in range(1, len(sub_tasks)):
                sub_tasks[i].depends_on = [sub_tasks[0].id]

        return sub_tasks

    def _refine_analysis(
        self,
        task: str,
        plan: ExecutionPlan,
        max_iterations: int
    ) -> ExecutionPlan:
        """
        Refine the analysis through iterative LLM calls.
        This helps understand complex tasks better.
        """
        logger.info(f"Refining analysis with {max_iterations} iterations")

        # Use LLM to better understand the task
        refinement_prompt = f"""Analyze this task and identify what specific subtasks are needed:

Task: {task}

Current plan complexity: {plan.complexity.value}
Current subtasks: {[st.description for st in plan.sub_tasks]}

What additional subtasks might be needed? What agents should handle each part?
Respond with a brief list of subtasks needed, if any."""

        try:
            result = self.llm_client.generate_response(
                prompt=refinement_prompt,
                system_prompt="You are a task planning assistant. Analyze tasks and break them into subtasks.",
                model_role=ModelRole.REASONING,
                fallback=True
            )

            if result.get("success"):
                # Parse the response to potentially add more subtasks
                # For now, we'll just log it
                logger.debug(f"LLM refinement suggestion: {result.get('content', '')[:200]}")

                # If we found useful suggestions, could update sub_tasks here
                # For now, keep the initial analysis

        except Exception as e:
            logger.warning(f"Analysis refinement failed: {e}")

        # Increase iteration count for complex tasks
        if plan.complexity in [TaskComplexity.COMPLEX, TaskComplexity.VERY_COMPLEX]:
            plan.iteration_count = min(max_iterations, 3)

        return plan

    def analyze_and_plan(self, task: str) -> ExecutionPlan:
        """
        Convenience method - analyze and return execution plan.
        Alias for analyze() for clarity.
        """
        return self.analyze(task)

    def get_required_agents(self, plan: ExecutionPlan) -> List[str]:
        """Get list of required agent types from execution plan"""
        return list(set(st.agent_type for st in plan.sub_tasks))

    def validate_plan(self, plan: ExecutionPlan) -> Tuple[bool, List[str]]:
        """
        Validate that the plan can be executed with available agents.

        Returns:
            Tuple of (is_valid, list of errors)
        """
        errors = []

        if not plan.sub_tasks:
            errors.append("No subtasks defined")
            return False, errors

        if not self.registry:
            return True, []  # Can't validate without registry

        available_types = [t["name"] for t in self.registry.list_agent_types()]

        for sub_task in plan.sub_tasks:
            if sub_task.agent_type not in available_types:
                errors.append(f"Unknown agent type: {sub_task.agent_type}")

        # Check for circular dependencies
        checked = set()
        for sub_task in plan.sub_tasks:
            for dep in sub_task.depends_on:
                if dep == sub_task.id:
                    errors.append(f"Circular dependency: {dep}")
                checked.add(dep)

        return len(errors) == 0, errors