"""
Autonomous Agent - Truly autonomous AI agent that dynamically creates plans and agents
"""

from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
import logging
import uuid
import json

from src.core.multi_llm_client import MultiLLMClient, ModelRole
from src.core.event_bus import get_event_bus, EventType

logger = logging.getLogger(__name__)


@dataclass
class AgentCapability:
    """Dynamic capability that can be created"""
    name: str
    description: str
    can_fetch: bool = False      # Can fetch external data
    can_analyze: bool = False    # Can analyze data
    can_code: bool = False      # Can write code
    can_search: bool = False     # Can search
    can_scrape: bool = False    # Can scrape web
    can_summarize: bool = False  # Can summarize
    can_compare: bool = False   # Can compare
    can_report: bool = False     # Can generate reports


@dataclass
class DynamicAgent:
    """A dynamically created agent"""
    id: str
    name: str
    purpose: str
    capabilities: List[AgentCapability]
    system_prompt: str
    created_at: float = field(default_factory=lambda: datetime.now().timestamp())
    state: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "purpose": self.purpose,
            "capabilities": [
                {"name": c.name, "description": c.description}
                for c in self.capabilities
            ],
            "created_at": self.created_at
        }


@dataclass
class ExecutionStep:
    """A single step in the execution plan"""
    id: str
    description: str
    agent_purpose: str
    required_capabilities: List[str]
    depends_on: List[str] = field(default_factory=list)
    status: str = "pending"  # pending, running, completed, failed
    result: Any = None
    error: Optional[str] = None
    execution_time: float = 0.0


@dataclass
class AgentPlan:
    """Execution plan created dynamically by the agent"""
    id: str
    task: str
    analysis: str  # LLM's analysis of the task
    steps: List[ExecutionStep] = field(default_factory=list)
    created_at: float = field(default_factory=lambda: datetime.now().timestamp())
    metadata: Dict[str, Any] = field(default_factory=dict)


class AutonomousAgent:
    """
    A truly autonomous agent that:
    1. Analyzes tasks and creates dynamic plans
    2. Creates agents on-the-fly based on needs
    3. Executes plans with reflection
    4. Improves itself over time
    """

    def __init__(
        self,
        name: str = "autonomous_agent",
        llm_client: Optional[MultiLLMClient] = None
    ):
        self.id = f"agent_{uuid.uuid4().hex[:8]}"
        self.name = name
        self.llm_client = llm_client or MultiLLMClient()

        # Multi-model manager for selecting best model
        from src.multi_model_manager import model_manager
        self.model_manager = model_manager

        # Agent registry for specialized agents
        from src.agents.agent_registry import agent_registry
        self.registry = agent_registry

        # Dynamically created agents for current task
        self.created_agents: List[DynamicAgent] = []

        # Workspace
        from pathlib import Path
        self.workspace_root = Path("./workspace")
        self.workspace_root.mkdir(parents=True, exist_ok=True)

        # Execution history
        self.execution_history: List[Dict[str, Any]] = []

        # Self-improvement module
        self._improvement_enabled = True

        # Track capabilities needed vs available
        self._capability_check_results = []
        self.event_bus = get_event_bus()

    def _apply_improvements(self):
        """Check for and apply pending improvements from self-improver"""
        try:
            from src.agents.self_improver import self_improver
            improvements = self_improver.get_pending_improvements(self.name)
            
            for imp in improvements:
                if imp.improvement_type == "prompt":
                    logger.info(f"[{self.name}] Applying prompt improvement: {imp.description}")
                    # In a real system, we'd use LLM to merge this into system_prompt
                    # For now, we'll append the improved value as a guideline
                    if imp.improved_value not in self.system_prompt:
                        self.system_prompt += f"\n\n## Auto-Improvement Suggestion:\n{imp.improved_value}"
                    self_improver.apply_improvement(imp.id)
                elif imp.improvement_type == "strategy":
                    logger.info(f"[{self.name}] Applying strategy improvement: {imp.description}")
                    self_improver.apply_improvement(imp.id)
        except Exception as e:
            logger.warning(f"Failed to apply improvements: {e}")

    async def execute(self, task: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Execute a task autonomously using the OODA loop:
        - Observe: Analyze the task
        - Orient: Create a plan
        - Decide: Determine agent structure
        - Act: Execute and reflect
        """
        import time
        start_time = time.time()
        
        # Apply any pending improvements before starting
        if self._improvement_enabled:
            self._apply_improvements()

        logger.info(f"[{self.name}] Starting autonomous execution: {task[:100]}...")
        execution_id = str(uuid.uuid4())

        # Shared state for all agents in this execution
        shared_state = {
            "task": task,
            "context": context or {},
            "results": {},
            "start_time": start_time,
            "execution_id": execution_id,
        }
        self.event_bus.emit(
            EventType.TASK_RECEIVED,
            {"task": task, "agent": self.name, "phase": "observe"},
            source=self.name,
            correlation_id=execution_id,
        )

        try:
            # Phase 1: OBSERVE - Analyze the task
            analysis = await self._observe(task, context)
            logger.info(f"[{self.name}] Analysis: {analysis[:200]}...")

            # Phase 2: ORIENT - Create dynamic plan
            plan = await self._orient(task, analysis, context)
            logger.info(f"[{self.name}] Created plan with {len(plan.steps)} steps")

            # Phase 3: DECIDE - Determine agent structure
            self._decide(plan)
            logger.info(f"[{self.name}] Spawned {len(self.created_agents)} dynamic agents")

            # Phase 4: ACT - Execute the plan
            result = await self._act(plan, shared_state)

            # Phase 4.5: SYNTHESIZE - Create a final answer
            logger.info(f"[{self.name}] Synthesizing final answer...")
            final_content = await self._synthesize(task, plan, result)
            result["content"] = final_content

            # Phase 5: REFLECT - Learn from execution
            await self._reflect(task, plan, result)

            execution_time = time.time() - start_time
            loaded_plugins = []
            try:
                from src.core.plugin_system import get_plugin_system
                loaded_plugins = get_plugin_system().list_plugins()
            except Exception:
                loaded_plugins = []
            tool_inventory = []
            try:
                from src.core.tool_registry import get_tool_registry
                tool_inventory = [
                    {
                        "name": tool.name,
                        "category": tool.category.value,
                        "source": tool.source,
                    }
                    for tool in get_tool_registry().list_tools()
                ]
            except Exception:
                tool_inventory = []
            self.event_bus.emit(
                EventType.TASK_COMPLETED,
                {
                    "task": task,
                    "success": result.get("success", False),
                    "execution_time": execution_time,
                    "steps_executed": result.get("metadata", {}).get("steps_executed", 0),
                },
                source=self.name,
                correlation_id=execution_id,
            )

            return {
                "success": result.get("success", False),
                "content": result.get("content", ""),
                "plan": {
                    "id": plan.id,
                    "analysis": analysis,
                    "steps": [
                        {
                            "id": s.id,
                            "description": s.description,
                            "depends_on": s.depends_on,
                            "status": s.status,
                            "execution_time": s.execution_time,
                            "agent_id": next((a.id for a in self.created_agents if a.state.get("step_id") == s.id), None),
                            "result": str(s.result)[:200] if s.result else None
                        }
                        for s in plan.steps
                    ]
                },
                "agents_created": [a.to_dict() for a in self.created_agents],
                "execution_time": execution_time,
                "metadata": {
                    **result.get("metadata", {}),
                    "execution_id": execution_id,
                    "plugins_loaded": loaded_plugins,
                    "registered_agent_types": self.registry.list_agent_types(),
                    "tool_inventory": tool_inventory,
                    "lifecycle": ["observe", "orient", "decide", "act", "reflect"],
                }
            }

        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"[{self.name}] Execution failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self.event_bus.emit(
                EventType.TASK_FAILED,
                {"task": task, "error": str(e), "execution_time": execution_time},
                source=self.name,
                correlation_id=execution_id,
            )
            return {
                "success": False,
                "content": f"Error: {str(e)}",
                "execution_time": execution_time,
                "error": str(e)
            }

    async def _observe(self, task: str, context: Optional[Dict[str, Any]]) -> str:
        """Analyze and understand the task"""
        self.event_bus.emit(
            EventType.TASK_PLANNING,
            {"phase": "observe", "message": "Analyzing task and context"},
            source=self.name,
        )
        prompt = f"""You are an autonomous AI agent. Analyze this task and understand what needs to be done.

Task: {task}

Context: {json.dumps(context) if context else "None"}

Analyze thoroughly:
1. What is the goal?
2. What information is needed?
3. What capabilities are required?
4. What are the steps to achieve this?

Provide a detailed analysis."""

        # Use an executor for sync LLM call
        import asyncio
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: self.llm_client.generate_response(
                prompt=prompt,
                system_prompt="You are a task analysis agent. Analyze tasks thoroughly and break them down.",
                model_role=ModelRole.REASONING,
                fallback=True
            )
        )

        return result.get("content", "")

    async def _orient(self, task: str, analysis: str, context: Optional[Dict[str, Any]]) -> AgentPlan:
        """Create a dynamic execution plan following the 5-phase model (Claude Code style)"""
        self.event_bus.emit(
            EventType.TASK_PLANNING,
            {"phase": "orient", "message": "Creating 5-phase execution plan"},
            source=self.name,
        )
        prompt = f"""Based on this task analysis, create a detailed execution plan following the Claude Code 5-phase model:

1. DISCOVER: Explore codebase, search documentation, onboard & setup.
2. DESIGN: Plan project, develop tech specs, define architecture.
3. BUILD: Implement code, write and execute tests, create commits.
4. DEPLOY: Automate CI/CD, configure environments, manage deployments.
5. SUPPORT & SCALE: Debug errors, large-scale refactor, monitor usage.

Task: {task}
Analysis: {analysis}

Create a step-by-step plan. For each step specify:
1. What needs to be done
2. What capability/agent is needed
3. What it depends on (list step IDs, or empty if it can run in parallel)

Format as JSON:
{{
  "steps": [
    {{
      "id": "step_1",
      "description": "...",
      "agent_purpose": "...",
      "required_capabilities": ["..."],
      "depends_on": []
    }}
  ]
}}

Only respond with valid JSON, no other text."""

        import asyncio
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: self.llm_client.generate_response(
                prompt=prompt,
                system_prompt="You are a planning agent. Create detailed execution plans in JSON format.",
                model_role=ModelRole.REASONING,
                fallback=True
            )
        )

        try:
            # Try to parse JSON from response
            content = result.get("content", "")
            # Extract JSON from response
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            plan_data = json.loads(content.strip())
            steps = []
            for step_data in plan_data.get("steps", []):
                # Infer capabilities if missing
                caps = step_data.get("required_capabilities", [])
                raw_desc = step_data.get("description", "")
                raw_purpose = step_data.get("agent_purpose", "")
                
                if not caps:
                    desc = raw_desc.lower()
                    purpose = raw_purpose.lower()
                    combined = desc + " " + purpose
                    
                    # Infer from keywords - comprehensive list
                    code_keywords = ["file", "write", "create", "read", "code", "program", "script", "python", "content", "text", "string", "generate", "output", "save", "document", "print", "loop", "repeat", "word", "times", "fill", "calculate", "math", "sqrt", "root", "square"]
                    search_keywords = ["search", "find", "lookup", "google", "web"]
                    fetch_keywords = ["fetch", "get", "download", "scrape", "url", "http"]
                    
                    if any(k in combined for k in code_keywords):
                        caps = ["code"]
                    elif any(k in combined for k in search_keywords):
                        caps = ["search"]
                    elif any(k in combined for k in fetch_keywords):
                        caps = ["fetch"]
                    else:
                        caps = ["analyze"]  # default
                
                steps.append(ExecutionStep(
                    id=step_data.get("id", f"step_{len(steps)+1}"),
                    description=step_data.get("description", ""),
                    agent_purpose=step_data.get("agent_purpose", ""),
                    required_capabilities=caps,
                    depends_on=step_data.get("depends_on", [])
                ))

            return AgentPlan(
                id=str(uuid.uuid4()),
                task=task,
                analysis=analysis,
                steps=steps
            )

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Failed to parse plan JSON: {e}, creating smart fallback plan")
            # Smart fallback: infer capabilities from task description
            task_lower = task.lower()
            fallback_caps = ["analyze"]
            if any(k in task_lower for k in ["file", "write", "create", "code", "python", "script", "calculate", "math", "sqrt", "root", "square", "program"]):
                fallback_caps = ["code"]
            elif any(k in task_lower for k in ["search", "find", "lookup"]):
                fallback_caps = ["search"]
            elif any(k in task_lower for k in ["fetch", "get", "download", "url", "http"]):
                fallback_caps = ["fetch"]
            
            return AgentPlan(
                id=str(uuid.uuid4()),
                task=task,
                analysis=analysis,
                steps=[
                    ExecutionStep(
                        id="step_1",
                        description=task,
                        agent_purpose="Execute the task",
                        required_capabilities=fallback_caps
                    )
                ]
            )

    def _decide(self, plan: AgentPlan):
        """Dynamically create agents based on plan"""
        self.created_agents.clear()
        self.event_bus.emit(
            EventType.TASK_PLANNING,
            {"phase": "decide", "message": "Selecting and creating subagents", "steps": len(plan.steps)},
            source=self.name,
        )

        # Create a unique agent for each step
        for step in plan.steps:
            agent = self._create_agent_for_step(step)
            self.created_agents.append(agent)
            logger.info(f"[{self.name}] Created agent: {agent.name} for {step.description}")
            # Get specialized_type from metadata or state
            specialized_type = None
            if hasattr(agent, 'metadata') and agent.metadata:
                specialized_type = agent.metadata.get("specialized_type")
            elif hasattr(agent, 'state') and agent.state:
                specialized_type = agent.state.get("specialized_type")
            self.event_bus.emit(
                EventType.AGENT_CREATED,
                {
                    "agent_id": agent.id,
                    "agent_name": agent.name,
                    "purpose": agent.purpose,
                    "step_id": step.id,
                    "specialized_type": specialized_type,
                },
                source=self.name,
            )

    def _create_agent_for_step(self, step: ExecutionStep) -> DynamicAgent:
        """Create a dynamic agent for a specific step, preferring specialized agents"""
        agent_id = f"agent_{uuid.uuid4().hex[:8]}"

        # Look for specialized agent types in registry that match required capabilities
        best_agent_type = None
        
        # Helper to check if text contains any of the keywords
        def contains_any(text, keywords):
            return any(k in text.lower() for k in keywords)
        
        # First try to match from explicit capabilities
        for cap_name in step.required_capabilities:
            try:
                from src.agents.p2p_agent import AgentCapability as P2PCap
                
                # Check for file/code keywords in capability name
                if contains_any(cap_name, ["file", "write", "create", "read", "code", "program", "script", "python"]):
                    matching_types = self.registry.find_agents_by_capability(P2PCap.CODE)
                    if matching_types and "coding_engineer" in matching_types:
                        best_agent_type = "coding_engineer"
                        break
                # Check for search keywords
                elif contains_any(cap_name, ["search", "find", "lookup", "google", "web"]):
                    matching_types = self.registry.find_agents_by_capability(P2PCap.SEARCH)
                    if matching_types:
                        best_agent_type = "researcher" if "researcher" in matching_types else matching_types[0]
                        break
                # Check for fetch keywords
                elif contains_any(cap_name, ["fetch", "scrape", "get", "download", "url"]):
                    matching_types = self.registry.find_agents_by_capability(P2PCap.FETCH)
                    if matching_types:
                        best_agent_type = "researcher" if "researcher" in matching_types else matching_types[0]
                        break
            except (ValueError, ImportError):
                continue
        
        # If no match from capabilities, infer from step description
        if not best_agent_type:
            desc = step.description.lower()
            purpose = step.agent_purpose.lower()
            combined = desc + " " + purpose
            try:
                from src.agents.p2p_agent import AgentCapability as P2PCap
                
                code_keywords = ["file", "write", "create", "read", "code", "program", "script", "python", "content", "text", "string", "generate", "output", "save", "document", "print", "loop", "repeat", "word", "times", "fill", "calculate", "math", "sqrt", "root", "square", "number"]
                if contains_any(combined, code_keywords):
                    matching_types = self.registry.find_agents_by_capability(P2PCap.CODE)
                    if matching_types and "coding_engineer" in matching_types:
                        best_agent_type = "coding_engineer"
                elif contains_any(combined, ["search", "find", "lookup", "google", "web"]):
                    matching_types = self.registry.find_agents_by_capability(P2PCap.SEARCH)
                    if matching_types:
                        best_agent_type = "researcher" if "researcher" in matching_types else matching_types[0]
                elif contains_any(combined, ["fetch", "scrape", "get", "download", "url", "http"]):
                    matching_types = self.registry.find_agents_by_capability(P2PCap.FETCH)
                    if matching_types:
                        best_agent_type = "researcher" if "researcher" in matching_types else matching_types[0]
            except (ValueError, ImportError):
                pass

        # Build capabilities based on requirements
        capabilities = []
        for cap_name in step.required_capabilities:
            capabilities.append(AgentCapability(
                name=cap_name,
                description=f"Capability for: {step.description}"
            ))

        # Create system prompt for this agent
        system_prompt = f"""You are a specialized agent created dynamically to complete a specific task.

Your purpose: {step.agent_purpose}
Your task: {step.description}

You have these capabilities: {', '.join(step.required_capabilities)}

Correlation & Context:
You are part of a larger plan. Results from previous steps are available in your context.
Work collaboratively with other agents by observing their results.

Complete your task thoroughly and report back with results."""

        # If we found a specialized agent type, spawn the real agent from registry
        if best_agent_type:
            try:
                instance = self.registry.spawn_agent(
                    best_agent_type,
                    initial_state={
                        "step_id": step.id, 
                        "purpose": step.agent_purpose, 
                        "specialized_type": best_agent_type,
                        "workspace_root": str(self.workspace_root)
                    }
                )
                if instance and instance.agent_object:
                    # Return the real agent instance instead of generic DynamicAgent
                    real_agent = instance.agent_object
                    # Ensure it has the needed attributes
                    real_agent.id = agent_id
                    real_agent.purpose = step.agent_purpose
                    real_agent.state = {"step_id": step.id, "specialized_type": best_agent_type}
                    logger.info(f"[Agent Create] Using real agent: {type(real_agent).__name__} for {step.id}")
                    return real_agent
            except Exception as e:
                logger.warning(f"Failed to spawn {best_agent_type}, falling back to DynamicAgent: {e}")

        # Fallback: Create generic DynamicAgent
        return DynamicAgent(
            id=agent_id,
            name=f"dynamic_{step.id}",
            purpose=step.agent_purpose,
            capabilities=capabilities,
            system_prompt=system_prompt,
            state={"step_id": step.id},
            metadata={}
        )

    async def _act(self, plan: AgentPlan, shared_state: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the plan using dynamic or specialized agents, supporting parallel execution"""
        import time
        import asyncio

        results = []
        all_success = True
        llm_usage = {}
        step_batches = []
        
        # Track which steps are completed
        completed_steps = set()
        pending_steps = list(plan.steps)
        
        while pending_steps:
            # Find steps that can be executed now (no dependencies or dependencies met)
            executable_steps = [
                s for s in pending_steps 
                if not s.depends_on or all(dep in completed_steps for dep in s.depends_on)
            ]
            
            if not executable_steps:
                # Deadlock detection
                logger.error(f"[{self.name}] Deadlock detected in plan execution! Remaining steps: {[s.id for s in pending_steps]}")
                break
                
            # Execute executable steps in parallel
            logger.info(f"[{self.name}] Executing {len(executable_steps)} steps in parallel: {[s.id for s in executable_steps]}")
            step_batches.append([s.id for s in executable_steps])
            self.event_bus.emit(
                EventType.TASK_EXECUTING,
                {
                    "phase": "act",
                    "parallel_batch": [s.id for s in executable_steps],
                    "message": f"Executing {len(executable_steps)} steps in parallel",
                },
                source=self.name,
            )
            
            tasks = [self._execute_step(step, shared_state) for step in executable_steps]
            step_results = await asyncio.gather(*tasks)
            
            for step, res in zip(executable_steps, step_results):
                results.append(res)
                if not res.get("success"):
                    all_success = False
                
                completed_steps.add(step.id)
                pending_steps.remove(step)
                
                # Update LLM usage tracking
                agent_id = res.get("agent_id")
                if agent_id:
                    llm_usage[agent_id] = res.get("model_used", "unknown")

        # Combine results in original plan order
        ordered_results = []
        for plan_step in plan.steps:
            res = next((r for r in results if r.get("step_id") == plan_step.id), None)
            if res:
                ordered_results.append(res)

        combined_content = "\n\n".join([
            f"Step {r['step_id']} ({r.get('agent_name', 'agent')}):\n{r['result']}"
            for r in ordered_results if r.get("result")
        ])

        return {
            "success": all_success,
            "content": combined_content,
            "results": ordered_results,
            "metadata": {
                "steps_executed": len(results),
                "all_success": all_success,
                "llm_usage": llm_usage,
                "execution_mode": "parallel",
                "step_batches": step_batches,
            }
        }

    async def _execute_step(self, step: ExecutionStep, shared_state: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single step asynchronously"""
        import time
        import asyncio
        step_start = time.time()
        step.status = "running"
        
        logger.info(f"[{self.name}] Step {step.id} started")
        
        try:
            # Find the agent for this step
            agent = next((a for a in self.created_agents if a.state.get("step_id") == step.id), None)
            
            if agent:
                # Check both metadata and state for specialized_type
                specialized_type = agent.metadata.get("specialized_type") if hasattr(agent, 'metadata') else None
                if not specialized_type and hasattr(agent, 'state'):
                    specialized_type = agent.state.get("specialized_type")
                self.event_bus.emit(
                    EventType.AGENT_STARTED,
                    {
                        "agent_id": agent.id,
                        "agent_name": agent.name,
                        "step_id": step.id,
                        "specialized_type": specialized_type,
                    },
                    source=self.name,
                )
                
                # Enrich context with previous results for correlation
                context = shared_state.get("context", {}).copy()
                context["previous_results"] = shared_state.get("results", {})
                
                logger.info(f"[{self.name}] Executing step {step.id}, agent type: {type(agent).__name__}, specialized_type: {specialized_type}")
                logger.info(f"[{self.name}] Agent has execute: {hasattr(agent, 'execute')}, has tool_registry: {hasattr(agent, 'tool_registry')}")
                
                if specialized_type:
                    logger.info(f"[{self.name}] Using specialized agent: {specialized_type} for {step.id}")
                    
                    # If agent is already a real agent instance (CodingEngineer, MediaAgent), use it directly
                    if hasattr(agent, 'execute') and hasattr(agent, 'tool_registry'):
                        logger.info(f"[{self.name}] Agent {agent.id} has ReAct loop, executing directly")
                        loop = asyncio.get_event_loop()
                        exec_result = await loop.run_in_executor(
                            None,
                            lambda: agent.execute(step.description, context)
                        )
                    else:
                        # Spawn new instance from registry
                        spec = self.registry.get_agent_spec(specialized_type)
                        import inspect
                        factory_args = inspect.signature(spec.factory).parameters
                        if "workspace_root" in factory_args:
                            agent_instance = spec.factory(workspace_root=str(self.workspace_root))
                        else:
                            agent_instance = spec.factory()
                        
                        loop = asyncio.get_event_loop()
                        exec_result = await loop.run_in_executor(
                            None,
                            lambda: agent_instance.execute(step.description, context)
                        )
                    
                    step.result = exec_result.content
                    step.status = "completed" if exec_result.success else "failed"
                    model_used = exec_result.metadata.get("model", "unknown")
                    success = exec_result.success
                else:
                    # Generic dynamic agent
                    model_role = self._select_model_for_step(step)
                    
                    # Add current results to prompt for better correlation
                    enriched_prompt = f"{step.description}\n\nRelated Context from other agents:\n{json.dumps(shared_state.get('results', {}), indent=2)}"

                    loop = asyncio.get_event_loop()
                    result = await loop.run_in_executor(
                        None,
                        lambda: self.llm_client.generate_response(
                            prompt=enriched_prompt,
                            system_prompt=agent.system_prompt,
                            model_role=model_role,
                            fallback=True
                        )
                    )

                    model_used = result.get("model", "llama3:latest")
                    step.result = result.get("content", "")
                    step.status = "completed" if result.get("success") else "failed"
                    success = result.get("success", False)

                # Store result in shared state for correlation
                shared_state["results"][step.id] = {
                    "purpose": step.agent_purpose,
                    "result": step.result[:500] if isinstance(step.result, str) else step.result
                }
                
                step.execution_time = time.time() - step_start
                self.event_bus.emit(
                    EventType.AGENT_COMPLETED,
                    {
                        "agent_id": agent.id,
                        "agent_name": agent.name,
                        "step_id": step.id,
                        "success": success,
                        "execution_time": step.execution_time,
                        "model_used": model_used,
                        "specialized_type": specialized_type,
                    },
                    source=self.name,
                )
                return {
                    "step_id": step.id,
                    "agent_id": agent.id,
                    "agent_name": agent.name,
                    "result": step.result,
                    "status": step.status,
                    "success": success,
                    "model_used": model_used,
                    "execution_time": step.execution_time,
                    "depends_on": step.depends_on,
                    "specialized_type": specialized_type,
                }
            else:
                # Fallback execution
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: self.llm_client.generate_response(
                        prompt=step.description,
                        system_prompt="You are a task execution agent.",
                        model_role=ModelRole.REASONING
                    )
                )
                step.result = result.get("content", "")
                step.status = "completed"
                model_used = result.get("model", "unknown")
                step.execution_time = time.time() - step_start
                return {
                    "step_id": step.id,
                    "result": step.result,
                    "status": step.status,
                    "success": result.get("success", False),
                    "model_used": model_used
                }

        except Exception as e:
            step.status = "failed"
            step.error = str(e)
            step.execution_time = time.time() - step_start
            logger.error(f"[{self.name}] Step {step.id} execution error: {e}")
            self.event_bus.emit(
                EventType.AGENT_ERROR,
                {"step_id": step.id, "error": str(e), "execution_time": step.execution_time},
                source=self.name,
            )
            return {
                "step_id": step.id,
                "success": False,
                "error": str(e)
            }

    def _select_model_for_step(self, step: ExecutionStep) -> ModelRole:
        """Select appropriate LLM model based on step complexity and capabilities"""
        desc = step.description.lower()

        # Check if task can be handled
        can_handle, reason = self.model_manager.can_handle_task(desc)
        if not can_handle:
            self._capability_check_results.append({
                "step": step.description,
                "can_handle": False,
                "reason": reason
            })
            logger.warning(f"[{self.name}] Cannot handle: {reason}")

        # Use multi-model manager to select best model
        model_config = self.model_manager.select_model_for_task(desc)

        # Map to ModelRole for backward compatibility
        if model_config.source.value == "ollama":
            if "code" in model_config.capabilities:
                return ModelRole.CODE
            elif "creative" in model_config.capabilities:
                return ModelRole.CREATIVE
            else:
                return ModelRole.REASONING

        return ModelRole.DEFAULT

    def _check_capabilities(self, task: str) -> Dict[str, Any]:
        """Check if system can handle the task requirements"""
        can_handle, reason = self.model_manager.can_handle_task(task)

        return {
            "can_handle": can_handle,
            "reason": reason,
            "available_sources": [s.value for s in self.model_manager.available_sources]
        }

    async def _synthesize(self, task: str, plan: AgentPlan, result: Dict[str, Any]) -> str:
        """Combine execution results into a final coherent answer"""
        self.event_bus.emit(
            EventType.TASK_EXECUTING,
            {"phase": "synthesize", "message": "Combining results into final answer"},
            source=self.name,
        )

        # Get all step results
        steps_data = []
        for res in result.get("results", []):
            steps_data.append({
                "step": res.get("step_id"),
                "agent": res.get("agent_name"),
                "result": res.get("result", "")[:1000] # Limit size for synthesis
            })

        prompt = f"""Task: {task}

Execution Plan & Results:
{json.dumps(steps_data, indent=2)}

Please synthesize these results into a final, comprehensive answer for the user. 
If there were errors, acknowledge them and provide the best possible response with available info.
Keep the answer clear, professional, and directly addressing the original task."""

        import asyncio
        loop = asyncio.get_event_loop()
        synth_result = await loop.run_in_executor(
            None,
            lambda: self.llm_client.generate_response(
                prompt=prompt,
                system_prompt="You are a synthesis assistant. Combine multiple agent results into a single coherent answer.",
                model_role=ModelRole.REASONING,
                fallback=True
            )
        )

        return synth_result.get("content", "Failed to synthesize results.")

    async def _reflect(self, task: str, plan: AgentPlan, result: Dict[str, Any]):
        """Learn from execution for self-improvement - FEEDBACK LOOP"""
        if not self._improvement_enabled:
            return

        # Record execution history
        self.execution_history.append({
            "task": task,
            "plan_id": plan.id,
            "steps_count": len(plan.steps),
            "agents_created": len(self.created_agents),
            "success": result.get("success", False),
            "llm_usage": result.get("metadata", {}).get("llm_usage", {}),
            "timestamp": datetime.now().timestamp()
        })

        # Feedback Loop: After each execution, analyze and improve
        if len(self.execution_history) >= 2:
            feedback = await self._generate_feedback(task, plan, result)
            logger.info(f"[{self.name}] Feedback: {feedback}")

    async def _generate_feedback(self, task: str, plan: AgentPlan, result: Dict[str, Any]) -> str:
        """Generate feedback and improvement suggestions"""
        success = result.get("success", False)
        execution_time = sum(s.execution_time for s in plan.steps)
        llm_usage = result.get("metadata", {}).get("llm_usage", {})

        # Use LLM to analyze and suggest improvements
        prompt = f"""Analyze this execution and provide feedback:

Task: {task}
Success: {success}
Steps: {len(plan.steps)}
Agents: {len(self.created_agents)}
LLMs Used: {llm_usage}
Execution Time: {execution_time:.2f}s

Provide:
1. What worked well?
2. What could be improved?
3. Any specific suggestions?

Return as a short feedback summary."""

        try:
            import asyncio
            loop = asyncio.get_event_loop()
            feedback_result = await loop.run_in_executor(
                None,
                lambda: self.llm_client.generate_response(
                    prompt=prompt,
                    system_prompt="You are a self-improvement assistant. Analyze executions and provide constructive feedback.",
                    model_role=ModelRole.REASONING,
                    temperature=0.5
                )
            )

            if feedback_result.get("success"):
                return feedback_result.get("content", "")[:200]
        except:
            pass

        return "Feedback: Consider using faster models for simple tasks."

    def get_feedback_loop_stats(self) -> Dict[str, Any]:
        """Get feedback loop statistics"""
        if not self.execution_history:
            return {"total_executions": 0, "success_rate": 0, "feedback_applied": 0}

        recent = self.execution_history[-20:]
        success_count = sum(1 for e in recent if e.get("success", False))

        return {
            "total_executions": len(self.execution_history),
            "success_rate": (success_count / len(recent) * 100) if recent else 0,
            "recent_success_count": success_count,
            "avg_steps": sum(e.get("steps_count", 0) for e in recent) / len(recent) if recent else 0
        }

    def get_state(self) -> Dict[str, Any]:
        """Get current agent state"""
        return {
            "id": self.id,
            "name": self.name,
            "created_agents": len(self.created_agents),
            "execution_history_count": len(self.execution_history)
        }


# Global autonomous agent instance
_autonomous_agent = None


def get_autonomous_agent() -> AutonomousAgent:
    """Get or create the global autonomous agent"""
    global _autonomous_agent
    if _autonomous_agent is None:
        _autonomous_agent = AutonomousAgent()
    return _autonomous_agent


async def execute_autonomously(task: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Quick async function to execute a task autonomously"""
    agent = get_autonomous_agent()
    return await agent.execute(task, context)