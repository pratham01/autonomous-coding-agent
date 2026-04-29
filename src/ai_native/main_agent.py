"""
Self-improving main agent for the AI-native app architecture.

This orchestrator sits above the autonomous execution agent and ensures
that each run is recorded, analyzed, and fed back into improvement loops.
"""

from datetime import datetime
import uuid
from typing import Any, Dict, Optional

from src.autonomous_agent import AutonomousAgent, get_autonomous_agent
from src.agents.self_improver import ExecutionRecord, SelfImprover, self_improver
from src.core.agent_evolution import AgentEvolution, get_agent_evolution
from src.ai_native.skills import get_skill_registry


class SelfImprovingMainAgent:
    """Top-level orchestrator for AI-native execution."""

    def __init__(
        self,
        autonomous_agent: Optional[AutonomousAgent] = None,
        improver: Optional[SelfImprover] = None,
        evolution: Optional[AgentEvolution] = None,
    ) -> None:
        self.autonomous_agent = autonomous_agent or get_autonomous_agent()
        self.improver = improver or self_improver
        self.evolution = evolution or get_agent_evolution()
        self.skill_registry = get_skill_registry()
        self.id = "self_improving_main_agent"
        self.name = "self_improving_main_agent"

    async def execute(self, task: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run the task and feed the result back into self-improvement systems."""
        context = context or {}
        recommended_skills = self.skill_registry.recommend_skills(task, context)

        result = await self.autonomous_agent.execute(task, context)

        metadata = result.setdefault("metadata", {})
        metadata.update({
            "main_agent": self.name,
            "recommended_skills": recommended_skills,
            "architecture_mode": "ai_native",
            "execution_pattern": "main-agent -> skills -> task-specific agents -> tools/plugins",
        })

        model_used = "unknown"
        llm_usage = metadata.get("llm_usage", {})
        if llm_usage:
            model_used = next(iter(llm_usage.values()))

        self.improver.record_execution(
            ExecutionRecord(
                id=str(uuid.uuid4()),
                timestamp=datetime.now().timestamp(),
                task=task,
                agent_type=self.name,
                success=result.get("success", False),
                content=result.get("content", ""),
                error=result.get("error"),
                execution_time=result.get("execution_time", 0.0),
                model_used=model_used,
                iterations=len(result.get("plan", {}).get("steps", [])) or 1,
                metadata={
                    "recommended_skills": recommended_skills,
                    "execution_id": metadata.get("execution_id"),
                },
            )
        )

        self.evolution.record_execution(
            agent_type=self.name,
            success=result.get("success", False),
            execution_time=result.get("execution_time", 0.0),
            model=model_used,
        )

        improvements = self.improver.analyze_and_improve(self.name, min_samples=2)
        metadata["pending_improvements"] = [
            {
                "id": improvement.id,
                "type": improvement.improvement_type,
                "description": improvement.description,
                "impact": improvement.success_impact,
            }
            for improvement in improvements
        ]

        return result


_main_agent: Optional[SelfImprovingMainAgent] = None


def get_main_agent() -> SelfImprovingMainAgent:
    global _main_agent
    if _main_agent is None:
        _main_agent = SelfImprovingMainAgent()
    return _main_agent
