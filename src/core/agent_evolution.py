"""
Agent Evolution - Self-improving agent system
Tracks performance, generates improvements, optimizes prompts
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
import json
from pathlib import Path
import hashlib

from src.core.multi_llm_client import MultiLLMClient, ModelRole

logger = logging.getLogger(__name__)


@dataclass
class PerformanceMetrics:
    """Performance metrics for an agent"""
    agent_type: str
    total_executions: int = 0
    successful_executions: int = 0
    failed_executions: int = 0
    avg_execution_time: float = 0
    total_tokens: int = 0
    success_rate: float = 0
    last_execution: Optional[datetime] = None


@dataclass
class PromptOptimization:
    """Prompt optimization suggestion"""
    id: str
    agent_type: str
    original_prompt: str
    optimized_prompt: str
    reason: str
    expected_improvement: str
    is_applied: bool = False
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class ModelPerformance:
    """Performance metrics for a model"""
    model_name: str
    role: str
    total_calls: int = 0
    successful_calls: int = 0
    avg_response_time: float = 0
    avg_tokens: float = 0
    success_rate: float = 0


class AgentEvolution:
    """
    Self-improving system that analyzes agent performance
    and generates optimizations.
    """

    def __init__(self, llm_client: MultiLLMClient = None):
        self.llm_client = llm_client or MultiLLMClient()
        self.performance_history: Dict[str, List[PerformanceMetrics]] = {}
        self.prompt_optimizations: Dict[str, List[PromptOptimization]] = {}
        self.model_performance: Dict[str, ModelPerformance] = {}
        self.storage_path = Path("./data/agent_evolution")
        self.storage_path.mkdir(parents=True, exist_ok=True)

    def record_execution(
        self,
        agent_type: str,
        success: bool,
        execution_time: float,
        tokens_used: int = 0,
        model: str = "llama3:latest"
    ):
        """
        Record an execution for later analysis.
        """
        if agent_type not in self.performance_history:
            self.performance_history[agent_type] = []

        # Get or create metrics
        metrics_list = self.performance_history[agent_type]
        if not metrics_list:
            metrics = PerformanceMetrics(agent_type=agent_type)
            metrics_list.append(metrics)
        else:
            metrics = metrics_list[-1]

        # Update metrics
        metrics.total_executions += 1
        metrics.last_execution = datetime.now()

        if success:
            metrics.successful_executions += 1
        else:
            metrics.failed_executions += 1

        # Calculate success rate
        if metrics.total_executions > 0:
            metrics.success_rate = metrics.successful_executions / metrics.total_executions

        # Update execution time (running average)
        if metrics.avg_execution_time == 0:
            metrics.avg_execution_time = execution_time
        else:
            metrics.avg_execution_time = (
                metrics.avg_execution_time * (metrics.total_executions - 1) + execution_time
            ) / metrics.total_executions

        # Update tokens
        metrics.total_tokens += tokens_used

        # Record model performance
        self._record_model_performance(model, success, execution_time, tokens_used)

    def _record_model_performance(
        self,
        model: str,
        success: bool,
        response_time: float,
        tokens: int
    ):
        """Record model performance metrics."""
        if model not in self.model_performance:
            self.model_performance[model] = ModelPerformance(
                model_name=model,
                role="default"
            )

        mp = self.model_performance[model]
        mp.total_calls += 1

        if success:
            mp.successful_calls += 1

        # Update averages
        mp.avg_response_time = (
            mp.avg_response_time * (mp.total_calls - 1) + response_time
        ) / mp.total_calls

        mp.avg_tokens = (
            mp.avg_tokens * (mp.total_calls - 1) + tokens
        ) / mp.total_calls

        if mp.total_calls > 0:
            mp.success_rate = mp.successful_calls / mp.total_calls

    def analyze_performance(self, agent_type: str) -> Dict[str, Any]:
        """
        Analyze performance and generate insights.
        """
        if agent_type not in self.performance_history:
            return {"error": "No data for agent type"}

        metrics = self.performance_history[agent_type][-1]

        insights = {
            "agent_type": agent_type,
            "total_executions": metrics.total_executions,
            "success_rate": metrics.success_rate,
            "avg_execution_time": metrics.avg_execution_time,
            "total_tokens": metrics.total_tokens,
            "last_execution": metrics.last_execution.isoformat() if metrics.last_execution else None,
            "recommendations": []
        }

        # Generate recommendations based on metrics
        if metrics.success_rate < 0.7:
            insights["recommendations"].append({
                "type": "low_success_rate",
                "message": f"Success rate is {metrics.success_rate:.1%}. Consider improving the prompt or adding more context."
            })

        if metrics.avg_execution_time > 30:
            insights["recommendations"].append({
                "type": "slow_execution",
                "message": f"Average execution time is {metrics.avg_execution_time:.1f}s. Consider using a faster model."
            })

        return insights

    def generate_prompt_optimization(
        self,
        agent_type: str,
        current_prompt: str,
        context: str = ""
    ) -> Optional[PromptOptimization]:
        """
        Generate prompt optimization using LLM analysis.
        """
        if not current_prompt:
            return None

        # Get recent performance data
        performance = self.analyze_performance(agent_type)

        # Build optimization prompt
        optimization_prompt = f"""Analyze this agent prompt and suggest improvements.

Agent Type: {agent_type}
Current Performance: {json.dumps(performance, indent=2)}

Current Prompt:
{current_prompt[:1500]}

{f"Context: {context}" if context else ""}

Provide an optimized prompt that:
1. Addresses any issues identified in the performance data
2. Improves clarity and specificity
3. Adds better examples if needed

Return ONLY the optimized prompt, nothing else:"""

        try:
            result = self.llm_client.generate_response(
                prompt=optimization_prompt,
                system_prompt="You are an expert at optimizing prompts for AI agents. Return only the optimized prompt.",
                model_role=ModelRole.CODE
            )

            if result.get("success"):
                optimized = result.get("content", "").strip()

                if optimized and optimized != current_prompt[:100]:
                    optimization = PromptOptimization(
                        id=hashlib.md5(f"{agent_type}_{datetime.now().isoformat()}".encode()).hexdigest()[:8],
                        agent_type=agent_type,
                        original_prompt=current_prompt,
                        optimized_prompt=optimized,
                        reason="Performance-based optimization",
                        expected_improvement="Improved success rate and execution time"
                    )

                    if agent_type not in self.prompt_optimizations:
                        self.prompt_optimizations[agent_type] = []

                    self.prompt_optimizations[agent_type].append(optimization)

                    return optimization

        except Exception as e:
            logger.error(f"Error generating prompt optimization: {e}")

        return None

    def get_best_model_for_task(self, task_type: str) -> Optional[str]:
        """
        Get the best performing model for a task type.
        """
        # Find models with highest success rate
        best_model = None
        best_score = 0

        for model_name, metrics in self.model_performance.items():
            # Weight success rate and speed
            score = metrics.success_rate * 0.7 + (1 / (metrics.avg_response_time + 1)) * 0.3

            if score > best_score:
                best_score = score
                best_model = model_name

        return best_model

    def get_model_comparison(self) -> List[Dict[str, Any]]:
        """
        Compare performance across models.
        """
        comparison = []

        for model_name, metrics in self.model_performance.items():
            comparison.append({
                "model": model_name,
                "total_calls": metrics.total_calls,
                "success_rate": metrics.success_rate,
                "avg_response_time": metrics.avg_response_time,
                "avg_tokens": metrics.avg_tokens
            })

        # Sort by success rate
        comparison.sort(key=lambda x: x["success_rate"], reverse=True)
        return comparison

    def apply_prompt_optimization(self, optimization_id: str) -> bool:
        """
        Apply a pending prompt optimization.
        """
        for agent_type, optimizations in self.prompt_optimizations.items():
            for opt in optimizations:
                if opt.id == optimization_id and not opt.is_applied:
                    opt.is_applied = True
                    return True

        return False

    def get_pending_optimizations(self, agent_type: str = None) -> List[PromptOptimization]:
        """
        Get pending prompt optimizations.
        """
        results = []

        if agent_type:
            optimizations = self.prompt_optimizations.get(agent_type, [])
        else:
            for opt_list in self.prompt_optimizations.values():
                results.extend(opt_list)

        return [o for o in results if not o.is_applied]

    def save_state(self):
        """
        Save evolution state to disk.
        """
        state = {
            "performance_history": {},
            "model_performance": {}
        }

        # Serialize performance history
        for agent_type, metrics_list in self.performance_history.items():
            state["performance_history"][agent_type] = [
                {
                    "agent_type": m.agent_type,
                    "total_executions": m.total_executions,
                    "successful_executions": m.successful_executions,
                    "failed_executions": m.failed_executions,
                    "avg_execution_time": m.avg_execution_time,
                    "total_tokens": m.total_tokens,
                    "success_rate": m.success_rate,
                    "last_execution": m.last_execution.isoformat() if m.last_execution else None
                }
                for m in metrics_list
            ]

        # Serialize model performance
        for model_name, metrics in self.model_performance.items():
            state["model_performance"][model_name] = {
                "model_name": metrics.model_name,
                "role": metrics.role,
                "total_calls": metrics.total_calls,
                "successful_calls": metrics.successful_calls,
                "avg_response_time": metrics.avg_response_time,
                "avg_tokens": metrics.avg_tokens,
                "success_rate": metrics.success_rate
            }

        # Save to file
        try:
            (self.storage_path / "state.json").write_text(json.dumps(state, indent=2))
        except Exception as e:
            logger.error(f"Error saving evolution state: {e}")


# Global instance
_agent_evolution = None


def get_agent_evolution() -> AgentEvolution:
    """Get or create the agent evolution instance"""
    global _agent_evolution
    if _agent_evolution is None:
        _agent_evolution = AgentEvolution()
    return _agent_evolution