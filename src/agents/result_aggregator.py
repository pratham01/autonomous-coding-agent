"""
Result Aggregator - Combines results from subagents with iterative refinement
"""

from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
import logging

from src.core.multi_llm_client import MultiLLMClient, ModelRole
from src.agents.p2p_agent import ExecutionResult

logger = logging.getLogger(__name__)


@dataclass
class AggregatedResult:
    """Final aggregated result from multiple subagents"""
    success: bool
    content: Any
    partial_results: List[ExecutionResult] = field(default_factory=list)
    final_content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    iterations: int = 1
    refinement_needed: bool = False
    error: Optional[str] = None


class ResultAggregator:
    """
    Aggregates results from multiple subagents.
    Can perform iterative refinement when needed.
    """

    def __init__(
        self,
        llm_client: Optional[MultiLLMClient] = None,
        min_success_rate: float = 0.5
    ):
        self.llm_client = llm_client or MultiLLMClient()
        self.min_success_rate = min_success_rate

    def aggregate(
        self,
        results: List[ExecutionResult],
        original_task: str,
        refinement_prompt: Optional[str] = None
    ) -> AggregatedResult:
        """
        Aggregate results from multiple subagents.

        Args:
            results: List of results from subagents
            original_task: The original task that was being executed
            refinement_prompt: Optional custom prompt for refinement

        Returns:
            AggregatedResult with combined content
        """
        if not results:
            return AggregatedResult(
                success=False,
                content="",
                error="No results to aggregate"
            )

        # Check success rate
        successful = [r for r in results if r.success]
        success_rate = len(successful) / len(results)

        logger.info(f"Aggregating {len(results)} results, {len(successful)} successful ({success_rate*100:.1f}%)")

        # If all failed
        if not successful:
            return AggregatedResult(
                success=False,
                content="",
                partial_results=results,
                error="All subagents failed",
                metadata={"success_rate": success_rate}
            )

        # If only one successful, return it directly
        if len(successful) == 1:
            return AggregatedResult(
                success=True,
                content=successful[0].content,
                partial_results=results,
                final_content=successful[0].content,
                metadata={"success_rate": success_rate}
            )

        # Multiple results - need to combine
        if success_rate >= self.min_success_rate:
            # Combine results using LLM
            return self._combine_results(
                successful,
                original_task,
                refinement_prompt,
                success_rate
            )
        else:
            # Too many failures
            return AggregatedResult(
                success=False,
                content="",
                partial_results=results,
                error=f"Too many failures: {len(successful)}/{len(results)} succeeded",
                metadata={"success_rate": success_rate}
            )

    def _combine_results(
        self,
        results: List[ExecutionResult],
        original_task: str,
        refinement_prompt: Optional[str],
        success_rate: float
    ) -> AggregatedResult:
        """Combine multiple successful results into one coherent output"""

        # Build context from all results
        result_summaries = []
        for i, r in enumerate(results, 1):
            result_summaries.append(f"Result {i} from {r.agent_id}:\n{r.content}\n")

        combine_prompt = f"""Original task: {original_task}

You have results from multiple subagents. Combine them into a single coherent response.

Results:
{chr(10).join(result_summaries)}

{f"Refinement guidance: {refinement_prompt}" if refinement_prompt else ""}

Combine these results into a comprehensive, well-organized response that addresses the original task."""

        try:
            result = self.llm_client.generate_with_iteration(
                prompt=combine_prompt,
                system_prompt="You are a result synthesis assistant. Combine multiple results into a coherent response.",
                max_iterations=2,
                iteration_check=None  # Accept first good response
            )

            return AggregatedResult(
                success=result.get("success", False),
                content=result.get("content", ""),
                partial_results=results,
                final_content=result.get("content", ""),
                metadata={
                    "success_rate": success_rate,
                    "model_used": result.get("model"),
                    "iterations": result.get("iterations", 1)
                },
                iterations=result.get("iterations", 1)
            )

        except Exception as e:
            logger.error(f"Result combination failed: {e}")
            # Fallback to concatenating results
            fallback_content = "\n\n---\n\n".join([r.content for r in results])
            return AggregatedResult(
                success=True,
                content=fallback_content,
                partial_results=results,
                final_content=fallback_content,
                metadata={"success_rate": success_rate, "fallback": True},
                refinement_needed=False
            )

    def refine_results(
        self,
        results: List[ExecutionResult],
        original_task: str,
        refinement_feedback: str
    ) -> AggregatedResult:
        """
        Refine results based on feedback.

        Args:
            results: Previous results to refine
            original_task: Original task
            refinement_feedback: What needs to be improved

        Returns:
            Refined AggregatedResult
        """
        if not results:
            return AggregatedResult(
                success=False,
                content="",
                error="No results to refine"
            )

        successful = [r for r in results if r.success]
        if not successful:
            return AggregatedResult(
                success=False,
                content="",
                partial_results=results,
                error="No successful results to refine"
            )

        # Build refinement prompt
        current_content = "\n\n---\n\n".join([r.content for r in successful])

        refine_prompt = f"""Original task: {original_task}

Current combined results:
{current_content}

Feedback on what needs improvement:
{refinement_feedback}

Please refine the results to address the feedback above."""

        try:
            result = self.llm_client.generate_with_iteration(
                prompt=refine_prompt,
                system_prompt="You are a refinement assistant. Improve results based on feedback.",
                max_iterations=3,
                iteration_check=self._check_refinement_quality
            )

            return AggregatedResult(
                success=result.get("success", False),
                content=result.get("content", ""),
                partial_results=results,
                final_content=result.get("content", ""),
                metadata={
                    "refinement_feedback": refinement_feedback,
                    "model_used": result.get("model"),
                    "iterations": result.get("iterations", 1)
                },
                iterations=result.get("iterations", 1),
                refinement_needed=not result.get("success", False)
            )

        except Exception as e:
            logger.error(f"Result refinement failed: {e}")
            return AggregatedResult(
                success=False,
                content=current_content,
                partial_results=results,
                final_content=current_content,
                error=str(e),
                refinement_needed=True
            )

    def _check_refinement_quality(self, content: str) -> bool:
        """
        Check if refined content meets quality criteria.
        """
        if not content or len(content) < 50:
            return False

        # Simple quality checks
        lower = content.lower()

        # Should not contain error indicators
        error_indicators = ["failed", "error", "cannot", "unable to"]
        if any(indicator in lower for indicator in error_indicators):
            # But could still be valid if contains "no error" or similar
            if "no error" not in lower and "without error" not in lower:
                return False

        return True

    def merge_key_value_results(
        self,
        results: List[ExecutionResult]
    ) -> Dict[str, Any]:
        """
        Merge results that are key-value pairs.

        Useful when agents return structured data.
        """
        merged = {}

        for result in results:
            if result.success and result.content:
                # Try to parse as key-value
                if isinstance(result.content, dict):
                    merged.update(result.content)
                elif isinstance(result.content, str):
                    # Try to parse lines as key: value
                    for line in result.content.split('\n'):
                        if ':' in line:
                            key, value = line.split(':', 1)
                            merged[key.strip()] = value.strip()

        return merged


# Global instance
result_aggregator = ResultAggregator()