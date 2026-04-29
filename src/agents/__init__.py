"""
Agents package for the multi-agent system
"""

from src.agents.p2p_agent import P2PAgent, SpecializedAgent, ExecutionResult
from src.agents.agent_registry import (
    AgentRegistry,
    agent_registry,
    AgentCapability,
    AgentSpec,
    AgentInstance
)
from src.agents.coding_agent import CodingAgent
from src.agents.coding_engineer import CodingEngineer
from src.agents.media_agent import MediaAgent
from src.agents.task_analyzer import (
    TaskAnalyzer,
    TaskComplexity,
    ExecutionPlan,
    SubTask
)
from src.agents.self_improver import (
    SelfImprover,
    self_improver,
    ExecutionRecord,
    Improvement
)
from src.agents.result_aggregator import (
    ResultAggregator,
    result_aggregator,
    AggregatedResult
)

__all__ = [
    # P2P Agents
    "P2PAgent",
    "SpecializedAgent",
    "ExecutionResult",
    "CodingAgent",
    "CodingEngineer",
    "MediaAgent",

    # Registry
    "AgentRegistry",
    "agent_registry",
    "AgentCapability",
    "AgentSpec",
    "AgentInstance",

    # Task Analyzer
    "TaskAnalyzer",
    "TaskComplexity",
    "ExecutionPlan",
    "SubTask",

    # Self-Improver
    "SelfImprover",
    "self_improver",
    "ExecutionRecord",
    "Improvement",

    # Result Aggregator
    "ResultAggregator",
    "result_aggregator",
    "AggregatedResult",
]