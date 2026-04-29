"""
Dynamic Agent Registry - Manages agent registration, discovery, and spawning
"""

from typing import Dict, List, Optional, Any, Callable, Type
from dataclasses import dataclass, field
import logging
import uuid
import inspect

from src.agents.p2p_agent import AgentCapability, P2PAgent
from src.agents.coding_agent import CodingAgent
from src.agents.coding_engineer import CodingEngineer
from src.agents.media_agent import MediaAgent
from src.agents.research_agent import ResearchAgent

logger = logging.getLogger(__name__)


@dataclass
class AgentSpec:
    """Specification for an agent type"""
    name: str
    description: str
    capabilities: List[AgentCapability]
    factory: Callable[..., 'P2PAgent']
    system_prompt_template: str = ""
    model_preference: Optional[str] = None


@dataclass
class AgentInstance:
    """A running instance of an agent"""
    id: str
    agent_type: str
    capabilities: List[AgentCapability]
    state: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=lambda: __import__('time').time())
    agent_object: Optional['P2PAgent'] = field(default=None, repr=False)


class AgentRegistry:
    """
    Registry for dynamic agent registration and discovery.
    Allows agents to spawn new subagents at runtime.
    """

    def __init__(self):
        self._agent_specs: Dict[str, AgentSpec] = {}
        self._active_agents: Dict[str, AgentInstance] = {}
        self._agent_factory: Optional[Callable] = None

    def register_agent_type(
        self,
        name: str,
        description: str,
        capabilities: List[AgentCapability],
        factory: Callable[[], 'P2PAgent'],
        system_prompt_template: str = "",
        model_preference: Optional[str] = None
    ) -> None:
        """
        Register a new agent type with the registry.

        Args:
            name: Unique name for the agent type
            description: Human-readable description
            capabilities: List of capabilities this agent provides
            factory: Function that creates a new instance
            system_prompt_template: Template for system prompt
            model_preference: Preferred model role for this agent
        """
        spec = AgentSpec(
            name=name,
            description=description,
            capabilities=capabilities,
            factory=factory,
            system_prompt_template=system_prompt_template,
            model_preference=model_preference
        )
        self._agent_specs[name] = spec
        logger.info(f"Registered agent type: {name} with capabilities: {[c.value for c in capabilities]}")

    def spawn_agent(
        self,
        agent_type: str,
        initial_state: Optional[Dict[str, Any]] = None,
        custom_system_prompt: Optional[str] = None
    ) -> Optional[AgentInstance]:
        """
        Spawn a new agent instance by calling the registered factory.

        Args:
            agent_type: Type of agent to spawn
            initial_state: Initial state for the agent
            custom_system_prompt: Override system prompt

        Returns:
            AgentInstance if successful, None if agent type not found
        """
        if agent_type not in self._agent_specs:
            logger.error(f"Unknown agent type: {agent_type}")
            return None

        spec = self._agent_specs[agent_type]

        # Create unique instance ID
        instance_id = f"{agent_type}_{uuid.uuid4().hex[:8]}"

        # Instantiate the actual agent object via the factory
        try:
            import inspect
            factory_args = inspect.signature(spec.factory).parameters
            factory_kwargs = {}
            if "workspace_root" in factory_args:
                factory_kwargs["workspace_root"] = initial_state.get("workspace_root", "./workspace") if initial_state else "./workspace"
            
            agent_object = spec.factory(**factory_kwargs)
            # Optionally override system prompt
            if custom_system_prompt:
                agent_object.system_prompt = custom_system_prompt
            # Set the instance id on the agent object for traceability
            agent_object.id = instance_id
        except Exception as e:
            logger.error(f"Failed to instantiate agent {agent_type}: {e}")
            return None

        # Create instance record with reference to the real agent object
        instance = AgentInstance(
            id=instance_id,
            agent_type=agent_type,
            capabilities=spec.capabilities,
            state=initial_state or {},
            agent_object=agent_object,
        )

        # Register back-reference so the agent can use the registry
        agent_object.set_registry(self)

        self._active_agents[instance_id] = instance
        logger.info(f"Spawned agent: {instance_id} ({agent_type})")

        return instance

    def find_agents_by_capability(
        self,
        capability: AgentCapability,
        min_count: int = 1
    ) -> List[str]:
        """
        Find agent types that have the specified capability.

        Args:
            capability: The capability to search for
            min_count: Minimum number of agents to return

        Returns:
            List of agent type names
        """
        matching = [
            name for name, spec in self._agent_specs.items()
            if capability in spec.capabilities
        ]
        logger.debug(f"Found {len(matching)} agents with capability {capability.value}")
        return matching

    def get_agent_spec(self, agent_type: str) -> Optional[AgentSpec]:
        """Get the specification for an agent type"""
        return self._agent_specs.get(agent_type)

    def list_agent_types(self) -> List[Dict[str, Any]]:
        """List all registered agent types"""
        return [
            {
                "name": name,
                "description": spec.description,
                "capabilities": [c.value for c in spec.capabilities],
                "model_preference": spec.model_preference
            }
            for name, spec in self._agent_specs.items()
        ]

    def get_active_agents(self) -> List[Dict[str, Any]]:
        """Get list of currently active agents"""
        return [
            {
                "id": instance.id,
                "type": instance.agent_type,
                "capabilities": [c.value for c in instance.capabilities],
                "state": instance.state,
                "created_at": instance.created_at
            }
            for instance in self._active_agents.values()
        ]

    def remove_agent(self, agent_id: str) -> bool:
        """Remove an active agent"""
        if agent_id in self._active_agents:
            del self._active_agents[agent_id]
            logger.info(f"Removed agent: {agent_id}")
            return True
        return False

    def clear_agents(self) -> int:
        """Clear all active agents"""
        count = len(self._active_agents)
        self._active_agents.clear()
        logger.info(f"Cleared {count} active agents")
        return count


# Global registry instance
agent_registry = AgentRegistry()


def create_builtin_agents(registry: AgentRegistry):
    """
    Register the built-in agent types.

    This creates the foundation agents that can be used
    and extended for various tasks.
    """

    # GitHub Trending Agent
    registry.register_agent_type(
        name="github_fetcher",
        description="Fetches trending repositories from GitHub",
        capabilities=[AgentCapability.FETCH, AgentCapability.SCRAPE],
        factory=lambda: P2PAgent(
            name="github_fetcher",
            description="Fetches trending repositories from GitHub",
            system_prompt="""You are a GitHub trending fetcher agent. Your task is to fetch and provide information about trending GitHub repositories.

When asked to fetch trending repos:
1. Use your knowledge of current trending repositories
2. Provide the repo name, description, stars, language, and owner
3. Format as a structured list with all relevant details

Always respond with accurate, up-to-date information.""",
            capabilities=[AgentCapability.FETCH, AgentCapability.SCRAPE]
        )
    )

    # Reddit Trending Agent
    registry.register_agent_type(
        name="reddit_fetcher",
        description="Fetches trending posts from Reddit",
        capabilities=[AgentCapability.FETCH, AgentCapability.SCRAPE],
        factory=lambda: P2PAgent(
            name="reddit_fetcher",
            description="Fetches trending posts from Reddit",
            system_prompt="""You are a Reddit trending fetcher agent. Your task is to fetch and provide information about trending posts from Reddit.

When asked to fetch trending posts:
1. Identify relevant subreddits for the topic
2. Provide post title, subreddit, score, number of comments, and content
3. Format as a structured list with all relevant details

Always respond with accurate information about popular Reddit content.""",
            capabilities=[AgentCapability.FETCH, AgentCapability.SCRAPE]
        )
    )

    # Analyzer Agent
    registry.register_agent_type(
        name="analyzer",
        description="Analyzes and compares data from multiple sources",
        capabilities=[AgentCapability.ANALYZE, AgentCapability.COMPARE],
        factory=lambda: P2PAgent(
            name="analyzer",
            description="Analyzes and compares data from multiple sources",
            system_prompt="""You are an analysis agent. Your task is to analyze data from multiple sources and provide insights.

When given data to analyze:
1. Identify patterns and trends
2. Compare different data points
3. Provide meaningful insights and observations
4. Summarize findings in a clear, structured format

Be thorough and provide actionable insights.""",
            capabilities=[AgentCapability.ANALYZE, AgentCapability.COMPARE]
        )
    )

    # Reporter Agent
    registry.register_agent_type(
        name="reporter",
        description="Generates comprehensive reports",
        capabilities=[AgentCapability.REPORT, AgentCapability.SUMMARIZE],
        factory=lambda: P2PAgent(
            name="reporter",
            description="Generates comprehensive reports",
            system_prompt="""You are a report generation agent. Your task is to create comprehensive reports from provided data.

When generating a report:
1. Organize information clearly
2. Use appropriate headings and structure
3. Include relevant statistics and insights
4. Provide a summary at the end

Make reports professional, well-structured, and informative.""",
            capabilities=[AgentCapability.REPORT, AgentCapability.SUMMARIZE]
        )
    )

    # Search/Research Agent
    registry.register_agent_type(
        name="researcher",
        description="Advanced research agent with web search and content analysis capabilities.",
        capabilities=[
            AgentCapability.SEARCH,
            AgentCapability.FETCH,
            AgentCapability.SUMMARIZE,
            AgentCapability.ANALYZE,
        ],
        factory=lambda: ResearchAgent(),
        model_preference="reasoning"
    )

    # Coding Agent
    registry.register_agent_type(
        name="coding_wizard",
        description="Specialized agent for code generation, debugging, and explanation.",
        capabilities=[AgentCapability.CODE, AgentCapability.ANALYZE],
        factory=lambda: CodingAgent(),
        model_preference="code"
    )

    # Advanced Coding Engineer
    registry.register_agent_type(
        name="coding_engineer",
        description="Advanced coding agent with file operations, execution, and project management",
        capabilities=[
            AgentCapability.CODE,
            AgentCapability.ANALYZE,
            AgentCapability.SEARCH,
            AgentCapability.FETCH,
        ],
        factory=lambda workspace_root=None: CodingEngineer(workspace_root=workspace_root or "./workspace"),
        model_preference="code"
    )

    # Media Generation Agent
    registry.register_agent_type(
        name="media_generator",
        description="Agent for generating images, audio, video, and data visualizations using local tools.",
        capabilities=[
            AgentCapability.CODE,
            AgentCapability.ANALYZE,
        ],
        factory=lambda: MediaAgent(),
        model_preference="creative"
    )

    logger.info("Registered 8 built-in agent types")


# Initialize built-in agents
create_builtin_agents(agent_registry)