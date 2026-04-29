"""
Bootstrap - System initialization and wiring.

This module initializes all core systems and wires them together:
- Tool Registry with built-in and media tools
- Plugin System
- Knowledge Graph event subscriptions
- Agent Registry with all built-in agents
"""

from typing import Optional
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)

logger = logging.getLogger(__name__)


def initialize_system(
    workspace_root: str = "./workspace",
    plugin_dirs: Optional[list] = None,
    auto_subscribe_events: bool = True,
) -> dict:
    """
    Initialize the complete agent system.
    
    Args:
        workspace_root: Root directory for workspace operations
        plugin_dirs: List of directories to scan for plugins
        auto_subscribe_events: Whether to auto-subscribe KG to events
        
    Returns:
        Dictionary with initialized system components
    """
    # 1. Initialize Tool Registry with built-in tools
    from src.core.tool_registry import get_tool_registry
    from src.core.builtin_tools import register_builtin_tools
    from src.core.media_tools import register_media_tools
    
    registry = get_tool_registry()
    register_builtin_tools(registry, workspace_root=workspace_root)
    register_media_tools(registry, workspace_root=workspace_root)
    tool_count = len(registry.list_tools())
    logger.info(f"Initialized Tool Registry with {tool_count} tools")
    
    # 2. Initialize Plugin System
    from src.core.plugin_system import get_plugin_system
    plugin_system = get_plugin_system()
    if plugin_dirs:
        for pdir in plugin_dirs:
            plugin_system.load_plugins_from_directory(pdir)
    logger.info("Initialized Plugin System")
    
    # 3. Initialize Knowledge Graph with event subscriptions
    from src.knowledge_graph import get_knowledge_agent
    kg_agent = get_knowledge_agent()
    if auto_subscribe_events:
        kg_agent.subscribe_to_events()
    logger.info("Initialized Knowledge Graph Agent")
    
    # 4. Ensure Agent Registry is initialized (built-in agents registered at import)
    from src.agents.agent_registry import agent_registry
    agent_types = agent_registry.list_agent_types()
    logger.info(f"Agent Registry initialized with {len(agent_types)} agent types")
    
    return {
        "tool_registry": registry,
        "plugin_system": plugin_system,
        "knowledge_agent": kg_agent,
        "agent_registry": agent_registry,
        "tools_registered": tool_count,
        "agent_types": len(agent_types),
    }


def get_system_status() -> dict:
    """Get current system status for diagnostics."""
    from src.core.tool_registry import get_tool_registry
    from src.agents.agent_registry import agent_registry
    from src.knowledge_graph import get_knowledge_agent
    
    registry = get_tool_registry()
    kg_agent = get_knowledge_agent()
    
    return {
        "tools": len(registry.list_tools()),
        "agent_types": len(agent_registry.list_agent_types()),
        "active_agents": len(agent_registry.get_active_agents()),
        "graphs": len(kg_agent.graphs),
        "global_nodes": len(kg_agent.global_graph.nodes),
    }
