"""
Plugin System - Dynamic loading of external tools and agents.

Supports loading plugins from:
- Python modules (by import path)
- Plugin directories (auto-discover *.py files)
- Inline plugin definitions

Industry Standard: Inspired by VS Code extension model and Python entry_points.
"""

from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from pathlib import Path
import importlib.util
import logging
import inspect
import json
import sys
import os

from src.core.tool_registry import ToolRegistry, ToolCategory, ToolParameter, get_tool_registry
from src.core.event_bus import get_event_bus, EventType

logger = logging.getLogger(__name__)


@dataclass
class PluginManifest:
    """Metadata for a plugin."""
    name: str
    version: str = "1.0.0"
    description: str = ""
    author: str = ""
    entry_point: str = "plugin.py"
    dependencies: List[str] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedPlugin:
    """A successfully loaded plugin."""
    manifest: PluginManifest
    module: Any
    tools_registered: List[str] = field(default_factory=list)
    agents_registered: List[str] = field(default_factory=list)


class PluginSystem:
    """
    Manages discovery, loading, and lifecycle of plugins.
    """

    def __init__(self, registry: Optional[ToolRegistry] = None):
        self.registry = registry or get_tool_registry()
        self.event_bus = get_event_bus()
        self._plugins: Dict[str, LoadedPlugin] = {}
        self._plugin_dirs: List[Path] = []

    def add_plugin_directory(self, directory: str) -> None:
        """Register a directory to scan for plugins."""
        path = Path(directory).resolve()
        if path.exists() and path.is_dir() and str(path) not in (str(p) for p in self._plugin_dirs):
            self._plugin_dirs.append(path)
            logger.info(f"Added plugin directory: {path}")

    def discover_plugins(self) -> List[PluginManifest]:
        """Scan plugin directories for manifest.json files and return manifests."""
        manifests: List[PluginManifest] = []
        for plugin_dir in self._plugin_dirs:
            for subdir in plugin_dir.iterdir():
                if not subdir.is_dir():
                    continue
                manifest_path = subdir / "manifest.json"
                if manifest_path.exists():
                    try:
                        data = json.loads(manifest_path.read_text(encoding="utf-8"))
                        manifests.append(PluginManifest(
                            name=data.get("name", subdir.name),
                            version=data.get("version", "1.0.0"),
                            description=data.get("description", ""),
                            author=data.get("author", ""),
                            entry_point=data.get("entry_point", "plugin.py"),
                            dependencies=data.get("dependencies", []),
                            config=data.get("config", {}),
                        ))
                    except Exception as e:
                        logger.warning(f"Failed to load manifest from {subdir}: {e}")
        return manifests

    def load_plugin_module(self, plugin_dir: Path, entry_point: str) -> Optional[Any]:
        """Import a plugin module from a directory."""
        module_path = plugin_dir / entry_point
        if not module_path.exists():
            logger.error(f"Plugin entry point not found: {module_path}")
            return None

        module_name = f"_plugin_{plugin_dir.name}_{entry_point.replace('.py', '')}"
        try:
            spec = importlib.util.spec_from_file_location(module_name, str(module_path))
            if spec is None or spec.loader is None:
                logger.error(f"Cannot create spec for {module_path}")
                return None
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            return module
        except Exception as e:
            logger.error(f"Failed to load plugin module {module_path}: {e}")
            return None

    def load_plugin(self, manifest: PluginManifest, plugin_dir: Optional[Path] = None) -> Optional[LoadedPlugin]:
        """Load and register a plugin from its manifest."""
        if manifest.name in self._plugins:
            logger.warning(f"Plugin {manifest.name} already loaded")
            return self._plugins[manifest.name]

        if plugin_dir is None:
            # Try to find plugin directory by name in registered dirs
            for d in self._plugin_dirs:
                candidate = d / manifest.name
                if candidate.exists():
                    plugin_dir = candidate
                    break

        if plugin_dir is None:
            logger.error(f"Plugin directory not found for {manifest.name}")
            return None

        module = self.load_plugin_module(plugin_dir, manifest.entry_point)
        if module is None:
            return None

        loaded = LoadedPlugin(manifest=manifest, module=module)

        # Register tools if plugin exposes a register_tools function
        try:
            if hasattr(module, "register_tools") and callable(module.register_tools):
                tool_names = module.register_tools(self.registry)
                if isinstance(tool_names, list):
                    loaded.tools_registered.extend(tool_names)
                logger.info(f"Plugin {manifest.name} registered {len(loaded.tools_registered)} tools")
        except Exception as e:
            logger.error(f"Plugin {manifest.name} tool registration failed: {e}")

        # Register agent types if plugin exposes a register_agents function
        try:
            if hasattr(module, "register_agents") and callable(module.register_agents):
                agent_names = module.register_agents()
                if isinstance(agent_names, list):
                    loaded.agents_registered.extend(agent_names)
                logger.info(f"Plugin {manifest.name} registered {len(loaded.agents_registered)} agents")
        except Exception as e:
            logger.error(f"Plugin {manifest.name} agent registration failed: {e}")

        # Run initialization hook if available
        try:
            if hasattr(module, "initialize") and callable(module.initialize):
                module.initialize(manifest.config)
        except Exception as e:
            logger.error(f"Plugin {manifest.name} initialization failed: {e}")

        self._plugins[manifest.name] = loaded
        self.event_bus.emit(
            EventType.SYSTEM_READY,
            {"plugin": manifest.name, "version": manifest.version, "tools": loaded.tools_registered},
            source="plugin_system",
        )
        return loaded

    def load_plugins_from_directory(self, directory: str) -> List[LoadedPlugin]:
        """Convenience: add directory, discover, and load all plugins."""
        self.add_plugin_directory(directory)
        manifests = self.discover_plugins()
        loaded: List[LoadedPlugin] = []
        for manifest in manifests:
            lp = self.load_plugin(manifest)
            if lp:
                loaded.append(lp)
        return loaded

    def unload_plugin(self, name: str) -> bool:
        """Unload a plugin and unregister its tools."""
        plugin = self._plugins.get(name)
        if not plugin:
            return False

        # Unregister tools
        for tool_name in plugin.tools_registered:
            self.registry.unregister(tool_name)

        # Call shutdown hook if available
        try:
            if hasattr(plugin.module, "shutdown") and callable(plugin.module.shutdown):
                plugin.module.shutdown()
        except Exception as e:
            logger.error(f"Plugin {name} shutdown error: {e}")

        del self._plugins[name]
        logger.info(f"Unloaded plugin: {name}")
        return True

    def list_plugins(self) -> List[Dict[str, Any]]:
        """List loaded plugins."""
        return [
            {
                "name": p.manifest.name,
                "version": p.manifest.version,
                "description": p.manifest.description,
                "tools": p.tools_registered,
                "agents": p.agents_registered,
            }
            for p in self._plugins.values()
        ]

    def get_plugin(self, name: str) -> Optional[LoadedPlugin]:
        """Get a loaded plugin by name."""
        return self._plugins.get(name)


# Global instance
_plugin_system: Optional[PluginSystem] = None


def get_plugin_system() -> PluginSystem:
    """Get or create the global plugin system."""
    global _plugin_system
    if _plugin_system is None:
        _plugin_system = PluginSystem()
    return _plugin_system
