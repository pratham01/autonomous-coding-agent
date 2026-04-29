"""
Tool Registry - Centralized tool management for all agents.

Provides a registry where tools can be registered, discovered, and invoked
by any agent in the system. Supports dynamic tool creation at runtime.

Industry Standard: Follows the Model Context Protocol (MCP) pattern for tool definitions.
"""

from typing import Dict, List, Optional, Any, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
import logging
import json
import time
import inspect
from datetime import datetime

from src.core.event_bus import get_event_bus, EventType

logger = logging.getLogger(__name__)


class ToolCategory(Enum):
    """Categories of tools available in the system."""
    FILE_SYSTEM = "file_system"
    CODE_EXECUTION = "code_execution"
    WEB = "web"
    MEDIA = "media"
    SHELL = "shell"
    ANALYSIS = "analysis"
    AGENT = "agent"
    CUSTOM = "custom"


@dataclass
class ToolParameter:
    """Schema for a tool parameter."""
    name: str
    type: str  # "string", "integer", "boolean", "array", "object"
    description: str
    required: bool = True
    default: Any = None
    enum: Optional[List[str]] = None


@dataclass
class Tool:
    """
    A registered tool that can be invoked by any agent.

    Attributes:
        name: Unique identifier for the tool.
        description: Human-readable description of what the tool does.
        category: The category this tool belongs to.
        parameters: List of parameter definitions.
        handler: The callable that executes the tool.
        returns_description: Description of the return value.
        is_async: Whether the handler is an async function.
        created_at: Timestamp when the tool was registered.
        source: Who registered this tool (e.g., "builtin", "plugin:name", "agent:id").
    """
    name: str
    description: str
    category: ToolCategory
    parameters: List[ToolParameter] = field(default_factory=list)
    handler: Optional[Callable] = None
    returns_description: str = ""
    is_async: bool = False
    created_at: float = field(default_factory=time.time)
    source: str = "builtin"

    def to_schema(self) -> Dict[str, Any]:
        """Convert to JSON schema for LLM consumption."""
        properties = {}
        required = []
        for param in self.parameters:
            prop: Dict[str, Any] = {
                "type": param.type,
                "description": param.description,
            }
            if param.enum:
                prop["enum"] = param.enum
            if param.default is not None:
                prop["default"] = param.default
            properties[param.name] = prop
            if param.required:
                required.append(param.name)

        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }

    def to_prompt_description(self) -> str:
        """Generate a description suitable for inclusion in an LLM prompt."""
        params_desc = []
        for p in self.parameters:
            req = " (required)" if p.required else " (optional)"
            params_desc.append(f"    {p.name}: {p.type}{req} - {p.description}")
        params_str = "\n".join(params_desc) if params_desc else "    (no parameters)"
        return f"- {self.name}: {self.description}\n  Parameters:\n{params_str}"


@dataclass
class ToolInvocation:
    """Record of a tool invocation."""
    tool_name: str
    arguments: Dict[str, Any]
    result: Any = None
    success: bool = False
    error: Optional[str] = None
    execution_time: float = 0.0
    invoked_by: str = ""
    timestamp: float = field(default_factory=time.time)


class ToolRegistry:
    """
    Central registry for all tools in the system.

    Agents use this registry to discover available tools and invoke them.
    Tools can be registered at startup (built-in) or dynamically at runtime
    (by plugins or agents).
    """

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}
        self._invocation_history: List[ToolInvocation] = []
        self._max_history: int = 500
        self._event_bus = get_event_bus()

    # ── Registration ──────────────────────────────────────────────────

    def register(self, tool: Tool) -> None:
        """Register a tool in the registry."""
        if tool.name in self._tools:
            logger.warning(f"Tool '{tool.name}' already registered; overwriting.")
        self._tools[tool.name] = tool
        logger.info(f"Registered tool: {tool.name} [{tool.category.value}] from {tool.source}")

    def register_function(
        self,
        name: str,
        description: str,
        handler: Callable,
        category: ToolCategory = ToolCategory.CUSTOM,
        parameters: Optional[List[ToolParameter]] = None,
        source: str = "dynamic",
    ) -> Tool:
        """
        Convenience method to register a plain function as a tool.

        If ``parameters`` is None, they are inferred from the function signature.
        """
        if parameters is None:
            parameters = self._infer_parameters(handler)

        is_async = inspect.iscoroutinefunction(handler)

        tool = Tool(
            name=name,
            description=description,
            category=category,
            parameters=parameters,
            handler=handler,
            is_async=is_async,
            source=source,
        )
        self.register(tool)
        return tool

    def unregister(self, name: str) -> bool:
        """Remove a tool from the registry."""
        if name in self._tools:
            del self._tools[name]
            logger.info(f"Unregistered tool: {name}")
            return True
        return False

    # ── Discovery ─────────────────────────────────────────────────────

    def get(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self, category: Optional[ToolCategory] = None) -> List[Tool]:
        """List all tools, optionally filtered by category."""
        tools = list(self._tools.values())
        if category:
            tools = [t for t in tools if t.category == category]
        return tools

    def list_tool_names(self, category: Optional[ToolCategory] = None) -> List[str]:
        """List tool names, optionally filtered by category."""
        return [t.name for t in self.list_tools(category)]

    def get_tools_prompt(self, category: Optional[ToolCategory] = None) -> str:
        """Generate a prompt-friendly description of all available tools."""
        tools = self.list_tools(category)
        descriptions = [t.to_prompt_description() for t in tools]
        return "\n".join(descriptions)

    def get_tools_schema(self, category: Optional[ToolCategory] = None) -> List[Dict[str, Any]]:
        """Get JSON schemas for all tools (for function-calling LLMs)."""
        return [t.to_schema() for t in self.list_tools(category)]

    # ── Invocation ────────────────────────────────────────────────────

    def invoke(
        self,
        name: str,
        arguments: Dict[str, Any],
        invoked_by: str = "unknown",
    ) -> Dict[str, Any]:
        """
        Invoke a tool synchronously.

        Returns a dict with keys: success, result, error, execution_time.
        """
        tool = self._tools.get(name)
        if not tool:
            return {"success": False, "error": f"Tool '{name}' not found", "result": None}

        if not tool.handler:
            return {"success": False, "error": f"Tool '{name}' has no handler", "result": None}

        if tool.is_async:
            return {"success": False, "error": f"Tool '{name}' is async; use invoke_async()", "result": None}

        start = time.time()
        invocation = ToolInvocation(
            tool_name=name,
            arguments=arguments,
            invoked_by=invoked_by,
        )

        try:
            result = tool.handler(**arguments)
            elapsed = time.time() - start
            invocation.result = result
            invocation.success = True
            invocation.execution_time = elapsed

            self._record_invocation(invocation)
            self._emit_tool_event(invocation)

            return {"success": True, "result": result, "error": None, "execution_time": elapsed}

        except Exception as exc:
            elapsed = time.time() - start
            invocation.error = str(exc)
            invocation.execution_time = elapsed

            self._record_invocation(invocation)
            self._emit_tool_event(invocation)

            logger.error(f"Tool '{name}' failed: {exc}")
            return {"success": False, "result": None, "error": str(exc), "execution_time": elapsed}

    async def invoke_async(
        self,
        name: str,
        arguments: Dict[str, Any],
        invoked_by: str = "unknown",
    ) -> Dict[str, Any]:
        """Invoke an async tool."""
        tool = self._tools.get(name)
        if not tool or not tool.handler:
            return {"success": False, "error": f"Tool '{name}' not found or no handler", "result": None}

        start = time.time()
        invocation = ToolInvocation(tool_name=name, arguments=arguments, invoked_by=invoked_by)

        try:
            if tool.is_async:
                result = await tool.handler(**arguments)
            else:
                import asyncio
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, lambda: tool.handler(**arguments))

            elapsed = time.time() - start
            invocation.result = result
            invocation.success = True
            invocation.execution_time = elapsed

            self._record_invocation(invocation)
            self._emit_tool_event(invocation)

            return {"success": True, "result": result, "error": None, "execution_time": elapsed}

        except Exception as exc:
            elapsed = time.time() - start
            invocation.error = str(exc)
            invocation.execution_time = elapsed
            self._record_invocation(invocation)
            self._emit_tool_event(invocation)
            logger.error(f"Async tool '{name}' failed: {exc}")
            return {"success": False, "result": None, "error": str(exc), "execution_time": elapsed}

    # ── History ───────────────────────────────────────────────────────

    def get_history(self, limit: int = 50) -> List[ToolInvocation]:
        """Get recent invocation history."""
        return self._invocation_history[-limit:]

    # ── Internal ──────────────────────────────────────────────────────

    def _record_invocation(self, invocation: ToolInvocation) -> None:
        self._invocation_history.append(invocation)
        if len(self._invocation_history) > self._max_history:
            self._invocation_history = self._invocation_history[-self._max_history:]

    def _emit_tool_event(self, invocation: ToolInvocation) -> None:
        """Publish a TOOL_USED event on the event bus."""
        try:
            self._event_bus.emit(
                EventType.TOOL_USED,
                data={
                    "tool_name": invocation.tool_name,
                    "arguments": {k: str(v)[:200] for k, v in invocation.arguments.items()},
                    "success": invocation.success,
                    "error": invocation.error,
                    "execution_time": invocation.execution_time,
                    "invoked_by": invocation.invoked_by,
                },
                source="tool_registry",
            )
        except Exception:
            pass  # Don't let event emission break tool execution

    @staticmethod
    def _infer_parameters(func: Callable) -> List[ToolParameter]:
        """Infer tool parameters from a function's signature."""
        sig = inspect.signature(func)
        params: List[ToolParameter] = []
        type_map = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
            list: "array",
            dict: "object",
        }
        for name, param in sig.parameters.items():
            if name in ("self", "cls"):
                continue
            annotation = param.annotation
            param_type = type_map.get(annotation, "string") if annotation != inspect.Parameter.empty else "string"
            has_default = param.default != inspect.Parameter.empty
            params.append(ToolParameter(
                name=name,
                type=param_type,
                description=f"Parameter: {name}",
                required=not has_default,
                default=param.default if has_default else None,
            ))
        return params


# ── Global Instance ───────────────────────────────────────────────────

_tool_registry: Optional[ToolRegistry] = None


def get_tool_registry() -> ToolRegistry:
    """Get or create the global tool registry."""
    global _tool_registry
    if _tool_registry is None:
        _tool_registry = ToolRegistry()
    return _tool_registry
