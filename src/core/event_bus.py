"""
Event Bus - Event-driven architecture for agent communication
Provides real-time updates to UI and inter-agent messaging
"""

from typing import Dict, List, Callable, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import logging
import asyncio
import json

logger = logging.getLogger(__name__)


class EventType(Enum):
    """Event types for the bus"""
    # Agent events
    AGENT_CREATED = "agent_created"
    AGENT_STARTED = "agent_started"
    AGENT_PROGRESS = "agent_progress"
    AGENT_COMPLETED = "agent_completed"
    AGENT_ERROR = "agent_error"

    # Task events
    TASK_RECEIVED = "task_received"
    TASK_PLANNING = "task_planning"
    TASK_EXECUTING = "task_executing"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"

    # System events
    SYSTEM_READY = "system_ready"
    SYSTEM_ERROR = "system_error"
    LLM_CALL = "llm_call"
    TOOL_USED = "tool_used"
    FILE_OPERATION = "file_operation"
    CODE_EXECUTION = "code_execution"

    # UI events
    UI_UPDATE = "ui_update"
    TERMINAL_OUTPUT = "terminal_output"


@dataclass
class Event:
    """Event object"""
    type: EventType
    timestamp: datetime = field(default_factory=datetime.now)
    data: Dict[str, Any] = field(default_factory=dict)
    source: str = "system"
    correlation_id: Optional[str] = None


class EventBus:
    """
    Event bus for publish-subscribe messaging.
    Enables real-time communication between agents and UI.
    """

    def __init__(self):
        self._subscribers: Dict[EventType, List[Callable]] = {}
        self._event_history: List[Event] = []
        self.max_history = 1000

    def subscribe(self, event_type: EventType, callback: Callable[[Event], None]):
        """
        Subscribe to an event type.
        """
        if event_type not in self._subscribers:
            self._subscribers[event_type] = []
        self._subscribers[event_type].append(callback)
        logger.debug(f"Subscribed to {event_type.value}")

    def unsubscribe(self, event_type: EventType, callback: Callable):
        """
        Unsubscribe from an event type.
        """
        if event_type in self._subscribers:
            try:
                self._subscribers[event_type].remove(callback)
            except ValueError:
                pass

    def publish(self, event: Event):
        """
        Publish an event to all subscribers.
        """
        # Add to history
        self._event_history.append(event)
        if len(self._event_history) > self.max_history:
            self._event_history = self._event_history[-self.max_history:]

        # Notify subscribers
        if event.type in self._subscribers:
            for callback in self._subscribers[event.type]:
                try:
                    callback(event)
                except Exception as e:
                    logger.error(f"Error in event callback: {e}")

    def emit(
        self,
        event_type: EventType,
        data: Dict[str, Any] = None,
        source: str = "system",
        correlation_id: Optional[str] = None
    ):
        """
        Emit a new event.
        """
        event = Event(
            type=event_type,
            data=data or {},
            source=source,
            correlation_id=correlation_id
        )
        self.publish(event)

    def get_history(
        self,
        event_type: Optional[EventType] = None,
        limit: int = 100
    ) -> List[Event]:
        """
        Get event history.
        """
        if event_type:
            history = [e for e in self._event_history if e.type == event_type]
        else:
            history = self._event_history

        return history[-limit:]

    def clear_history(self):
        """
        Clear event history.
        """
        self._event_history.clear()


# Convenience functions for common events
def emit_agent_created(agent_name: str, agent_id: str, purpose: str):
    """Emit agent created event"""
    get_event_bus().emit(
        EventType.AGENT_CREATED,
        {"agent_name": agent_name, "agent_id": agent_id, "purpose": purpose},
        source="autonomous_agent"
    )


def emit_agent_progress(agent_id: str, step: str, message: str):
    """Emit agent progress event"""
    get_event_bus().emit(
        EventType.AGENT_PROGRESS,
        {"agent_id": agent_id, "step": step, "message": message},
        source="autonomous_agent"
    )


def emit_task_progress(task_id: str, status: str, message: str):
    """Emit task progress event"""
    get_event_bus().emit(
        EventType.TASK_EXECUTING if status == "executing" else EventType.TASK_PLANNING,
        {"task_id": task_id, "status": status, "message": message},
        source="autonomous_agent"
    )


def emit_llm_call(model: str, prompt_length: int, response_time: float):
    """Emit LLM call event"""
    get_event_bus().emit(
        EventType.LLM_CALL,
        {"model": model, "prompt_length": prompt_length, "response_time": response_time},
        source="llm_client"
    )


def emit_tool_used(agent_id: str, tool_name: str, arguments: Dict[str, Any], success: bool, result_summary: str):
    """Emit tool used event"""
    get_event_bus().emit(
        EventType.TOOL_USED,
        {
            "agent_id": agent_id,
            "tool_name": tool_name,
            "arguments": arguments,
            "success": success,
            "result_summary": result_summary
        },
        source="agent_tool_executor"
    )


def emit_file_operation(operation: str, path: str, success: bool):
    """Emit file operation event"""
    get_event_bus().emit(
        EventType.FILE_OPERATION,
        {"operation": operation, "path": path, "success": success},
        source="workspace"
    )


def emit_code_execution(language: str, success: bool, output: str = ""):
    """Emit code execution event"""
    get_event_bus().emit(
        EventType.CODE_EXECUTION,
        {"language": language, "success": success, "output": output},
        source="coding_engineer"
    )


def emit_terminal_output(output: str, source: str = "system"):
    """Emit terminal output for real-time display"""
    get_event_bus().emit(
        EventType.TERMINAL_OUTPUT,
        {"output": output, "source": source},
        source=source
    )


# Global instance
_event_bus = None


def get_event_bus() -> EventBus:
    """Get or create the event bus instance"""
    global _event_bus
    if _event_bus is None:
        _event_bus = EventBus()
    return _event_bus
