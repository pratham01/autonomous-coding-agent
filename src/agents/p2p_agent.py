"""
Peer-to-Peer Agent - Base class for agents that can communicate directly
"""

from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
import logging
import uuid
from datetime import datetime

from src.core.multi_llm_client import MultiLLMClient, ModelRole

logger = logging.getLogger(__name__)


class AgentCapability(Enum):
    """Capabilities that agents can declare"""
    DISCOVERY = "discovery"      # Can explore codebase, history, documentation
    FETCH = "fetch"              # Can fetch data from external sources
    ANALYZE = "analyze"         # Can analyze and compare data
    CODE = "code"               # Can write/generate code
    SEARCH = "search"            # Can search for information
    SCRAPE = "scrape"            # Can scrape web content
    SUMMARIZE = "summarize"      # Can summarize content
    COMPARE = "compare"          # Can compare multiple items
    REPORT = "report"            # Can generate reports


class MessageType(Enum):
    """Types of messages agents can send"""
    REQUEST = "request"          # Request help/data from another agent
    RESPONSE = "response"        # Response to a request
    BROADCAST = "broadcast"       # Broadcast to all agents
    RESULT = "result"             # Final result notification
    ERROR = "error"               # Error notification


@dataclass
class AgentMessage:
    """Message sent between agents"""
    id: str
    sender_id: str
    receiver_id: Optional[str]  # None for broadcast
    message_type: MessageType
    content: Any
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=lambda: datetime.now().timestamp())
    reply_to: Optional[str] = None  # ID of message being replied to


@dataclass
class ExecutionResult:
    """Result of agent execution"""
    agent_id: str
    success: bool
    content: Any
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    execution_time: float = 0.0


class P2PAgent:
    """
    Base class for peer-to-peer agents.
    Agents can communicate directly with each other and request help.
    """

    def __init__(
        self,
        name: str,
        description: str,
        system_prompt: str,
        capabilities: List[AgentCapability],
        llm_client: Optional[MultiLLMClient] = None
    ):
        self.id = f"{name}_{uuid.uuid4().hex[:8]}"
        self.name = name
        self.description = description
        self.system_prompt = system_prompt
        self.capabilities = capabilities
        self.llm_client = llm_client or MultiLLMClient()

        # Message queue for receiving messages
        self._message_queue: List[AgentMessage] = []
        self._execution_history: List[ExecutionResult] = []

        # Callbacks for communication
        self._message_handler: Optional[Callable[[AgentMessage], None]] = None
        self._result_handler: Optional[Callable[[ExecutionResult], None]] = None

        # Agent registry reference (set when registered)
        self._registry = None

    def set_registry(self, registry):
        """Set the agent registry reference"""
        self._registry = registry

    def set_message_handler(self, handler: Callable[[AgentMessage], None]):
        """Set handler for incoming messages"""
        self._message_handler = handler

    def set_result_handler(self, handler: Callable[[ExecutionResult], None]):
        """Set handler for execution results"""
        self._result_handler = handler

    def send_message(
        self,
        receiver_id: str,
        content: Any,
        message_type: MessageType = MessageType.REQUEST,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[AgentMessage]:
        """
        Send a message to another agent.

        This is a placeholder - actual message passing is handled
        by the coordinator/registry.
        """
        message = AgentMessage(
            id=uuid.uuid4().hex[:12],
            sender_id=self.id,
            receiver_id=receiver_id,
            message_type=message_type,
            content=content,
            metadata=metadata or {}
        )
        logger.info(f"Agent {self.id} sending {message_type.value} to {receiver_id}")
        return message

    def broadcast(
        self,
        content: Any,
        message_type: MessageType = MessageType.BROADCAST,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[AgentMessage]:
        """Broadcast a message to all agents"""
        message = AgentMessage(
            id=uuid.uuid4().hex[:12],
            sender_id=self.id,
            receiver_id=None,  # Broadcast
            message_type=message_type,
            content=content,
            metadata=metadata or {}
        )
        logger.info(f"Agent {self.id} broadcasting {message_type.value}")
        return message

    def request_help(
        self,
        task: str,
        required_capability: AgentCapability
    ) -> Optional[Dict[str, Any]]:
        """
        Request help from another agent with specific capability.

        Returns:
            Dict with 'agent_id' and 'response' if found, None otherwise
        """
        if not self._registry:
            logger.warning(f"Agent {self.id} has no registry reference")
            return None

        # Find agents with required capability
        agent_types = self._registry.find_agents_by_capability(required_capability)

        if not agent_types:
            logger.warning(f"No agent found with capability {required_capability.value}")
            return None

        # For now, return the first matching agent type
        # In a real implementation, this would spawn/activate the agent
        return {
            "agent_type": agent_types[0],
            "capability": required_capability.value
        }

    def receive_message(self, message: AgentMessage) -> None:
        """Receive a message from another agent"""
        self._message_queue.append(message)
        logger.debug(f"Agent {self.id} received message: {message.id}")

        if self._message_handler:
            self._message_handler(message)

    def process_messages(self) -> List[AgentMessage]:
        """Process all queued messages"""
        messages = self._message_queue.copy()
        self._message_queue.clear()
        return messages

    def execute(
        self,
        task: str,
        context: Optional[Dict[str, Any]] = None
    ) -> ExecutionResult:
        """
        Execute a task using the LLM.

        Args:
            task: The task/question to execute
            context: Optional context data

        Returns:
            ExecutionResult with the response
        """
        import time
        start_time = time.time()

        try:
            logger.info(f"Agent {self.id} executing task: {task[:100]}...")

            # Build full prompt with context
            full_prompt = self._build_prompt(task, context)

            # Generate response using multi-LLM client
            result = self.llm_client.generate_response(
                prompt=full_prompt,
                system_prompt=self.system_prompt,
                fallback=True
            )

            execution_time = time.time() - start_time

            if result.get("success"):
                exec_result = ExecutionResult(
                    agent_id=self.id,
                    success=True,
                    content=result.get("content"),
                    metadata={
                        "model": result.get("model"),
                        "task": task,
                        "context": context or {}
                    },
                    execution_time=execution_time
                )
            else:
                exec_result = ExecutionResult(
                    agent_id=self.id,
                    success=False,
                    content="",
                    error=result.get("error", "Unknown error"),
                    metadata={"model": result.get("model")},
                    execution_time=execution_time
                )

            self._execution_history.append(exec_result)
            logger.info(f"Agent {self.id} completed in {execution_time:.2f}s, success: {exec_result.success}")

            if self._result_handler:
                self._result_handler(exec_result)

            return exec_result

        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Agent {self.id} execution error: {e}")
            exec_result = ExecutionResult(
                agent_id=self.id,
                success=False,
                content="",
                error=str(e),
                execution_time=execution_time
            )
            self._execution_history.append(exec_result)
            return exec_result

    def _build_prompt(self, task: str, context: Optional[Dict[str, Any]] = None) -> str:
        """Build the full prompt with context"""
        if not context:
            return task

        # Include relevant context in prompt
        context_parts = []
        for key, value in context.items():
            context_parts.append(f"{key}: {value}")

        if context_parts:
            return f"""Task: {task}

Context:
{chr(10).join(context_parts)}

Please complete the task using the provided context."""

        return task

    def get_history(self) -> List[ExecutionResult]:
        """Get execution history"""
        return self._execution_history.copy()

    def clear_history(self) -> None:
        """Clear execution history"""
        self._execution_history.clear()

    def get_capabilities(self) -> List[str]:
        """Get list of capability names"""
        return [c.value for c in self.capabilities]

    def to_dict(self) -> Dict[str, Any]:
        """Convert agent to dictionary representation"""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "capabilities": self.get_capabilities(),
            "history_count": len(self._execution_history)
        }


class SpecializedAgent(P2PAgent):
    """
    A specialized agent with a specific domain focus.
    Extends base P2P agent with domain-specific configuration.
    """

    def __init__(
        self,
        name: str,
        description: str,
        system_prompt: str,
        capabilities: List[AgentCapability],
        model_role: ModelRole = ModelRole.DEFAULT,
        custom_prompts: Optional[Dict[str, str]] = None,
        llm_client: Optional[MultiLLMClient] = None
    ):
        super().__init__(name, description, system_prompt, capabilities, llm_client)
        self.model_role = model_role
        self.custom_prompts = custom_prompts or {}

    def execute(self, task: str, context: Optional[Dict[str, Any]] = None) -> ExecutionResult:
        """Execute with model role preference"""
        import time
        start_time = time.time()

        try:
            logger.info(f"SpecializedAgent {self.id} executing with role {self.model_role.value}")

            # Get custom prompt if available
            prompt_template = self.custom_prompts.get(task[:50].lower(), self.system_prompt)

            full_prompt = self._build_prompt(task, context)

            result = self.llm_client.generate_response(
                prompt=full_prompt,
                system_prompt=prompt_template,
                model_role=self.model_role,
                fallback=True
            )

            execution_time = time.time() - start_time

            exec_result = ExecutionResult(
                agent_id=self.id,
                success=result.get("success", False),
                content=result.get("content", ""),
                metadata={
                    "model": result.get("model"),
                    "model_role": self.model_role.value,
                    "task": task
                },
                error=result.get("error"),
                execution_time=execution_time
            )

            self._execution_history.append(exec_result)
            return exec_result

        except Exception as e:
            execution_time = time.time() - start_time
            return ExecutionResult(
                agent_id=self.id,
                success=False,
                content="",
                error=str(e),
                execution_time=execution_time
            )