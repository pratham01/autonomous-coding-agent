"""
Multi-Model LLM Client - Support for multiple local LLM models via Ollama
"""

import ollama
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass
from enum import Enum
import logging
import time

from src.core.event_bus import get_event_bus, EventType

import os

# Mock mode for testing without Ollama
MOCK_MODE = os.environ.get("MOCK_MODE", "false").lower() == "true"


def get_mock_response(prompt: str, system_prompt: str = "") -> str:
    """Generate mock responses for testing"""
    prompt_lower = prompt.lower()
    
    # Simple math responses
    if "2+2" in prompt or "add 2" in prompt:
        return "The sum of 2 + 2 is 4."
    
    # File operations
    if "file" in prompt_lower or "store" in prompt_lower:
        return '{"action": "write_file", "path": "result.txt", "content": "4"}'
    
    # Default response
    return "Mock response: Task processed successfully."


logger = logging.getLogger(__name__)


class ModelRole(Enum):
    """Roles/types of models for different task types"""
    REASONING = "reasoning"      # Complex analysis and reasoning
    FAST = "fast"                # Quick simple tasks
    CREATIVE = "creative"        # Creative generation
    CODE = "code"                # Code generation
    DEFAULT = "default"           # General purpose


@dataclass
class ModelConfig:
    """Configuration for a specific model"""
    name: str
    role: ModelRole
    temperature: float = 0.7
    max_tokens: int = 2048
    preferred_for: List[str] = None

    def __post_init__(self):
        if self.preferred_for is None:
            self.preferred_for = []


class MultiLLMClient:
    """
    Client for interacting with multiple local LLM models via Ollama.
    Supports different models for different task types with automatic fallback.
    """

    # Default model configurations - uses llama3:latest as fallback
    # since that's the most commonly available model
    DEFAULT_MODELS = {
        ModelRole.REASONING: ModelConfig(
            name="llama3:latest",
            role=ModelRole.REASONING,
            temperature=0.6,
            max_tokens=4096,
            preferred_for=["analysis", "reasoning", "complex", "compare", "evaluate"]
        ),
        ModelRole.FAST: ModelConfig(
            name="llama3:latest",
            role=ModelRole.FAST,
            temperature=0.5,
            max_tokens=1024,
            preferred_for=["simple", "quick", "brief", "summary"]
        ),
        ModelRole.CREATIVE: ModelConfig(
            name="llama3:latest",
            role=ModelRole.CREATIVE,
            temperature=0.9,
            max_tokens=2048,
            preferred_for=["creative", "story", " poem", "imagine", "generate"]
        ),
        ModelRole.CODE: ModelConfig(
            name="llama3.1:latest",
            role=ModelRole.CODE,
            temperature=0.4,
            max_tokens=3072,
            preferred_for=["code", "programming", "function", "class", "algorithm"]
        ),
        ModelRole.DEFAULT: ModelConfig(
            name="llama3:latest",
            role=ModelRole.DEFAULT,
            temperature=0.7,
            max_tokens=2048,
            preferred_for=["general", "default"]
        )
    }

    def __init__(self, custom_models: Optional[Dict[ModelRole, ModelConfig]] = None):
        self.client = ollama.Client()
        self.models = self.DEFAULT_MODELS.copy()
        if custom_models:
            self.models.update(custom_models)
        self._model_cache: Dict[str, ollama.Client] = {}
        self.event_bus = get_event_bus()

    def get_model_for_task(self, task_description: str) -> ModelConfig:
        """
        Determine the best model for a given task based on its description.
        Uses keyword matching and fallbacks to default.
        """
        task_lower = task_description.lower()

        best_match = None
        best_score = 0

        for role, config in self.models.items():
            score = 0
            for keyword in config.preferred_for:
                if keyword.lower() in task_lower:
                    score += 1
            if score > best_score:
                best_score = score
                best_match = config

        if best_match and best_score > 0:
            logger.info(f"Selected model {best_match.name} for task (score: {best_score})")
            return best_match

        # Default to reasoning model for complex tasks
        if any(word in task_lower for word in ["analyze", "compare", "research", "trending"]):
            return self.models[ModelRole.REASONING]

        return self.models[ModelRole.DEFAULT]

    def generate_response(
        self,
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
        model_role: Optional[ModelRole] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        fallback: bool = True
    ) -> Dict[str, Any]:
        """
        Generate response from the local LLM with automatic model selection.

        Args:
            prompt: User prompt (string)
            messages: List of messages [{"role": "user/assistant/system", "content": "..."}]
            system_prompt: Optional system prompt
            model_role: Preferred model role (auto-selected if not provided)
            model_name: Specific model name (overrides role)
            temperature: Override model temperature
            max_tokens: Override max tokens
            fallback: If True, try next model on failure

        Returns:
            Dict with 'content', 'model', 'success', and optional 'error'
        """
        # Determine model
        task_desc = prompt or (messages[-1]["content"] if messages else "")
        if model_name:
            model_config = ModelConfig(name=model_name, role=ModelRole.DEFAULT)
        elif model_role and model_role in self.models:
            model_config = self.models[model_role]
        else:
            model_config = self.get_model_for_task(task_desc)

        # Apply overrides
        temp = temperature if temperature is not None else model_config.temperature
        tokens = max_tokens if max_tokens is not None else model_config.max_tokens

        return self._call_model(
            model_name=model_config.name,
            prompt=prompt,
            messages=messages,
            system_prompt=system_prompt,
            temperature=temp,
            max_tokens=tokens,
            fallback=fallback
        )

    def _call_model(
        self,
        model_name: str,
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        fallback: bool = True
    ) -> Dict[str, Any]:
        """Internal method to call a specific model with fallback"""
        start_time = time.time()
        prompt_length = len(prompt or "") + sum(len(msg.get("content", "")) for msg in (messages or []))
        try:
            logger.info(f"Calling model: {model_name}")

            llm_messages = []
            if messages:
                llm_messages = messages.copy()
                # If system_prompt is provided separately, prepend it if not already there
                if system_prompt and not any(m["role"] == "system" for m in llm_messages):
                    llm_messages.insert(0, {"role": "system", "content": system_prompt})
            else:
                if system_prompt:
                    llm_messages.append({"role": "system", "content": system_prompt})
                if prompt:
                    llm_messages.append({"role": "user", "content": prompt})

            response = self.client.chat(
                model=model_name,
                messages=llm_messages,
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            )

            content = response["message"]["content"].strip()
            logger.info(f"Response from {model_name}: {len(content)} chars")
            response_time = time.time() - start_time
            self.event_bus.emit(
                EventType.LLM_CALL,
                data={
                    "model": model_name,
                    "prompt_length": prompt_length,
                    "response_length": len(content),
                    "response_time": response_time,
                    "success": True,
                },
                source="llm_client",
            )

            return {
                "content": content,
                "model": model_name,
                "success": True,
                "tokens_used": response.get("done_reason", "unknown")
            }

        except ollama.ResponseError as e:
            logger.error(f"Ollama error with {model_name}: {e}")
            response_time = time.time() - start_time
            self.event_bus.emit(
                EventType.LLM_CALL,
                data={
                    "model": model_name,
                    "prompt_length": prompt_length,
                    "response_time": response_time,
                    "success": False,
                    "error": str(e),
                },
                source="llm_client",
            )
            if fallback:
                return self._try_fallback(model_name, prompt, messages, system_prompt, temperature, max_tokens)
            return {
                "content": "",
                "model": model_name,
                "success": False,
                "error": f"Ollama error: {str(e)}"
            }
        except Exception as e:
            logger.error(f"Unexpected error with {model_name}: {e}")
            response_time = time.time() - start_time
            self.event_bus.emit(
                EventType.LLM_CALL,
                data={
                    "model": model_name,
                    "prompt_length": prompt_length,
                    "response_time": response_time,
                    "success": False,
                    "error": str(e),
                },
                source="llm_client",
            )
            # If MOCK_MODE is enabled, return mock response
            if MOCK_MODE:
                mock_prompt = prompt or (messages[-1]["content"] if messages else "")
                mock_sys = system_prompt or ""
                return {
                    "content": get_mock_response(mock_prompt, mock_sys),
                    "model": model_name,
                    "success": True,
                    "tokens_used": "mock"
                }
            if fallback:
                return self._try_fallback(model_name, prompt, messages, system_prompt, temperature, max_tokens)
            return {
                "content": "",
                "model": model_name,
                "success": False,
                "error": str(e)
            }

    def _try_fallback(
        self,
        failed_model: str,
        prompt: Optional[str],
        messages: Optional[List[Dict[str, str]]],
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: int
    ) -> Dict[str, Any]:
        """Try fallback models when primary fails"""
        # Priority fallback order
        fallback_order = [
            ModelRole.DEFAULT,
            ModelRole.FAST,
            ModelRole.CREATIVE
        ]

        for role in fallback_order:
            if self.models[role].name != failed_model:
                logger.info(f"Trying fallback model: {self.models[role].name}")
                return self._call_model(
                    model_name=self.models[role].name,
                    prompt=prompt,
                    messages=messages,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    fallback=False  # Don't recurse
                )

        return {
            "content": "",
            "model": failed_model,
            "success": False,
            "error": "All models failed"
        }

    def generate_with_iteration(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_iterations: int = 3,
        iteration_check: Optional[Callable[[str], bool]] = None
    ) -> Dict[str, Any]:
        """
        Generate response with iterative refinement.

        Args:
            prompt: Initial prompt
            system_prompt: System prompt
            max_iterations: Maximum refinement attempts
            iteration_check: Optional function to check if response is satisfactory

        Returns:
            Dict with final content, iterations, and success status
        """
        iteration_history = []
        current_prompt = prompt
        current_config = self.get_model_for_task(prompt)

        for i in range(max_iterations):
            logger.info(f"Iteration {i + 1}/{max_iterations}")

            result = self.generate_response(
                current_prompt,
                system_prompt,
                model_role=current_config.role,
                fallback=True
            )

            iteration_history.append({
                "iteration": i + 1,
                "model": result.get("model"),
                "content": result.get("content"),
                "success": result.get("success", False)
            })

            if result.get("success") and result.get("content"):
                if iteration_check is None:
                    # Default: accept if content is non-empty
                    return {
                        "content": result["content"],
                        "model": result["model"],
                        "iterations": i + 1,
                        "history": iteration_history,
                        "success": True
                    }
                elif iteration_check(result["content"]):
                    return {
                        "content": result["content"],
                        "model": result["model"],
                        "iterations": i + 1,
                        "history": iteration_history,
                        "success": True
                    }

            # Prepare for next iteration
            if i < max_iterations - 1:
                current_prompt = f"""Previous response was not satisfactory. Please improve:

Original request: {prompt}

Previous response:
{result.get('content', 'No response')}

Please provide a better response:"""

        return {
            "content": iteration_history[-1].get("content", ""),
            "model": iteration_history[-1].get("model"),
            "iterations": max_iterations,
            "history": iteration_history,
            "success": iteration_history[-1].get("success", False)
        }

    def test_connection(self) -> Dict[str, Any]:
        """Test which models are available"""
        available = []
        unavailable = []

        for role, config in self.models.items():
            try:
                self.client.chat(model=config.name, messages=[{"role": "user", "content": "hi"}], options={"num_predict": 5})
                available.append(config.name)
            except Exception as e:
                unavailable.append((config.name, str(e)))

        return {
            "available": available,
            "unavailable": unavailable,
            "all_working": len(unavailable) == 0
        }

    def list_available_models(self) -> List[str]:
        """List all models available in Ollama"""
        try:
            response = self.client.list()
            return [m["name"] for m in response.get("models", [])]
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []


# Global instance
multi_llm_client = MultiLLMClient()