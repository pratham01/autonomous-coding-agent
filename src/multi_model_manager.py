"""
Multi-Model Manager - Supports different model sources beyond just Ollama
"""

from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass
from enum import Enum
import logging
import requests

logger = logging.getLogger(__name__)


class ModelSource(Enum):
    """Where to get models from"""
    OLLAMA = "ollama"           # Local Ollama
    OPENAI = "openai"          # OpenAI API
    ANTHROPIC = "anthropic"    # Anthropic API
    HUGGINGFACE = "huggingface" # HuggingFace Inference
    LMStudio = "lmstudio"       # Local LM Studio
    CUSTOM = "custom"           # Custom API endpoint


@dataclass
class ModelConfig:
    """Configuration for a model"""
    name: str
    source: ModelSource
    endpoint: str = ""
    api_key: str = ""
    capabilities: List[str] = None  # text, code, image, audio, search, etc.
    max_tokens: int = 4096
    temperature: float = 0.7

    def __post_init__(self):
        if self.capabilities is None:
            self.capabilities = ["text"]


class MultiModelManager:
    """
    Manages multiple model sources.
    Each task gets the appropriate model based on requirements.
    """

    # Default models with their capabilities
    DEFAULT_MODELS = {
        # Ollama models (local) - Prioritizing user's installed models
        "llama3.1:latest": ModelConfig(
            name="llama3.1:latest",
            source=ModelSource.OLLAMA,
            capabilities=["text", "reasoning", "instruction"]
        ),
        "qwen3-coder:latest": ModelConfig(
            name="qwen3-coder:latest",
            source=ModelSource.OLLAMA,
            capabilities=["code", "text", "reasoning"]
        ),
        "deepseek-coder:latest": ModelConfig(
            name="deepseek-coder:latest",
            source=ModelSource.OLLAMA,
            capabilities=["code"]
        ),
        "hermes3:latest": ModelConfig(
            name="hermes3:latest",
            source=ModelSource.OLLAMA,
            capabilities=["text", "creative", "reasoning"]
        ),
        "llama3:latest": ModelConfig(
            name="llama3:latest",
            source=ModelSource.OLLAMA,
            capabilities=["text", "reasoning"]
        ),
        # OpenAI models (if API key available)
        "gpt-4": ModelConfig(
            name="gpt-4",
            source=ModelSource.OPENAI,
            endpoint="https://api.openai.com/v1/chat/completions",
            capabilities=["text", "reasoning", "code", "image_understanding"]
        ),
        "gpt-4o": ModelConfig(
            name="gpt-4o",
            source=ModelSource.OPENAI,
            endpoint="https://api.openai.com/v1/chat/completions",
            capabilities=["text", "reasoning", "code", "image", "audio"]
        ),
        "dall-e-3": ModelConfig(
            name="dall-e-3",
            source=ModelSource.OPENAI,
            endpoint="https://api.openai.com/v1/images/generations",
            capabilities=["image_generation"]
        ),
        # Anthropic models
        "claude-3-opus": ModelConfig(
            name="claude-3-opus",
            source=ModelSource.ANTHROPIC,
            endpoint="https://api.anthropic.com/v1/messages",
            capabilities=["text", "reasoning", "code", "image_understanding"]
        ),
        # HuggingFace models
        "stabilityai/stable-diffusion-xl": ModelConfig(
            name="stabilityai/stable-diffusion-xl",
            source=ModelSource.HUGGINGFACE,
            endpoint="https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-xl-base-1-0",
            capabilities=["image_generation"]
        ),
        "meta-llama/Llama-3.2-11B-Vision": ModelConfig(
            name="meta-llama/Llama-3.2-11B-Vision",
            source=ModelSource.HUGGINGFACE,
            capabilities=["text", "image_understanding"]
        ),
    }

    def __init__(self):
        self.models = self.DEFAULT_MODELS.copy()
        self.available_sources = self._detect_available_sources()

    def _detect_available_sources(self) -> List[ModelSource]:
        """Detect which model sources are available"""
        sources = [ModelSource.OLLAMA]  # Always available locally

        # Check for API keys
        import os
        if os.getenv("OPENAI_API_KEY"):
            sources.append(ModelSource.OPENAI)
        if os.getenv("ANTHROPIC_API_KEY"):
            sources.append(ModelSource.ANTHROPIC)
        if os.getenv("HUGGINGFACE_API_KEY"):
            sources.append(ModelSource.HUGGINGFACE)

        logger.info(f"Available sources: {[s.value for s in sources]}")
        return sources

    def select_model_for_task(self, task_description: str, required_capabilities: List[str] = None) -> ModelConfig:
        """
        Select the best model for a task based on:
        - Task description
        - Required capabilities
        - Available sources
        """
        task_lower = task_description.lower()

        # 1. If task requires image generation
        if any(word in task_lower for word in ["draw", "painting", "image", "generate image", "create image", "art"]):
            return self._find_model_with_capability("image_generation")

        # 2. If task requires image understanding
        if any(word in task_lower for word in ["analyze image", "describe image", "look at", "see image"]):
            return self._find_model_with_capability("image_understanding")

        # 3. If task requires code
        if any(word in task_lower for word in ["code", "program", "function", "algorithm", "debug", "write code"]):
            return self._find_model_with_capability("code")

        # 4. If task requires creative writing
        if any(word in task_lower for word in ["write", "story", "poem", "creative", "creative writing"]):
            return self._find_model_with_capability("creative")

        # 5. If task requires web search
        if any(word in task_lower for word in ["search", "find", "latest", "current", "trending"]):
            # For search, we might need to use a tool instead
            return self._find_model_with_capability("search")

        # 6. Default: use best reasoning model available
        return self._find_model_with_capability("reasoning")

    def _find_model_with_capability(self, capability: str) -> ModelConfig:
        """Find a model that has the required capability"""
        for name, config in self.models.items():
            if capability in config.capabilities:
                # Check if source is available
                if config.source in self.available_sources:
                    logger.info(f"Selected model {name} for capability {capability}")
                    return config

        # Fallback to any available model with that capability
        logger.warning(f"No model with capability {capability}, using default")
        return self.models.get("llama3:latest", ModelConfig(
            name="llama3:latest",
            source=ModelSource.OLLAMA,
            capabilities=["text"]
        ))

    def generate_with_best_model(
        self,
        prompt: str,
        system_prompt: str = "",
        task_description: str = "",
        required_capabilities: List[str] = None
    ) -> Dict[str, Any]:
        """
        Generate response using the best model for the task.
        Includes fallback logic if primary model fails.
        """
        # Select model
        model_config = self.select_model_for_task(task_description or prompt, required_capabilities)

        # Try to generate
        try:
            result = self._generate(model_config, prompt, system_prompt)
            if result.get("success"):
                result["model_used"] = model_config.name
                result["source"] = model_config.source.value
                return result
        except Exception as e:
            logger.warning(f"Model {model_config.name} failed: {e}")

        # Fallback: Try other available models
        return self._fallback_generate(prompt, system_prompt, model_config)

    def _generate(self, config: ModelConfig, prompt: str, system_prompt: str) -> Dict[str, Any]:
        """Generate using specific model config"""
        import ollama

        if config.source == ModelSource.OLLAMA:
            client = ollama.Client()
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            response = client.chat(
                model=config.name,
                messages=messages,
                options={"temperature": config.temperature, "num_predict": config.max_tokens}
            )

            return {
                "success": True,
                "content": response["message"]["content"],
                "model": config.name
            }

        # For other sources, would need API calls
        return {"success": False, "error": f"Source {config.source} not implemented"}

    def _fallback_generate(self, prompt: str, system_prompt: str, failed_config: ModelConfig) -> Dict[str, Any]:
        """Try fallback models when primary fails"""
        # Try Ollama as last resort
        if failed_config.source != ModelSource.OLLAMA:
            try:
                ollama_config = self.models.get("llama3:latest")
                if ollama_config:
                    return self._generate(ollama_config, prompt, system_prompt)
            except:
                pass

        return {
            "success": False,
            "content": "",
            "error": "All models failed. Task may require capabilities beyond available models."
        }

    def can_handle_task(self, task: str) -> tuple[bool, str]:
        """
        Check if the system can handle a task.
        Returns (can_handle, reason)
        """
        task_lower = task.lower()

        # Image generation needs external API
        if "draw" in task_lower or "painting" in task_lower or "create image" in task_lower:
            if ModelSource.OPENAI not in self.available_sources and ModelSource.HUGGINGFACE not in self.available_sources:
                return False, "Image generation requires API access (OpenAI DALL-E or HuggingFace)"

        return True, "Can handle with available models"


# Global instance
model_manager = MultiModelManager()