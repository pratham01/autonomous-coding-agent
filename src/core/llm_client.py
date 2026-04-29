"""
Ollama LLM client for offline inference
"""

import ollama
from typing import Dict, List, Optional, Any
from src.core.config import settings
import logging

logger = logging.getLogger(__name__)

class OllamaClient:
    """Client for interacting with Ollama local LLM server"""
    
    def __init__(self, model: str = settings.OLLAMA_MODEL):
        self.model = model
        self.client = ollama.Client()
        
    def generate_response(
        self, 
        prompt: str, 
        system_prompt: Optional[str] = None,
        temperature: float = settings.TEMPERATURE,
        max_tokens: int = settings.MAX_TOKENS
    ) -> str:
        """Generate response from the local LLM"""
        try:
            logger.info(f"Generating response with model: {self.model}")
            logger.debug(f"System prompt length: {len(system_prompt) if system_prompt else 0}")
            logger.debug(f"User prompt length: {len(prompt)}")
            
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            response = self.client.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            )
            
            result = response["message"]["content"].strip()
            logger.info(f"Generated response length: {len(result)}")
            return result
            
        except ollama.ResponseError as e:
            logger.error(f"Ollama response error: {e}")
            logger.error(f"Error status: {e.status_code}")
            logger.error(f"Error body: {e.error}")
            return f"I'm having trouble connecting to the AI model. Error: {str(e)}"
        except Exception as e:
            logger.error(f"Unexpected error generating response: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            return f"I apologize, but I'm having trouble processing your request right now. Please try again."
    
    def test_connection(self) -> bool:
        """Test if Ollama is accessible"""
        try:
            self.client.list()
            return True
        except Exception as e:
            logger.error(f"Ollama connection failed: {e}")
            return False

# Global LLM client instance
llm_client = OllamaClient()
