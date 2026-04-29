"""Configuration settings for the offline autonomous coding agent."""

import os
from typing import Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # Server settings
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    DEBUG: bool = True
    
    # Ollama settings
    OLLAMA_HOST: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3:latest"
    
    # Database settings
    DATABASE_URL: str = "sqlite:///./agent.db"

    # Agent settings
    MAX_TOKENS: int = 1000
    TEMPERATURE: float = 0.7

    class Config:
        env_file = ".env"

settings = Settings()
