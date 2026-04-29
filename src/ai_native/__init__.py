"""
AI-native application layer.

Provides a modern orchestration surface on top of the existing agents,
tools, plugins, and self-improvement modules.
"""

from src.ai_native.main_agent import SelfImprovingMainAgent, get_main_agent

__all__ = ["SelfImprovingMainAgent", "get_main_agent"]
