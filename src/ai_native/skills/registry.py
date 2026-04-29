"""
Skill registry for AI-native execution.

Agents remain responsible for domain-specific delegated work.
Skills capture reusable capabilities that can be selected per task.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SkillDefinition:
    id: str
    name: str
    description: str
    category: str
    tools: List[str] = field(default_factory=list)


class SkillRegistry:
    """Lightweight registry of reusable execution skills."""

    def __init__(self) -> None:
        self._skills: Dict[str, SkillDefinition] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        defaults = [
            SkillDefinition(
                id="task_planning",
                name="Task Planning",
                description="Analyze goals, decompose tasks, and create step dependencies.",
                category="reasoning",
            ),
            SkillDefinition(
                id="subagent_routing",
                name="Subagent Routing",
                description="Select the best specialized agent for each execution step.",
                category="orchestration",
            ),
            SkillDefinition(
                id="tool_execution",
                name="Tool Execution",
                description="Use registered tools to read, write, search, execute, and inspect the workspace.",
                category="tools",
                tools=["read_file", "write_file", "search_text", "execute_shell", "run_python"],
            ),
            SkillDefinition(
                id="plugin_extension",
                name="Plugin Extension",
                description="Load external plugins that add tools or agent types at runtime.",
                category="extensions",
            ),
            SkillDefinition(
                id="knowledge_graphing",
                name="Knowledge Graphing",
                description="Build an execution knowledge graph with lifecycle, tools, plugins, and components.",
                category="observability",
            ),
            SkillDefinition(
                id="self_improvement",
                name="Self Improvement",
                description="Record executions, analyze outcomes, and generate optimizations for future runs.",
                category="learning",
            ),
            SkillDefinition(
                id="coding_workflow",
                name="Coding Workflow",
                description="Use coding specialists and tools for code generation, edits, testing, and verification.",
                category="specialized",
            ),
            SkillDefinition(
                id="research_workflow",
                name="Research Workflow",
                description="Use research specialists for analysis, gathering context, and summarization.",
                category="specialized",
            ),
        ]
        for skill in defaults:
            self._skills[skill.id] = skill

    def list_skills(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": skill.id,
                "name": skill.name,
                "description": skill.description,
                "category": skill.category,
                "tools": skill.tools,
            }
            for skill in self._skills.values()
        ]

    def get_skill(self, skill_id: str) -> Optional[SkillDefinition]:
        return self._skills.get(skill_id)

    def recommend_skills(self, task: str, context: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Select a practical skill set for the given task."""
        task_lower = (task or "").lower()
        selected = {
            "task_planning",
            "subagent_routing",
            "tool_execution",
            "knowledge_graphing",
            "self_improvement",
        }

        if any(word in task_lower for word in ["code", "fix", "bug", "python", "file", "test", "refactor"]):
            selected.add("coding_workflow")
        if any(word in task_lower for word in ["research", "search", "analyze", "compare", "web"]):
            selected.add("research_workflow")
        if context and context.get("plugins_enabled", True):
            selected.add("plugin_extension")

        return [
            {
                "id": self._skills[skill_id].id,
                "name": self._skills[skill_id].name,
                "category": self._skills[skill_id].category,
            }
            for skill_id in selected
            if skill_id in self._skills
        ]


_skill_registry: Optional[SkillRegistry] = None


def get_skill_registry() -> SkillRegistry:
    global _skill_registry
    if _skill_registry is None:
        _skill_registry = SkillRegistry()
    return _skill_registry
