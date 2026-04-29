"""
Research Agent - Advanced Web research and information gathering.
Uses a ReAct loop to search, browse and summarize web content.
"""

from typing import Dict, List, Optional, Any, Union
import logging
import json
import re
import uuid
import time
from pathlib import Path

from src.agents.p2p_agent import P2PAgent, AgentCapability, ExecutionResult
from src.core.multi_llm_client import MultiLLMClient, ModelRole
from src.core.tool_registry import get_tool_registry, ToolCategory

logger = logging.getLogger(__name__)

def _build_research_system_prompt(tool_registry) -> str:
    """Build research-specific system prompt with ReAct instructions."""
    tools = tool_registry.list_tools()
    tool_desc_lines = []
    # Only show WEB tools to ResearchAgent to keep it focused
    for t in tools:
        if t.category == ToolCategory.WEB:
            tool_desc_lines.append(t.to_prompt_description())

    tools_text = "\n".join(tool_desc_lines)

    return f"""You are ResearchAgent, an expert autonomous researcher.
Your goal is to find, analyze, and summarize information from the web.
You solve tasks by thinking and using tools in a ReAct loop.

## ReAct Format (STRICT)
Thought: <your reasoning about what information you need and which tool to use>
Action:
```json
{{
  "name": "tool_name",
  "arguments": {{
    "arg1": "value1"
  }}
}}
```

## Available Tools
{tools_text}
- finish(message: str): Call this when you have gathered and summarized all requested information.

## IMPORTANT: JSON Rules
- Use valid JSON only.
- Provide ONLY ONE tool call per response.

## Guidelines
- Use ONLY the tools you actually need for the task.
- If you need news or info, use 'web_search' with a specific query.
- Use 'web_fetch' to get full content from promising URLs found in search results.
- Use 'web_summarize' for long articles.
- Cite your sources (URLs).
- Call 'finish' as soon as you have a clear answer.
"""

class ResearchAgent(P2PAgent):
    """
    Advanced autonomous research agent with web capabilities.
    Uses the global ToolRegistry and a ReAct loop.
    """

    def __init__(
        self,
        name: str = "research_agent",
        description: str = "Advanced research agent with web search and content analysis",
        llm_client: Optional[MultiLLMClient] = None,
        max_steps: int = 10,
    ):
        self.tool_registry = get_tool_registry()
        system_prompt = _build_research_system_prompt(self.tool_registry)

        super().__init__(
            name=name,
            description=description,
            system_prompt=system_prompt,
            capabilities=[
                AgentCapability.SEARCH,
                AgentCapability.FETCH,
                AgentCapability.SUMMARIZE,
                AgentCapability.ANALYZE,
            ],
            llm_client=llm_client,
        )
        self.model_role = ModelRole.REASONING
        self.max_steps = max_steps
        self.execution_history: List[ExecutionResult] = []

    def _parse_action(self, content: str) -> Optional[Dict[str, Any]]:
        """Parse Action JSON from LLM response."""
        try:
            if "```json" in content:
                blocks = re.findall(r"```json\s*([\s\S]*?)```", content)
                for block in blocks:
                    cleaned = block.strip()
                    if cleaned:
                        return json.loads(cleaned)
            match = re.search(r"\{[\s\S]*?\"name\"[\s\S]*?\}", content)
            if match:
                return json.loads(match.group(0))
        except Exception:
            pass
        return None

    def _execute_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool via the ToolRegistry."""
        if name == "finish":
            return {"success": True, "message": args.get("message", "")}

        tool = self.tool_registry.get(name)
        if not tool:
            return {"success": False, "error": f"Unknown tool: {name}"}

        return self.tool_registry.invoke(name, args, invoked_by=self.id)

    def execute(self, task: str, context: Optional[Dict[str, Any]] = None) -> ExecutionResult:
        """Execute a research task with ReAct loop."""
        import time
        start_time = time.time()
        max_steps = self.max_steps
        history = [
            {"role": "user", "content": f"Task: {task}\n\nContext: {json.dumps(context) if context else 'None'}"}
        ]

        logger.info(f"ResearchAgent starting ReAct loop for task: {task[:100]}...")

        final_content = ""
        success = False
        steps_count = 0
        last_model = "unknown"

        while steps_count < max_steps:
            steps_count += 1
            
            result = self.llm_client.generate_response(
                messages=history,
                system_prompt=self.system_prompt,
                model_role=self.model_role,
                fallback=True,
            )

            if not result.get("success"):
                return ExecutionResult(
                    agent_id=self.id,
                    success=False,
                    content="LLM call failed",
                    error=result.get("error"),
                    execution_time=time.time() - start_time,
                )

            content = result.get("content", "")
            last_model = result.get("model", "unknown")
            history.append({"role": "assistant", "content": content})

            # Parse Action
            action = self._parse_action(content)
            if not action:
                history.append({
                    "role": "user",
                    "content": "Observation: No valid Action block found. Use ```json {\"name\": \"...\", \"arguments\": {...}} ```"
                })
                continue

            action_name = action.get("name")
            action_args = action.get("arguments", {})

            if action_name == "finish":
                final_content = action_args.get("message", content)
                success = True
                break

            # Execute Tool
            tool_result = self._execute_tool(action_name, action_args)
            observation = f"Observation: {json.dumps(tool_result)}"
            history.append({"role": "user", "content": observation})

        if not success and steps_count >= max_steps:
            final_content = f"Research incomplete after {max_steps} steps. Current info: {content}"

        execution_time = time.time() - start_time
        return ExecutionResult(
            agent_id=self.id,
            success=success,
            content=final_content,
            metadata={"model": last_model, "steps": steps_count},
            execution_time=execution_time
        )
