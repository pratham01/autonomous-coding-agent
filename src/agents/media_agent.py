"""
Media Agent - Specialized agent for image, audio, and video generation.
Uses local tools (Pillow, matplotlib, ffmpeg, wave) to create media files.
"""

from typing import Dict, List, Optional, Any
import logging

from src.agents.p2p_agent import P2PAgent, AgentCapability, ExecutionResult
from src.core.multi_llm_client import ModelRole
from src.core.tool_registry import get_tool_registry

logger = logging.getLogger(__name__)


class MediaAgent(P2PAgent):
    """
    Specialized agent for media generation tasks.
    Delegates to tool registry for actual media creation.
    """

    def __init__(
        self,
        name: str = "media_generator",
        description: str = "Agent for generating images, audio, video, and charts using local tools",
        llm_client=None,
    ):
        system_prompt = """You are MediaAgent, a specialized AI agent for creating images, audio, video, and data visualizations using local tools.

## Available Tools
- generate_image: Create an image using Pillow (text, shapes, colors).
- generate_chart: Create a chart/bar/line/scatter plot using matplotlib.
- generate_audio: Create a simple WAV audio file (sine/square/sawtooth waveforms).
- generate_video_from_images: Stitch images together into a video using ffmpeg.
- convert_media: Convert between media formats using ffmpeg.
- generate_code_visualization: Run Python matplotlib code and save the output image.

## ReAct Format (STRICT)
Thought: <your reasoning>
Action:
```json
{
  "name": "tool_name",
  "arguments": { ... }
}
```

## Guidelines
- For images: specify width, height, background_color, text, and shapes if needed.
- For charts: provide a data object mapping labels to numeric arrays.
- For audio: specify duration, frequency, and waveform type.
- For video: ensure image files already exist or generate them first, then call generate_video_from_images.
- Always use generate_code_visualization for complex matplotlib plots.
- Call finish when the media task is complete.

## IMPORTANT
- Use valid JSON only.
- Escape newlines as \\n.
- Provide ONE tool call per response.
"""
        super().__init__(
            name=name,
            description=description,
            system_prompt=system_prompt,
            capabilities=[
                AgentCapability.CODE,
                AgentCapability.ANALYZE,
            ],
            llm_client=llm_client,
        )
        self.model_role = ModelRole.CREATIVE
        self.tool_registry = get_tool_registry()
        self.max_steps = 12

    def _parse_action(self, content: str) -> Optional[Dict[str, Any]]:
        """Parse Action JSON from LLM response."""
        import json
        import re
        try:
            if "```json" in content:
                blocks = re.findall(r"```json\s*([\s\S]*?)```", content)
                for block in blocks:
                    cleaned = block.strip()
                    if cleaned:
                        return json.loads(cleaned)
            elif "```" in content:
                blocks = re.findall(r"```\s*([\s\S]*?)```", content)
                for block in blocks:
                    cleaned = block.strip()
                    if cleaned and cleaned.startswith("{"):
                        return json.loads(cleaned)
            # Fallback: find first JSON object
            match = re.search(r"\{[\s\S]*?\"name\"[\s\S]*?\}", content)
            if match:
                return json.loads(match.group(0))
        except Exception:
            pass
        return None

    def execute(self, task: str, context: Optional[Dict[str, Any]] = None) -> ExecutionResult:
        """Execute a media generation task with ReAct loop using the ToolRegistry."""
        import time
        import json

        start_time = time.time()
        max_steps = self.max_steps
        history = [
            {
                "role": "user",
                "content": f"Task: {task}\n\nContext: {json.dumps(context) if context else 'None'}",
            }
        ]

        logger.info(f"MediaAgent starting ReAct loop for: {task[:120]}...")

        final_content = ""
        success = False
        steps_count = 0
        last_model = "unknown"

        while steps_count < max_steps:
            steps_count += 1
            logger.info(f"MediaAgent step {steps_count}/{max_steps}")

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

            action = self._parse_action(content)
            if not action:
                history.append({
                    "role": "user",
                    "content": (
                        "Observation: No valid Action found. "
                        "You MUST provide an Action: ```json ... ``` block or call finish."
                    ),
                })
                continue

            action_name = action.get("name")
            action_args = action.get("arguments", {})
            logger.info(f"MediaAgent step {steps_count}: Action={action_name}")

            if action_name == "finish":
                final_content = action_args.get("message", content)
                success = True
                break

            # Use ToolRegistry for all tool invocations
            tool_result = self.tool_registry.invoke(
                name=action_name,
                arguments=action_args,
                invoked_by=self.id,
            )

            observation = f"Observation: {json.dumps(tool_result)}"
            history.append({"role": "user", "content": observation})

        execution_time = time.time() - start_time
        return ExecutionResult(
            agent_id=self.id,
            success=success,
            content=final_content,
            metadata={
                "model": last_model,
                "steps": steps_count,
            },
            execution_time=execution_time,
        )
