"""
CodingEngineer - Advanced Autonomous Coding Agent
Similar to Claude Code, Codex, Manus Agent capabilities
- Full file operations (read, write, execute)
- Multi-file project support
- Test generation and execution
- Git integration
- Code analysis and refactoring
"""

from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
import subprocess
import os
import re
import json
import uuid
import logging
from pathlib import Path

from src.agents.p2p_agent import P2PAgent, AgentCapability, ExecutionResult
from src.core.multi_llm_client import MultiLLMClient, ModelRole
from src.core.event_bus import emit_tool_used
from src.core.tool_registry import get_tool_registry, ToolCategory

logger = logging.getLogger(__name__)


@dataclass
class FileOperation:
    """Represents a file operation to be performed"""
    operation: str  # read, write, execute, delete, create_dir
    path: str
    content: Optional[str] = None
    language: Optional[str] = None


@dataclass
class CodeAnalysis:
    """Results of code analysis"""
    issues: List[Dict[str, str]] = field(default_factory=dict)
    suggestions: List[str] = field(default_factory=list)
    complexity: int = 0
    lines_of_code: int = 0


def _build_system_prompt(tool_registry) -> str:
    """Build system prompt dynamically from registered tools."""
    tools = tool_registry.list_tools()
    tool_desc_lines = []
    for t in tools:
        if t.category in (
            ToolCategory.FILE_SYSTEM,
            ToolCategory.SHELL,
            ToolCategory.CODE_EXECUTION,
            ToolCategory.MEDIA,
            ToolCategory.AGENT,
        ):
            tool_desc_lines.append(t.to_prompt_description())

    tools_text = "\n".join(tool_desc_lines)

    return f"""You are CodingEngineer, an advanced autonomous coding agent.
You solve tasks by thinking and using tools in a ReAct loop.

You follow a structured 5-phase project lifecycle:
1. DISCOVER: Explore codebase, search documentation, analyze history.
2. DESIGN: Plan the solution, develop tech specs, define architecture.
3. BUILD: Implement code, write and execute tests, create commits.
4. DEPLOY: Automate CI/CD, configure environments, manage deployments.
5. SUPPORT & SCALE: Debug errors, refactor at scale, monitor performance.

## ReAct Format (STRICT)
Thought: <your reasoning about the current state and which lifecycle phase you are in>
Action:
```json
{{
  "name": "tool_name",
  "arguments": {{
    "arg1": "value1"
  }}
}}
```

## Example Loop
User: Create 'hello.py' and run it.
Assistant:
Thought: I need to create the file first.
Action:
```json
{{
  "name": "write_file",
  "arguments": {{
    "file_path": "hello.py",
    "content": "print('hello')"
  }}
}}
```
User: Observation: {{"success": true}}
Assistant:
Thought: Now I will run the file.
Action:
```json
{{
  "name": "execute_shell",
  "arguments": {{
    "command": "python3 hello.py"
  }}
}}
```
User: Observation: {{"stdout": "hello\\n"}}
Assistant:
Thought: The task is complete.
Action:
```json
{{
  "name": "finish",
  "arguments": {{
    "message": "Successfully created and ran hello.py"
  }}
}}
```

## IMPORTANT: JSON Rules
- Use valid JSON only.
- Use double quotes for strings.
- Escape newlines in strings as \\\\n.
- DO NOT use triple quotes inside the JSON block.
- Provide ONLY ONE tool call per response.

## Available Tools
{tools_text}
- finish(message: str): Call this when the task is fully completed.

## Guidelines
- Always think before you act.
- If you need to "save" or "create" a file, you MUST use 'write_file'.
- ALWAYS use 'write_file' before 'execute_shell' if you want the code to persist.
- Use 'create_project' to scaffold a new project structure.
- Use 'search_text' to find strings across files.
- Use 'generate_image' / 'generate_chart' for visual outputs.
- Verify your changes by running code or tests.
- Use 'finish' only when you are certain the task is fully completed.
"""


class CodingEngineer(P2PAgent):
    """
    Advanced autonomous coding agent with full-stack capabilities.
    Can read, write, execute code and manage entire projects.
    Uses the global ToolRegistry for tool execution.
    """

    def __init__(
        self,
        name: str = "coding_engineer",
        description: str = "Advanced coding agent with file operations, execution, and project management",
        llm_client: Optional[MultiLLMClient] = None,
        workspace_root: str = "./workspace",
        max_steps: int = 20,
    ):
        # Use global tool registry and build dynamic prompt
        self.tool_registry = get_tool_registry()
        system_prompt = _build_system_prompt(self.tool_registry)

        super().__init__(
            name=name,
            description=description,
            system_prompt=system_prompt,
            capabilities=[
                AgentCapability.CODE,
                AgentCapability.ANALYZE,
                AgentCapability.SEARCH,
                AgentCapability.FETCH,
            ],
            llm_client=llm_client,
        )
        self.model_role = ModelRole.CODE
        self.workspace_root = Path(workspace_root)
        self._ensure_workspace()
        self.execution_history: List[Dict[str, Any]] = []
        self.max_steps = max_steps

    def _ensure_workspace(self):
        """Ensure workspace directory exists"""
        self.workspace_root.mkdir(parents=True, exist_ok=True)

    def get_workspace_path(self, relative_path: str) -> Path:
        """Get absolute path for workspace file"""
        # Prevent directory traversal
        safe_path = relative_path.lstrip("/").replace("..", "")
        return self.workspace_root / safe_path

    def _parse_action(self, content: str) -> Optional[Dict[str, Any]]:
        """Parse Action JSON from LLM response robustly."""
        try:
            # Try fenced json blocks first
            if "```json" in content:
                blocks = re.findall(r"```json\s*([\s\S]*?)```", content)
                for block in blocks:
                    cleaned = block.strip()
                    if cleaned:
                        return json.loads(cleaned)
            # Try generic fenced blocks
            if "```" in content:
                blocks = re.findall(r"```\s*([\s\S]*?)```", content)
                for block in blocks:
                    cleaned = block.strip()
                    if cleaned and cleaned.startswith("{"):
                        return json.loads(cleaned)
            # Fallback: find first JSON object with name key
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

        result = self.tool_registry.invoke(name, args, invoked_by=self.id)

        # Emit event for observability
        success = result.get("success", False)
        summary = str(result.get("result", result.get("stdout", result.get("error", "No details"))))[:200]
        emit_tool_used(
            agent_id=self.id,
            tool_name=name,
            arguments=args,
            success=success,
            result_summary=summary,
        )
        return result

    def execute(self, task: str, context: Optional[Dict[str, Any]] = None) -> ExecutionResult:
        """Execute a coding task with ReAct loop using the ToolRegistry."""
        import time
        start_time = time.time()
        max_steps = self.max_steps
        history = [
            {"role": "user", "content": f"Task: {task}\n\nContext: {json.dumps(context) if context else 'None'}"}
        ]

        logger.info(f"CodingEngineer starting ReAct loop for task: {task[:120]}...")
        logger.info(f"System prompt length: {len(self.system_prompt)} chars")
        logger.info(f"System prompt preview (first 200 chars): {self.system_prompt[:200]}...")

        final_content = ""
        success = False
        steps_count = 0
        last_model = "unknown"

        while steps_count < max_steps:
            steps_count += 1
            logger.info(f"Step {steps_count}/{max_steps}")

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
            logger.info(f"Step {steps_count} Response (first 300 chars): {content[:300]}...")
            history.append({"role": "assistant", "content": content})

            # Parse Action
            action = self._parse_action(content)
            if not action:
                logger.warning(f"Step {steps_count}: Failed to parse action")
                history.append({
                    "role": "user",
                    "content": (
                        "Observation: No valid Action found. "
                        "You MUST provide an Action: ```json ... ``` block or call 'finish'. "
                        "Your response MUST strictly follow the 'Thought:' and 'Action:' format."
                    ),
                })
                continue

            action_name = action.get("name")
            action_args = action.get("arguments", {})
            logger.info(f"Step {steps_count}: Action={action_name}")

            if action_name == "finish":
                final_content = action_args.get("message", content)
                success = True
                break

            # Execute via ToolRegistry
            tool_result = self._execute_tool(action_name, action_args)
            observation = f"Observation: {json.dumps(tool_result)}"
            history.append({"role": "user", "content": observation})

        if not success and steps_count >= max_steps:
            final_content = f"Reached maximum steps ({max_steps}) without completion."

        execution_time = time.time() - start_time
        self.execution_history.append({
            "task": task,
            "execution_time": execution_time,
            "success": success,
            "steps": steps_count,
        })

        return ExecutionResult(
            agent_id=self.id,
            success=success,
            content=final_content,
            metadata={
                "model": last_model,
                "steps": steps_count,
                "workspace": str(self.workspace_root),
            },
            execution_time=execution_time,
        )

    def _detect_language(self, file_path: str) -> str:
        """Detect programming language from file extension"""
        ext_map = {
            ".py": "python",
            ".js": "javascript",
            ".ts": "typescript",
            ".jsx": "javascript",
            ".tsx": "typescript",
            ".go": "go",
            ".rs": "rust",
            ".java": "java",
            ".cpp": "cpp",
            ".c": "c",
            ".rb": "ruby",
            ".php": "php",
            ".swift": "swift",
            ".kt": "kotlin",
            ".sh": "bash",
            ".sql": "sql",
            ".html": "html",
            ".css": "css",
            ".json": "json",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".md": "markdown"
        }
        ext = Path(file_path).suffix.lower()
        return ext_map.get(ext, "text")

    def _detect_test_framework(self, test_path: str) -> str:
        """Detect testing framework"""
        if not test_path:
            # Check for common test files
            if (self.workspace_root / "pytest.ini").exists():
                return "pytest"
            if (self.workspace_root / "package.json").exists():
                return "jest"
            if (self.workspace_root / "Cargo.toml").exists():
                return "cargo"
            return "pytest"

        test_path_lower = test_path.lower()
        if "pytest" in test_path_lower or test_path_lower.endswith(".py"):
            return "pytest"
        if "jest" in test_path_lower or test_path_lower.endswith(".test.js"):
            return "jest"
        if "cargo" in test_path_lower:
            return "cargo"
        return "pytest"

    def _build_execution_command(self, language: str, code: str, args: List[str]) -> List[str]:
        """Build command to execute code"""
        cmd_map = {
            "python": ["python3", "-c", code] if not args else ["python3", "-c", code, *args],
            "javascript": ["node", "-e", code] if not args else ["node", "-e", code, *args],
            "bash": ["bash", "-c", code],
            "shell": ["bash", "-c", code],
            "go": ["go", "run", code],
            "ruby": ["ruby", "-e", code],
            "php": ["php", "-r", code],
        }
        return cmd_map.get(language, ["python3", code] + (args or []))

    def _build_test_command(self, framework: str, test_path: str) -> List[str]:
        """Build command to run tests"""
        if framework == "pytest":
            cmd = ["pytest", "-v", "--tb=short"]
            if test_path:
                cmd.append(test_path)
            return cmd
        elif framework == "jest":
            return ["npm", "test", "--", "--coverage"] + ([test_path] if test_path else [])
        elif framework == "cargo":
            return ["cargo", "test", "--", "--nocapture"]
        return ["pytest", "-v"]

    def _parse_test_results(self, stdout: str, stderr: str) -> Dict[str, Any]:
        """Parse test framework output"""
        output = stdout + stderr

        # pytest pattern
        passed = len(re.findall(r'PASSED', output))
        failed = len(re.findall(r'FAILED', output))
        errors = len(re.findall(r'ERROR', output))

        if passed or failed or errors:
            return {"passed": passed, "failed": failed, "errors": errors}

        return {"raw": output[:500]}

    def _parse_file_operations(self, task: str) -> List[Dict[str, str]]:
        """Parse file operations from task description"""
        ops = []
        task_lower = task.lower()

        # Detect file operations
        if "create" in task_lower and ("file" in task_lower or "directory" in task_lower):
            ops.append({"type": "create", "description": task})
        if "write" in task_lower or "save" in task_lower:
            ops.append({"type": "write", "description": task})
        if "read" in task_lower or "show" in task_lower:
            ops.append({"type": "read", "description": task})
        if "delete" in task_lower or "remove" in task_lower:
            ops.append({"type": "delete", "description": task})
        if "run" in task_lower or "execute" in task_lower:
            ops.append({"type": "execute", "description": task})

        return ops

    def _build_capabilities_info(self) -> str:
        """Build capabilities information for the prompt"""
        return f"""## Available Capabilities

**Workspace**: {self.workspace_root}

**File Operations**:
- read_file(path) - Read file content
- write_file(path, content) - Write content to file
- delete_file(path) - Delete file
- list_files(directory) - List directory contents

**Code Execution**:
- execute_code(code, language) - Execute code inline
- execute_code(file_path) - Execute file

**Testing**:
- run_tests(test_path, framework) - Run test suite

**Analysis**:
- analyze_code(code/file_path) - Analyze for issues and complexity

**Git**:
- git_init(repo_name) - Initialize repository
- git_commit(message) - Commit changes"""


# Global instance
_coding_engineer = None


def get_coding_engineer() -> CodingEngineer:
    """Get or create the coding engineer instance"""
    global _coding_engineer
    if _coding_engineer is None:
        _coding_engineer = CodingEngineer()
    return _coding_engineer
