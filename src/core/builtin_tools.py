"""
Built-in Tools - Core tool implementations registered with the ToolRegistry.

Provides file, shell, project, search, and git tools that any agent can invoke.
Follows the Model Context Protocol (MCP) pattern.
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
import logging
import subprocess
import shutil
import json
import re
import os

from src.core.tool_registry import (
    ToolRegistry,
    Tool,
    ToolCategory,
    ToolParameter,
    get_tool_registry,
)

logger = logging.getLogger(__name__)


class WorkspaceTools:
    """File and workspace operations."""

    def __init__(self, workspace_root: str = "./workspace"):
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, relative_path: str) -> Path:
        """Resolve a path securely within the workspace."""
        # Prevent directory traversal
        safe = relative_path.strip().lstrip("/")
        # Remove any .. sequences
        safe = re.sub(r"\.\.+", "", safe)
        return self.workspace_root / safe

    def read_file(self, file_path: str) -> Dict[str, Any]:
        """Read a file from the workspace."""
        try:
            full_path = self._resolve(file_path)
            if not full_path.exists():
                return {"success": False, "error": f"File not found: {file_path}"}
            if not full_path.is_file():
                return {"success": False, "error": f"Not a file: {file_path}"}
            content = full_path.read_text(encoding="utf-8")
            return {
                "success": True,
                "content": content,
                "path": str(full_path),
                "size": len(content),
                "lines": len(content.splitlines()),
            }
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {e}")
            return {"success": False, "error": str(e)}

    def write_file(self, file_path: str, content: str) -> Dict[str, Any]:
        """Write content to a file in the workspace. Creates parent directories if needed."""
        try:
            full_path = self._resolve(file_path)
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_text(content, encoding="utf-8")
            return {
                "success": True,
                "path": str(full_path),
                "lines": len(content.splitlines()),
                "size": len(content),
            }
        except Exception as e:
            logger.error(f"Error writing file {file_path}: {e}")
            return {"success": False, "error": str(e)}

    def delete_file(self, file_path: str) -> Dict[str, Any]:
        """Delete a file from the workspace."""
        try:
            full_path = self._resolve(file_path)
            if not full_path.exists():
                return {"success": False, "error": f"File not found: {file_path}"}
            if full_path.is_dir():
                shutil.rmtree(full_path)
            else:
                full_path.unlink()
            return {"success": True, "path": str(full_path)}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def list_files(self, directory: str = "") -> Dict[str, Any]:
        """List files in a workspace directory."""
        try:
            full_path = self._resolve(directory)
            if not full_path.exists():
                return {"success": False, "error": f"Directory not found: {directory}"}
            files = []
            for item in full_path.rglob("*"):
                rel = item.relative_to(full_path)
                files.append({
                    "path": str(rel),
                    "name": item.name,
                    "size": item.stat().st_size if item.is_file() else 0,
                    "is_dir": item.is_dir(),
                    "modified": item.stat().st_mtime,
                })
            return {"success": True, "files": files, "directory": str(full_path)}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def create_directory(self, directory: str) -> Dict[str, Any]:
        """Create a directory in the workspace."""
        try:
            full_path = self._resolve(directory)
            full_path.mkdir(parents=True, exist_ok=True)
            return {"success": True, "path": str(full_path)}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def move_file(self, source: str, destination: str) -> Dict[str, Any]:
        """Move or rename a file or directory within the workspace."""
        try:
            src = self._resolve(source)
            dst = self._resolve(destination)
            if not src.exists():
                return {"success": False, "error": f"Source not found: {source}"}
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            return {"success": True, "source": str(src), "destination": str(dst)}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def search_text(self, query: str, directory: str = "", file_pattern: str = "*") -> Dict[str, Any]:
        """Search for text within files in the workspace."""
        try:
            base = self._resolve(directory)
            if not base.exists():
                return {"success": False, "error": f"Directory not found: {directory}"}
            matches = []
            for item in base.rglob(file_pattern):
                if not item.is_file():
                    continue
                try:
                    content = item.read_text(encoding="utf-8", errors="ignore")
                    if query in content:
                        lines = content.splitlines()
                        found_lines = [
                            {"line": i + 1, "text": line.strip()}
                            for i, line in enumerate(lines)
                            if query in line
                        ]
                        matches.append({
                            "file": str(item.relative_to(self.workspace_root)),
                            "matches": found_lines[:20],
                        })
                except Exception:
                    continue
            return {"success": True, "matches": matches, "count": len(matches)}
        except Exception as e:
            return {"success": False, "error": str(e)}


    def get_temp_dir(self) -> Dict[str, Any]:
        """Get the system temporary directory."""
        import tempfile
        return {"success": True, "path": tempfile.gettempdir()}

    def get_os_info(self) -> Dict[str, Any]:
        """Get information about the operating system."""
        import platform
        return {
            "success": True,
            "os": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
        }

    def get_current_time(self) -> Dict[str, Any]:
        """Get the current system time."""
        from datetime import datetime
        now = datetime.now()
        return {
            "success": True,
            "timestamp": now.timestamp(),
            "iso": now.isoformat(),
            "pretty": now.strftime("%Y-%m-%d %H:%M:%S"),
        }


class ShellTools:
    """Shell and process execution tools."""

    def __init__(self, workspace_root: str = "./workspace"):
        self.workspace_root = Path(workspace_root).resolve()

    def execute_shell(self, command: str, cwd: str = "", timeout: int = 30) -> Dict[str, Any]:
        """Execute a shell command. Prefer 'bash -c' for complex commands."""
        try:
            workdir = self.workspace_root / cwd.strip("/") if cwd else self.workspace_root
            workdir = workdir.resolve()
            # Security: restrict to workspace subtree
            if not str(workdir).startswith(str(self.workspace_root)):
                return {"success": False, "error": "Working directory outside workspace is not allowed"}
            workdir.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(workdir),
            )
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": f"Execution timed out after {timeout}s"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def run_python(self, code: str, args: Optional[List[str]] = None) -> Dict[str, Any]:
        """Run inline Python code."""
        try:
            result = subprocess.run(
                ["python3", "-c", code, *(args or [])],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=str(self.workspace_root),
            )
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}


class ProjectTools:
    """Project scaffolding and structure tools."""

    def __init__(self, workspace_root: str = "./workspace"):
        self.workspace_root = Path(workspace_root).resolve()

    def create_project(self, name: str, language: str = "python", template: str = "default") -> Dict[str, Any]:
        """Create a new project with standard directory structure."""
        try:
            project_path = self.workspace_root / name
            project_path.mkdir(parents=True, exist_ok=True)

            if language == "python":
                (project_path / "src").mkdir(exist_ok=True)
                (project_path / "tests").mkdir(exist_ok=True)
                (project_path / "docs").mkdir(exist_ok=True)
                (project_path / "src" / "__init__.py").write_text("", encoding="utf-8")
                (project_path / "main.py").write_text("# Main entry point\n\ndef main():\n    pass\n\nif __name__ == '__main__':\n    main()\n", encoding="utf-8")
                (project_path / "README.md").write_text(f"# {name}\n\nDescription here.\n", encoding="utf-8")
                (project_path / "requirements.txt").write_text("# Add dependencies here\n", encoding="utf-8")
            elif language == "javascript" or language == "typescript":
                (project_path / "src").mkdir(exist_ok=True)
                (project_path / "tests").mkdir(exist_ok=True)
                ext = "ts" if language == "typescript" else "js"
                (project_path / f"index.{ext}").write_text("// Entry point\n", encoding="utf-8")
                (project_path / "package.json").write_text(
                    json.dumps({"name": name, "version": "1.0.0", "main": f"index.{ext}"}, indent=2),
                    encoding="utf-8",
                )
            elif language == "go":
                (project_path / "cmd").mkdir(exist_ok=True)
                (project_path / "pkg").mkdir(exist_ok=True)
                (project_path / "cmd" / "main.go").write_text("package main\n\nfunc main() {\n\t// TODO\n}\n", encoding="utf-8")
                (project_path / "go.mod").write_text(f"module {name}\n\ngo 1.21\n", encoding="utf-8")
            elif language == "rust":
                (project_path / "src").mkdir(exist_ok=True)
                (project_path / "src" / "main.rs").write_text("fn main() {\n    println!(\"Hello, world!\");\n}\n", encoding="utf-8")
                (project_path / "Cargo.toml").write_text(
                    f"[package]\nname = \"{name}\"\nversion = \"1.0.0\"\nedition = \"2021\"\n",
                    encoding="utf-8",
                )
            elif language == "html" or language == "web":
                (project_path / "css").mkdir(exist_ok=True)
                (project_path / "js").mkdir(exist_ok=True)
                (project_path / "assets").mkdir(exist_ok=True)
                (project_path / "index.html").write_text(
                    "<!DOCTYPE html>\n<html>\n<head><title></title></head>\n<body></body>\n</html>",
                    encoding="utf-8",
                )
            else:
                (project_path / "README.md").write_text(f"# {name}\n", encoding="utf-8")

            return {
                "success": True,
                "project_path": str(project_path),
                "language": language,
                "template": template,
            }
        except Exception as e:
            logger.error(f"Error creating project {name}: {e}")
            return {"success": False, "error": str(e)}


class AgentTools:
    """Tools for managing and creating agents dynamically."""

    def register_dynamic_agent(
        self,
        name: str,
        description: str,
        system_prompt: str,
        capabilities: List[str]
    ) -> Dict[str, Any]:
        """Register a new specialized agent type dynamically."""
        try:
            from src.agents.agent_registry import agent_registry
            from src.agents.p2p_agent import AgentCapability, P2PAgent
            
            # Map string capabilities to Enum
            caps = []
            for c in capabilities:
                try:
                    caps.append(AgentCapability(c.lower()))
                except ValueError:
                    # Fallback for common capability names
                    mapping = {
                        "search": AgentCapability.SEARCH,
                        "fetch": AgentCapability.FETCH,
                        "code": AgentCapability.CODE,
                        "analyze": AgentCapability.ANALYZE,
                        "discovery": AgentCapability.DISCOVERY,
                        "summarize": AgentCapability.SUMMARIZE,
                        "report": AgentCapability.REPORT
                    }
                    if c.lower() in mapping:
                        caps.append(mapping[c.lower()])
                    else:
                        logger.warning(f"Unknown capability: {c}")

            # Define a factory that creates this specialized agent
            # We use a wrapper to capture the current name/prompt/caps
            def create_factory(n, d, sp, c):
                return lambda: P2PAgent(
                    name=n,
                    description=d,
                    system_prompt=sp,
                    capabilities=c
                )

            agent_registry.register_agent_type(
                name=name,
                description=description,
                capabilities=caps,
                factory=create_factory(name, description, system_prompt, caps),
                system_prompt_template=system_prompt
            )

            return {
                "success": True,
                "message": f"Successfully registered new agent type: {name}",
                "agent_name": name,
                "capabilities": [c.value for c in caps]
            }
        except Exception as e:
            logger.error(f"Error registering agent {name}: {e}")
            return {"success": False, "error": str(e)}


class GitTools:
    """Git version control tools."""

    def __init__(self, workspace_root: str = "./workspace"):
        self.workspace_root = Path(workspace_root).resolve()

    def _run(self, args: List[str], cwd: Optional[Path] = None) -> Dict[str, Any]:
        try:
            workdir = cwd or self.workspace_root
            result = subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                cwd=str(workdir),
            )
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def git_init(self, repo_name: str = "") -> Dict[str, Any]:
        """Initialize a git repository."""
        repo_path = self.workspace_root / repo_name if repo_name else self.workspace_root
        repo_path.mkdir(parents=True, exist_ok=True)
        return self._run(["init"], cwd=repo_path)

    def git_status(self, repo_name: str = "") -> Dict[str, Any]:
        """Get git status."""
        repo_path = self.workspace_root / repo_name if repo_name else self.workspace_root
        return self._run(["status", "-s"], cwd=repo_path)

    def git_add(self, path: str = ".", repo_name: str = "") -> Dict[str, Any]:
        """Stage files for commit."""
        repo_path = self.workspace_root / repo_name if repo_name else self.workspace_root
        return self._run(["add", path], cwd=repo_path)

    def git_commit(self, message: str, repo_name: str = "") -> Dict[str, Any]:
        """Commit staged changes."""
        repo_path = self.workspace_root / repo_name if repo_name else self.workspace_root
        return self._run(["commit", "-m", message], cwd=repo_path)

    def git_log(self, repo_name: str = "", limit: int = 10) -> Dict[str, Any]:
        """View recent commit history."""
        repo_path = self.workspace_root / repo_name if repo_name else self.workspace_root
        return self._run(["log", f"-{limit}", "--oneline"], cwd=repo_path)


def register_builtin_tools(registry: Optional[ToolRegistry] = None, workspace_root: str = "./workspace") -> ToolRegistry:
    """Register all built-in tools with the ToolRegistry."""
    registry = registry or get_tool_registry()

    ws = WorkspaceTools(workspace_root)
    sh = ShellTools(workspace_root)
    proj = ProjectTools(workspace_root)
    at = AgentTools()
    git = GitTools(workspace_root)
    ...
    registry.register_function(
        name="register_dynamic_agent",
        description="Register a new specialized agent type dynamically with its own system prompt and capabilities.",
        handler=at.register_dynamic_agent,
        category=ToolCategory.AGENT,
        parameters=[
            ToolParameter("name", "string", "Unique name for the agent type", required=True),
            ToolParameter("description", "string", "Description of what this agent does", required=True),
            ToolParameter("system_prompt", "string", "The full system prompt for the new agent", required=True),
            ToolParameter("capabilities", "array", "List of capabilities (search, fetch, code, analyze, discovery, summarize, report)", required=True),
        ],
        source="builtin",
    )

    # ── Git Tools ──

    registry.register_function(
        name="get_temp_dir",
        description="Get the system temporary directory path.",
        handler=ws.get_temp_dir,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[],
        source="builtin",
    )

    registry.register_function(
        name="get_os_info",
        description="Get detailed information about the operating system and environment.",
        handler=ws.get_os_info,
        category=ToolCategory.SHELL,
        parameters=[],
        source="builtin",
    )

    registry.register_function(
        name="get_current_time",
        description="Get the current system time in various formats.",
        handler=ws.get_current_time,
        category=ToolCategory.SHELL,
        parameters=[],
        source="builtin",
    )

    registry.register_function(
        name="read_file",
        description="Read the contents of a file from the workspace.",
        handler=ws.read_file,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[
            ToolParameter("file_path", "string", "Relative path to the file within the workspace", required=True),
        ],
        source="builtin",
    )

    registry.register_function(
        name="write_file",
        description="Write or overwrite a file in the workspace. Creates parent directories automatically.",
        handler=ws.write_file,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[
            ToolParameter("file_path", "string", "Relative path to the file", required=True),
            ToolParameter("content", "string", "Full content to write to the file", required=True),
        ],
        source="builtin",
    )

    registry.register_function(
        name="delete_file",
        description="Delete a file or directory from the workspace.",
        handler=ws.delete_file,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[
            ToolParameter("file_path", "string", "Relative path to delete", required=True),
        ],
        source="builtin",
    )

    registry.register_function(
        name="list_files",
        description="List files and directories in a workspace directory. Defaults to workspace root.",
        handler=ws.list_files,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[
            ToolParameter("directory", "string", "Directory to list (relative to workspace)", required=False, default=""),
        ],
        source="builtin",
    )

    registry.register_function(
        name="create_directory",
        description="Create a new directory (and parents) in the workspace.",
        handler=ws.create_directory,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[
            ToolParameter("directory", "string", "Relative directory path to create", required=True),
        ],
        source="builtin",
    )

    registry.register_function(
        name="move_file",
        description="Move or rename a file or directory within the workspace.",
        handler=ws.move_file,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[
            ToolParameter("source", "string", "Source path (relative to workspace)", required=True),
            ToolParameter("destination", "string", "Destination path (relative to workspace)", required=True),
        ],
        source="builtin",
    )

    registry.register_function(
        name="search_text",
        description="Search for a text string inside files in the workspace.",
        handler=ws.search_text,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[
            ToolParameter("query", "string", "Text to search for", required=True),
            ToolParameter("directory", "string", "Directory to search in", required=False, default=""),
            ToolParameter("file_pattern", "string", "Glob pattern for files (e.g. '*.py')", required=False, default="*"),
        ],
        source="builtin",
    )

    # ── Shell / Execution Tools ──
    registry.register_function(
        name="execute_shell",
        description="Execute a shell command within the workspace. Use 'bash -c' for complex commands.",
        handler=sh.execute_shell,
        category=ToolCategory.SHELL,
        parameters=[
            ToolParameter("command", "string", "Shell command to execute", required=True),
            ToolParameter("cwd", "string", "Working directory relative to workspace", required=False, default=""),
            ToolParameter("timeout", "integer", "Timeout in seconds", required=False, default=30),
        ],
        source="builtin",
    )

    registry.register_function(
        name="run_python",
        description="Run inline Python code and return stdout/stderr.",
        handler=sh.run_python,
        category=ToolCategory.CODE_EXECUTION,
        parameters=[
            ToolParameter("code", "string", "Python code to execute", required=True),
            ToolParameter("args", "array", "Optional command-line arguments", required=False, default=None),
        ],
        source="builtin",
    )

    # ── Project Tools ──
    registry.register_function(
        name="create_project",
        description="Create a new project with standard scaffolding for a language (python, javascript, typescript, go, rust, html).",
        handler=proj.create_project,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[
            ToolParameter("name", "string", "Project name / directory", required=True),
            ToolParameter("language", "string", "Language/framework", required=False, default="python"),
            ToolParameter("template", "string", "Template variant", required=False, default="default"),
        ],
        source="builtin",
    )

    # ── Git Tools ──
    registry.register_function(
        name="git_init",
        description="Initialize a git repository in the workspace (optionally inside a subdirectory).",
        handler=git.git_init,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[
            ToolParameter("repo_name", "string", "Subdirectory name (empty for workspace root)", required=False, default=""),
        ],
        source="builtin",
    )

    registry.register_function(
        name="git_status",
        description="Show git working tree status.",
        handler=git.git_status,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[
            ToolParameter("repo_name", "string", "Subdirectory name (empty for workspace root)", required=False, default=""),
        ],
        source="builtin",
    )

    registry.register_function(
        name="git_add",
        description="Stage files for commit.",
        handler=git.git_add,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[
            ToolParameter("path", "string", "Path to stage (default '.')", required=False, default="."),
            ToolParameter("repo_name", "string", "Subdirectory name (empty for workspace root)", required=False, default=""),
        ],
        source="builtin",
    )

    registry.register_function(
        name="git_commit",
        description="Commit staged changes with a message.",
        handler=git.git_commit,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[
            ToolParameter("message", "string", "Commit message", required=True),
            ToolParameter("repo_name", "string", "Subdirectory name (empty for workspace root)", required=False, default=""),
        ],
        source="builtin",
    )

    registry.register_function(
        name="git_log",
        description="View recent commit history.",
        handler=git.git_log,
        category=ToolCategory.FILE_SYSTEM,
        parameters=[
            ToolParameter("repo_name", "string", "Subdirectory name (empty for workspace root)", required=False, default=""),
            ToolParameter("limit", "integer", "Number of commits to show", required=False, default=10),
        ],
        source="builtin",
    )

    # ── Web Tools ──
    try:
        from src.core.web_browser import get_browser
        browser = get_browser()
        
        registry.register_function(
            name="web_search",
            description="Search the web for information using DuckDuckGo.",
            handler=browser.search,
            category=ToolCategory.WEB,
            parameters=[
                ToolParameter("query", "string", "Search query", required=True),
                ToolParameter("num_results", "integer", "Number of results to return", required=False, default=10),
            ],
            source="builtin",
        )

        registry.register_function(
            name="web_fetch",
            description="Fetch a web page and extract its content.",
            handler=browser.fetch,
            category=ToolCategory.WEB,
            parameters=[
                ToolParameter("url", "string", "URL to fetch", required=True),
                ToolParameter("parse_html", "boolean", "Whether to parse links and images", required=False, default=True),
            ],
            source="builtin",
        )

        registry.register_function(
            name="web_summarize",
            description="Fetch and summarize a web page.",
            handler=browser.summarize,
            category=ToolCategory.WEB,
            parameters=[
                ToolParameter("url", "string", "URL to summarize", required=True),
                ToolParameter("max_length", "integer", "Maximum summary length", required=False, default=500),
            ],
            source="builtin",
        )
    except Exception as e:
        logger.warning(f"Could not register web tools: {e}")

    logger.info("Registered %d built-in tools", len(registry.list_tools()))
    return registry
