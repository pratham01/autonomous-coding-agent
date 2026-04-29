"""
Workspace - Project directory and file management
Safe file operations for the autonomous agent
"""

import os
import shutil
import subprocess
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from pathlib import Path
import logging
import hashlib
import json

logger = logging.getLogger(__name__)


@dataclass
class FileInfo:
    """File information"""
    name: str
    path: str
    size: int
    modified: float
    is_directory: bool
    extension: str = ""


@dataclass
class WorkspaceProject:
    """Workspace project"""
    name: str
    path: Path
    files: List[FileInfo] = field(default_factory=list)
    language: str = ""
    created_at: float = 0


class Workspace:
    """
    Workspace manager for safe file operations.
    Manages project directories and execution environments.
    """

    def __init__(self, root: str = "./workspace"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.current_project: Optional[WorkspaceProject] = None

    def create_project(self, name: str, language: str = "python") -> WorkspaceProject:
        """
        Create a new project in the workspace.
        """
        project_path = self.root / name
        project_path.mkdir(parents=True, exist_ok=True)

        # Create initial structure
        if language == "python":
            (project_path / "src").mkdir(exist_ok=True)
            (project_path / "tests").mkdir(exist_ok=True)
            self._write_file(project_path / "main.py", "# Main entry point\n")
            self._write_file(project_path / "README.md", f"# {name}\n")
        elif language == "javascript":
            (project_path / "src").mkdir(exist_ok=True)
            self._write_file(project_path / "index.js", "// Entry point\n")
            self._write_file(project_path / "package.json", json.dumps({"name": name, "version": "1.0.0"}, indent=2))
        elif language == "html":
            self._write_file(project_path / "index.html", "<!DOCTYPE html>\n<html>\n<head><title></title></head>\n<body></body>\n</html>")

        project = WorkspaceProject(
            name=name,
            path=project_path,
            language=language,
            created_at=Path(project_path).stat().st_ctime
        )

        self.current_project = project
        self._refresh_files(project)

        logger.info(f"Created project: {name} at {project_path}")
        return project

    def open_project(self, name: str) -> Optional[WorkspaceProject]:
        """
        Open an existing project.
        """
        project_path = self.root / name
        if not project_path.exists():
            return None

        # Detect language
        language = self._detect_language(project_path)

        project = WorkspaceProject(
            name=name,
            path=project_path,
            language=language,
            created_at=project_path.stat().st_ctime
        )

        self.current_project = project
        self._refresh_files(project)

        return project

    def list_projects(self) -> List[str]:
        """
        List all projects in the workspace.
        """
        if not self.root.exists():
            return []

        return [p.name for p in self.root.iterdir() if p.is_dir()]

    def read_file(self, file_path: str) -> Optional[str]:
        """
        Read a file's content.
        """
        if self.current_project:
            full_path = self.current_project.path / file_path
        else:
            full_path = self.root / file_path

        try:
            return full_path.read_text(encoding='utf-8')
        except Exception as e:
            logger.error(f"Error reading {file_path}: {e}")
            return None

    def write_file(self, file_path: str, content: str) -> bool:
        """
        Write content to a file.
        """
        if self.current_project:
            full_path = self.current_project.path / file_path
        else:
            full_path = self.root / file_path

        return self._write_file(full_path, content)

    def delete_file(self, file_path: str) -> bool:
        """
        Delete a file.
        """
        if self.current_project:
            full_path = self.current_project.path / file_path
        else:
            full_path = self.root / file_path

        try:
            if full_path.is_file():
                full_path.unlink()
                return True
            elif full_path.is_dir():
                shutil.rmtree(full_path)
                return True
        except Exception as e:
            logger.error(f"Error deleting {file_path}: {e}")

        return False

    def list_files(self, directory: str = "") -> List[FileInfo]:
        """
        List files in a directory.
        """
        if self.current_project:
            base_path = self.current_project.path / directory
        else:
            base_path = self.root / directory

        if not base_path.exists():
            return []

        files = []
        for item in base_path.rglob("*"):
            if item.is_file():
                files.append(FileInfo(
                    name=item.name,
                    path=str(item.relative_to(base_path)),
                    size=item.stat().st_size,
                    modified=item.stat().st_mtime,
                    is_directory=False,
                    extension=item.suffix
                ))

        return files

    def execute(self, command: List[str], timeout: int = 30) -> Dict[str, Any]:
        """
        Execute a command in the project directory.
        """
        if not self.current_project:
            return {"success": False, "error": "No project open"}

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(self.current_project.path)
            )

            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": f"Timeout after {timeout}s"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_file_hash(self, file_path: str) -> Optional[str]:
        """
        Get SHA256 hash of a file.
        """
        content = self.read_file(file_path)
        if content:
            return hashlib.sha256(content.encode()).hexdigest()
        return None

    def _write_file(self, path: Path, content: str) -> bool:
        """
        Write content to a file, creating directories as needed.
        """
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding='utf-8')
            return True
        except Exception as e:
            logger.error(f"Error writing to {path}: {e}")
            return False

    def _refresh_files(self, project: WorkspaceProject):
        """
        Refresh the file list for a project.
        """
        project.files = self.list_files("")

    def _detect_language(self, project_path: Path) -> str:
        """
        Detect the programming language of a project.
        """
        if (project_path / "main.py").exists() or (project_path / "src").exists():
            return "python"
        if (project_path / "index.js").exists() or (project_path / "package.json").exists():
            return "javascript"
        if (project_path / "Cargo.toml").exists():
            return "rust"
        if (project_path / "go.mod").exists():
            return "go"
        if (project_path / "index.html").exists():
            return "html"
        return "unknown"


# Global instance
_workspace = None


def get_workspace() -> Workspace:
    """Get or create the workspace instance"""
    global _workspace
    if _workspace is None:
        _workspace = Workspace()
    return _workspace