"""
GitHub Search Agent - Search GitHub source code and provide summaries
Uses GitHub API to find repositories, code, and provides brief summaries
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import logging
import requests
import re
import json

from src.agents.p2p_agent import P2PAgent, AgentCapability, ExecutionResult
from src.core.multi_llm_client import MultiLLMClient, ModelRole
from src.core.web_browser import WebBrowser, get_browser

logger = logging.getLogger(__name__)


@dataclass
class GitHubRepo:
    """GitHub repository information"""
    name: str
    full_name: str
    description: str
    url: str
    stars: int
    language: str
    topics: List[str]


@dataclass
class CodeSearchResult:
    """Code search result"""
    repo: str
    file_path: str
    url: str
    code_snippet: str
    language: str


class GitHubAgent(P2PAgent):
    """
    Agent specialized in searching GitHub for source code and providing summaries.
    """

    def __init__(
        self,
        name: str = "github_agent",
        description: str = "GitHub search agent for finding and summarizing source code",
        llm_client: Optional[MultiLLMClient] = None,
        browser: WebBrowser = None
    ):
        system_prompt = """You are GitHubAgent, an expert at searching GitHub for source code.

## Capabilities
1. **Search Repositories**: Find repositories by topic, language, or keyword
2. **Search Code**: Find specific code snippets in repositories
3. **Summarize Code**: Provide brief summaries of code functionality
4. **Find Examples**: Locate usage examples and documentation

## Working Style
- Always verify information from actual source code
- Provide actionable code snippets
- Focus on relevant, well-documented code
- Use GitHub's official API when possible

When asked to find code, search GitHub, or look for examples, use the GitHub search tools."""

        super().__init__(
            name=name,
            description=description,
            system_prompt=system_prompt,
            capabilities=[
                AgentCapability.SEARCH,
                AgentCapability.FETCH,
                AgentCapability.SUMMARIZE
            ],
            llm_client=llm_client
        )
        self.model_role = ModelRole.CODE
        self.browser = browser or get_browser()
        self.search_history: List[Dict[str, Any]] = []

    def search_repositories(
        self,
        query: str,
        language: str = None,
        sort: str = "stars",
        limit: int = 10
    ) -> List[GitHubRepo]:
        """
        Search GitHub repositories.
        """
        try:
            # Build search query
            search_query = query
            if language:
                search_query += f" language:{language}"

            url = "https://api.github.com/search/repositories"
            params = {
                "q": search_query,
                "sort": sort,
                "per_page": limit
            }

            response = requests.get(url, params=params, timeout=30)

            if response.status_code != 200:
                logger.warning(f"GitHub API returned {response.status_code}")
                return []

            data = response.json()
            repos = []

            for item in data.get("items", []):
                repos.append(GitHubRepo(
                    name=item.get("name", ""),
                    full_name=item.get("full_name", ""),
                    description=item.get("description", "") or "",
                    url=item.get("html_url", ""),
                    stars=item.get("stargazers_count", 0),
                    language=item.get("language", "Unknown"),
                    topics=item.get("topics", [])[:5]
                ))

            return repos

        except Exception as e:
            logger.error(f"Error searching repositories: {e}")
            return []

    def search_code(
        self,
        query: str,
        language: str = None,
        limit: int = 10
    ) -> List[CodeSearchResult]:
        """
        Search for code snippets on GitHub.
        """
        try:
            search_query = query
            if language:
                search_query += f" language:{language}"

            url = "https://api.github.com/search/code"
            params = {
                "q": search_query,
                "per_page": limit
            }

            response = requests.get(url, params=params, timeout=30)

            if response.status_code != 200:
                logger.warning(f"GitHub code search returned {response.status_code}")
                return []

            data = response.json()
            results = []

            for item in data.get("items", [])[:limit]:
                # Get file content
                file_url = item.get("url", "")
                snippet = ""

                try:
                    if file_url:
                        file_response = requests.get(file_url, timeout=10)
                        if file_response.status_code == 200:
                            file_data = file_response.json()
                            content = file_data.get("content", "")
                            # Decode base64
                            if content:
                                import base64
                                decoded = base64.b64decode(content).decode('utf-8', errors='ignore')
                                snippet = decoded[:500]
                except:
                    snippet = "Code content available at GitHub"

                results.append(CodeSearchResult(
                    repo=item.get("repository", {}).get("full_name", ""),
                    file_path=item.get("path", ""),
                    url=item.get("html_url", ""),
                    code_snippet=snippet,
                    language=item.get("language", "Unknown")
                ))

            return results

        except Exception as e:
            logger.error(f"Error searching code: {e}")
            return []

    def get_file_content(self, repo: str, file_path: str) -> Optional[str]:
        """
        Get file content from a repository.
        """
        try:
            url = f"https://api.github.com/repos/{repo}/contents/{file_path}"
            response = requests.get(url, timeout=30)

            if response.status_code == 200:
                data = response.json()
                content = data.get("content", "")

                if content:
                    import base64
                    decoded = base64.b64decode(content).decode('utf-8', errors='ignore')
                    return decoded

            return None

        except Exception as e:
            logger.error(f"Error fetching file: {e}")
            return None

    def summarize_code(self, code: str, file_name: str = "") -> str:
        """
        Summarize code using LLM.
        """
        if not code:
            return "No code provided"

        try:
            prompt = f"""Provide a brief summary of this code file ({file_name}).

Code:
{code[:2000]}

Summary (2-3 sentences):"""

            result = self.llm_client.generate_response(
                prompt=prompt,
                system_prompt="Summarize code concisely. Focus on what the code does and its main functionality.",
                model_role=ModelRole.CODE
            )

            if result.get("success"):
                return result.get("content", "").strip()

        except Exception as e:
            logger.error(f"Error summarizing code: {e}")

        return "Summary unavailable"

    def search_and_summarize(
        self,
        query: str,
        language: str = None,
        max_results: int = 5
    ) -> Dict[str, Any]:
        """
        Search GitHub and provide summaries of found code.
        """
        # Search for code
        code_results = self.search_code(query, language, max_results)

        if not code_results:
            # Fall back to repository search
            repos = self.search_repositories(query, language, limit=max_results)

            if not repos:
                return {
                    "success": False,
                    "message": f"No results found for: {query}",
                    "repos": [],
                    "code_results": []
                }

            # Format repository results
            results_text = f"# GitHub Search Results for: {query}\n\n"

            for i, repo in enumerate(repos, 1):
                results_text += f"## {i}. {repo.full_name}\n"
                results_text += f"**Stars:** {repo.stars:,} | **Language:** {repo.language}\n\n"
                results_text += f"{repo.description or 'No description'}\n\n"
                results_text += f"[View on GitHub]({repo.url})\n\n---\n\n"

            return {
                "success": True,
                "message": f"Found {len(repos)} repositories",
                "repos": [
                    {
                        "name": r.full_name,
                        "description": r.description,
                        "stars": r.stars,
                        "language": r.language,
                        "url": r.url,
                        "topics": r.topics
                    }
                    for r in repos
                ],
                "formatted": results_text
            }

        # Format code results
        results_text = f"# Code Search Results for: {query}\n\n"

        for i, result in enumerate(code_results, 1):
            results_text += f"## {i}. {result.repo} / {result.file_path}\n"
            results_text += f"**Language:** {result.language}\n\n"
            results_text += f"```{result.language.lower()}\n{result.code_snippet[:300]}...\n```\n\n"
            results_text += f"[View on GitHub]({result.url})\n\n---\n\n"

            # Add summary
            if result.code_snippet:
                summary = self.summarize_code(result.code_snippet, result.file_path)
                results_text += f"**Summary:** {summary}\n\n"

            results_text += "---\n\n"

        return {
            "success": True,
            "message": f"Found {len(code_results)} code results",
            "code_results": [
                {
                    "repo": r.repo,
                    "file": r.file_path,
                    "language": r.language,
                    "url": r.url,
                    "snippet": r.code_snippet[:200]
                }
                for r in code_results
            ],
            "formatted": results_text
        }

    def execute(self, task: str, context: Optional[Dict[str, Any]] = None) -> ExecutionResult:
        """
        Execute a GitHub search task.
        """
        import time
        start_time = time.time()

        logger.info(f"GitHubAgent executing: {task[:100]}...")

        task_lower = task.lower()

        # Extract search query
        query = task
        for prefix in ["search github for ", "search for ", "find ", "look for ", "github "]:
            if task_lower.startswith(prefix):
                query = task[len(prefix):].strip()
                break

        # Remove "code" or "repository" keywords
        query = re.sub(r'\bcode\b|\brepository\b|\brepositories\b|\brepo\b', '', query, flags=re.IGNORECASE).strip()

        # Detect language
        languages = ["python", "javascript", "typescript", "java", "go", "rust", "c++", "c#"]
        language = None
        for lang in languages:
            if lang in task_lower:
                language = lang
                break

        # Perform search
        result = self.search_and_summarize(query, language)

        execution_time = time.time() - start_time

        # Store in history
        self.search_history.append({
            "query": query,
            "result": result,
            "timestamp": datetime.now().isoformat()
        })

        return ExecutionResult(
            agent_id=self.id,
            success=result.get("success", False),
            content=result.get("formatted", result.get("message", "No results")),
            metadata={
                "query": query,
                "language": language,
                "repos_found": len(result.get("repos", [])),
                "code_results_found": len(result.get("code_results", []))
            },
            execution_time=execution_time
        )


# Global instance
_github_agent = None


def get_github_agent() -> GitHubAgent:
    """Get or create the GitHub agent instance"""
    global _github_agent
    if _github_agent is None:
        _github_agent = GitHubAgent()
    return _github_agent


# For backward compatibility
from datetime import datetime
GitHubSearchAgent = GitHubAgent