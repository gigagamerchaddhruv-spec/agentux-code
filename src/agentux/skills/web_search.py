"""Web Search Skill for Agentux.

Provides web search capabilities through Agentux's built-in web search tool.
Can be used standalone or composed with other skills for research workflows.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .base import BaseSkill


class WebSearchSkill(BaseSkill):
    """Search the web and return structured results.

    Wraps Agentux's web_search tool so skills can look up information
    without the agent needing to emit tool calls directly.
    """

    def __init__(self, agent: "Agent", config: Optional[Dict[str, Any]] = None):
        super().__init__(agent, config)
        self.name = "web_search"
        self.description = "Search the web and return structured results."

    async def initialize(self) -> None:
        """Initialize the web search skill."""
        pass

    async def execute(
        self,
        query: str,
        max_results: int = 5,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Search the web for a query.

        Args:
            query: The search query.
            max_results: Maximum number of results to return.
            **kwargs: Additional arguments.

        Returns:
            Search results with titles, URLs, and snippets.
        """
        try:
            tool = self.agent.registry.get("web_search")
        except Exception:
            return {
                "error": "web_search tool not available",
                "query": query,
                "results": [],
            }

        result = await tool.execute(query=query)
        return {
            "query": query,
            "results": result if isinstance(result, list) else [{"raw": result}],
            "count": len(result) if isinstance(result, list) else 1,
        }

    def get_info(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "operations": ["search"],
            "example": 'skills execute web_search search query="Agentux Python agent"',
        }


class FileSummarizerSkill(BaseSkill):
    """Summarize file contents using AI.

    Reads files through Agentux's filesystem tool and produces concise
    summaries with key points extracted.
    """

    def __init__(self, agent: "Agent", config: Optional[Dict[str, Any]] = None):
        super().__init__(agent, config)
        self.name = "file_summarizer"
        self.description = "Summarize file contents using AI."

    async def initialize(self) -> None:
        """Initialize the file summarizer skill."""
        pass

    async def execute(
        self,
        path: str,
        max_length: int = 200,
        focus: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Read and summarize a file.

        Args:
            path: Path to the file to summarize.
            max_length: Maximum length of the summary in characters.
            focus: Optional topic to focus the summary on.
            **kwargs: Additional arguments.

        Returns:
            Summary result with key points.
        """
        try:
            tool = self.agent.registry.get("filesystem")
        except Exception:
            return {
                "error": "filesystem tool not available",
                "path": path,
                "summary": "",
            }

        result = await tool.execute(operation="read", path=path)
        content = result if isinstance(result, str) else str(result)

        # Simple extractive summarization: take first sentences up to max_length
        focus_word = (focus or "").lower()
        sentences = [s.strip() for s in content.replace("\n", " ").split(".") if s.strip()]

        if focus_word:
            sentences = [s for s in sentences if focus_word in s.lower()] or sentences

        summary_parts = []
        total = 0
        for s in sentences:
            if total + len(s) + 2 > max_length:
                break
            summary_parts.append(s)
            total += len(s) + 2

        summary = ". ".join(summary_parts)
        if summary and not summary.endswith("."):
            summary += "."

        return {
            "path": path,
            "summary": summary,
            "focus": focus,
            "original_length": len(content),
            "summary_length": len(summary),
        }

    def get_info(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "operations": ["summarize"],
            "example": 'skills execute file_summarizer summarize path="README.md" focus="installation"',
        }


class TodoSkill(BaseSkill):
    """Interactive task checklist tracker for multi-step engineering jobs.

    Manages a persistent todo list that survives across agent turns.
    """

    def __init__(self, agent: "Agent", config: Optional[Dict[str, Any]] = None):
        super().__init__(agent, config)
        self.name = "todo"
        self.description = "Interactive task checklist tracker for multi-step jobs."
        self._todos: List[Dict[str, Any]] = []

    async def initialize(self) -> None:
        """Initialize the todo skill."""
        pass

    async def execute(
        self,
        operation: str = "list",
        task: Optional[str] = None,
        status: Optional[str] = None,
        index: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Manage the todo list.

        Args:
            operation: One of "add", "list", "done", "remove", "clear".
            task: Task description (for "add").
            status: New status (for "done" - "done"/"pending").
            index: Task index (for "done"/"remove").
            **kwargs: Additional arguments.

        Returns:
            Updated todo list.
        """
        if operation == "add":
            if task:
                self._todos.append(
                    {"task": task, "status": "pending", "index": len(self._todos)}
                )
        elif operation == "done":
            if index is not None and 0 <= index < len(self._todos):
                self._todos[index]["status"] = status or "done"
        elif operation == "remove":
            if index is not None and 0 <= index < len(self._todos):
                self._todos.pop(index)
                for i, t in enumerate(self._todos):
                    t["index"] = i
        elif operation == "clear":
            self._todos = []
        elif operation == "list":
            pass

        return {
            "operation": operation,
            "todos": self._todos,
            "count": len(self._todos),
            "pending": sum(1 for t in self._todos if t["status"] == "pending"),
            "done": sum(1 for t in self._todos if t["status"] == "done"),
        }

    def get_info(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "operations": ["add", "list", "done", "remove", "clear"],
            "example": 'skills execute todo add task="Write the README"',
        }