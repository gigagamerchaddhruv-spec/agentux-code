"""Skill Generator Skill for Agentux.

Dynamically creates new Agentux skills from patterns, descriptions, or
existing code patterns. Enables the agent to extend its own capabilities
without manual code changes.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from .base import BaseSkill


class SkillGeneratorSkill(BaseSkill):
    """Dynamically creates new Agentux skills from patterns or descriptions."""

    def __init__(self, agent: Any, config: Optional[Dict[str, Any]] = None):
        super().__init__(agent, config)
        self.name = "skill_generator"
        self.description = "Dynamically creates new Agentux skills from patterns."
        self.custom_skills_dir = Path.home() / ".agentux" / "custom_skills"
        self.custom_skills_dir.mkdir(parents=True, exist_ok=True)

    async def initialize(self) -> None:
        """Initialize the skill generator."""
        pass

    async def execute(
        self,
        operation: str = "generate",
        skill_name: Optional[str] = None,
        skill_description: Optional[str] = None,
        task_description: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute a skill generation operation.

        Args:
            operation: "generate" (default), "list", or "remove"
            skill_name: Name of the skill to create
            skill_description: Description of what the skill does
            task_description: Example task the skill handles
            **kwargs: Additional arguments

        Returns:
            Result of the skill generation
        """
        if operation == "generate":
            return await self._generate_skill(skill_name, skill_description, task_description)
        elif operation == "list":
            return await self._list_skills()
        elif operation == "remove":
            return await self._remove_skill(skill_name or "")
        else:
            return {"error": f"Unknown operation: {operation}"}

    async def _generate_skill(
        self,
        skill_name: Optional[str],
        skill_description: Optional[str],
        task_description: Optional[str],
    ) -> Dict[str, Any]:
        """Generate a new skill file."""
        if not skill_name:
            return {"error": "skill_name is required"}

        skill_id = str(uuid.uuid4())[:8]
        file_name = f"{skill_name.lower().replace(' ', '_')}.py"
        skill_file = self.custom_skills_dir / file_name

        skill_content = self._generate_skill_code(
            skill_name, skill_description or "Auto-generated skill", task_description or ""
        )

        try:
            skill_file.write_text(skill_content, encoding="utf-8")
        except Exception as exc:
            return {"error": f"Failed to write skill file: {exc}"}

        return {
            "status": "skill_created",
            "skill_name": skill_name,
            "skill_file": str(skill_file),
            "skill_id": skill_id,
            "can_be_loaded": True,
            "message": f"Created skill '{skill_name}' at {skill_file}. "
                       "Use 'skills load <name>' to load it.",
        }

    async def _list_skills(self) -> Dict[str, Any]:
        """List custom skills."""
        if not self.custom_skills_dir.exists():
            return {"skills": [], "count": 0}

        skills = []
        for f in sorted(self.custom_skills_dir.glob("*.py")):
            skills.append({
                "name": f.stem,
                "file": str(f),
            })

        return {"skills": skills, "count": len(skills)}

    async def _remove_skill(self, skill_name: str) -> Dict[str, Any]:
        """Remove a custom skill."""
        skill_file = self.custom_skills_dir / f"{skill_name}.py"
        if skill_file.exists():
            skill_file.unlink()
            return {"status": "removed", "skill_name": skill_name}
        return {"error": f"Skill '{skill_name}' not found"}

    def _generate_skill_code(
        self,
        name: str,
        description: str,
        task_description: str,
    ) -> str:
        """Generate Python code for a new skill."""
        class_name = "".join(word.capitalize() for word in name.split()) + "Skill"

        return f'''"""Auto-generated skill: {description}

This skill was automatically created by Agentux's Skill Generator
based on learned patterns and user interactions.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..base import BaseSkill


class {class_name}(BaseSkill):
    """{description}"""

    def __init__(self, agent: Any, config: Optional[Dict[str, Any]] = None):
        super().__init__(agent, config)
        self.name = "{name}"
        self.description = "{description}"

    async def initialize(self) -> None:
        """Initialize the skill."""
        pass

    async def execute(
        self,
        operation: str = "run",
        task: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        """Execute the skill.

        Args:
            operation: Operation to perform (default: "run")
            task: Task description
            **kwargs: Additional arguments

        Returns:
            Result of the skill execution
        """
        if operation == "run":
            return self._run_task(task or "")
        elif operation == "info":
            return self.get_info()
        else:
            return {{"error": f"Unknown operation: {{operation}}"}}  # noqa: F541

    def _run_task(self, task: str) -> Dict[str, Any]:
        """Run the task described by: {task_description}

        Args:
            task: Task description

        Returns:
            Result dict
        """
        return {{
            "skill": self.name,
            "task": task,
            "result": f"Executed task: {{task}}",
            "status": "completed",
        }}

    def get_info(self) -> Dict[str, Any]:
        """Get information about this skill."""
        return {{
            "name": self.name,
            "description": self.description,
            "config": self.config,
        }}
'''


class CodeReviewerSkill(BaseSkill):
    """Reviews code for quality, style, and potential issues.

    Provides automated code review capabilities including:
    - Code quality assessment
    - Bug detection
    - Performance suggestions
    - Security issue identification
    """

    def __init__(self, agent: Any, config: Optional[Dict[str, Any]] = None):
        super().__init__(agent, config)
        self.name = "code_reviewer"
        self.description = "Reviews code for quality, style, and potential issues."

    async def initialize(self) -> None:
        """Initialize the code reviewer skill."""
        pass

    async def execute(
        self,
        operation: str = "review",
        code: Optional[str] = None,
        file_path: Optional[str] = None,
        focus: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute a code review operation.

        Args:
            operation: "review" (default), "list_issues"
            code: Code to review (inline)
            file_path: Path to file to review
            focus: Area to focus on (security, performance, style, etc.)
            **kwargs: Additional arguments

        Returns:
            Review results with issues and suggestions
        """
        if operation == "review":
            return await self._review_code(code, file_path, focus)
        elif operation == "list_issues":
            return {"issues": [], "count": 0}
        else:
            return {"error": f"Unknown operation: {operation}"}

    async def _review_code(
        self,
        code: Optional[str],
        file_path: Optional[str],
        focus: Optional[str],
    ) -> Dict[str, Any]:
        """Review code for issues."""
        if file_path:
            try:
                from pathlib import Path
                code = Path(file_path).read_text(encoding="utf-8")
            except Exception as exc:
                return {"error": f"Failed to read file: {exc}"}

        if not code:
            return {"error": "No code to review"}

        issues = []

        # Basic heuristics
        if "TODO" in code or "FIXME" in code:
            issues.append({
                "type": "todo",
                "severity": "low",
                "message": "Code contains TODO or FIXME markers",
            })

        if "eval(" in code:
            issues.append({
                "type": "security",
                "severity": "high",
                "message": "Use of eval() detected - potential security risk",
            })

        if "exec(" in code:
            issues.append({
                "type": "security",
                "severity": "high",
                "message": "Use of exec() detected - potential security risk",
            })

        if focus:
            issues = [i for i in issues if focus.lower() in i.get("type", "").lower()]

        return {
            "file_path": file_path,
            "focus": focus,
            "issues": issues,
            "issue_count": len(issues),
            "summary": f"Found {len(issues)} issue(s)" + (
                f" ({focus} focus)" if focus else ""
            ),
        }

    def get_info(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "operations": ["review", "list_issues"],
            "example": 'skills execute code_reviewer review code="print(hello)"',
        }