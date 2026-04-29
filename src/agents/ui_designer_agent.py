"""
UI Designer Agent - Professional UI/UX improvements
Analyzes existing UI and suggests professional enhancements
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import logging
import re
import json
from pathlib import Path

from src.agents.p2p_agent import P2PAgent, AgentCapability, ExecutionResult
from src.core.multi_llm_client import MultiLLMClient, ModelRole

logger = logging.getLogger(__name__)


@dataclass
class UIAnalysis:
    """Analysis of UI code"""
    issues: List[Dict[str, Any]] = field(default_factory=list)
    suggestions: List[Dict[str, Any]] = field(default_factory=list)
    accessibility_score: int = 0
    performance_score: int = 0
    design_patterns: List[str] = field(default_factory=list)


@dataclass
class UIImprovement:
    """UI improvement suggestion"""
    type: str  # css, layout, component, animation, accessibility
    description: str
    code: Optional[str] = None
    file: Optional[str] = None
    priority: str = "medium"  # low, medium, high


class UIDesignerAgent(P2PAgent):
    """
    Agent specialized in UI/UX design and improvements.
    Analyzes existing UI code and suggests professional enhancements.
    """

    # Professional design systems
    DESIGN_SYSTEMS = {
        "modern_dark": {
            "background": "#0d1117",
            "surface": "#161b22",
            "border": "#30363d",
            "text_primary": "#c9d1d9",
            "text_secondary": "#8b949e",
            "accent": "#58a6ff",
            "success": "#238636",
            "error": "#f85149",
            "warning": "#d29922"
        },
        "modern_light": {
            "background": "#ffffff",
            "surface": "#f6f8fa",
            "border": "#d0d7de",
            "text_primary": "#1f2328",
            "text_secondary": "#656d76",
            "accent": "#0969da",
            "success": "#1a7f37",
            "error": "#cf222e",
            "warning": "#9a6700"
        },
        "glassmorphism": {
            "background": "rgba(255, 255, 255, 0.1)",
            "surface": "rgba(255, 255, 255, 0.05)",
            "border": "rgba(255, 255, 255, 0.2)",
            "blur": "blur(10px)"
        }
    }

    def __init__(
        self,
        name: str = "ui_designer",
        description: str = "Professional UI/UX designer agent for analyzing and improving interfaces",
        llm_client: Optional[MultiLLMClient] = None
    ):
        system_prompt = """You are UIDesignerAgent, a professional UI/UX designer.

## Expertise
1. **Modern UI Patterns**: Glassmorphism, neumorphism, flat design, material design
2. **CSS Enhancements**: Animations, transitions, responsive layouts
3. **Accessibility**: WCAG compliance, keyboard navigation, screen readers
4. **Performance**: Lazy loading, code splitting, optimized rendering
5. **Design Systems**: Consistent color schemes, typography, spacing

## Capabilities
- Analyze existing HTML/CSS/JS
- Suggest professional improvements
- Generate enhanced CSS
- Implement modern design patterns
- Improve accessibility

When asked to improve UI, analyze the code and provide specific, actionable improvements."""

        super().__init__(
            name=name,
            description=description,
            system_prompt=system_prompt,
            capabilities=[
                AgentCapability.CODE,
                AgentCapability.ANALYZE,
                AgentCapability.SUMMARIZE
            ],
            llm_client=llm_client
        )
        self.model_role = ModelRole.CREATIVE

    def analyze_ui(self, html: str = None, css: str = None, js: str = None) -> UIAnalysis:
        """
        Analyze UI code for issues and improvements.
        """
        analysis = UIAnalysis()

        # Analyze HTML structure
        if html:
            html_issues = self._analyze_html(html)
            analysis.issues.extend(html_issues["issues"])
            analysis.suggestions.extend(html_issues["suggestions"])
            analysis.accessibility_score = self._calculate_accessibility_score(html)
            analysis.design_patterns = self._detect_design_patterns(html, css)

        # Analyze CSS
        if css:
            css_issues = self._analyze_css(css)
            analysis.issues.extend(css_issues["issues"])
            analysis.suggestions.extend(css_issues["suggestions"])
            analysis.performance_score = self._calculate_performance_score(css)

        return analysis

    def _analyze_html(self, html: str) -> Dict[str, Any]:
        """Analyze HTML for issues"""
        issues = []
        suggestions = []

        # Check for accessibility
        if not re.search(r'aria-\w+', html):
            issues.append({"type": "accessibility", "severity": "high", "message": "No ARIA attributes found"})
            suggestions.append({"type": "accessibility", "description": "Add ARIA attributes for accessibility"})

        if not re.search(r'<html[^>]*lang=', html):
            issues.append({"type": "accessibility", "severity": "high", "message": "Missing lang attribute"})

        if not re.search(r'<meta[^>]*viewport', html):
            issues.append({"type": "responsive", "severity": "high", "message": "Missing viewport meta tag"})

        # Check for semantic HTML
        if not re.search(r'<header|<footer|<main|<nav|<article', html):
            suggestions.append({"type": "semantic", "description": "Use semantic HTML5 elements"})

        # Check for missing alt on images
        missing_alt = len(re.findall(r'<img(?![^>]*alt)', html))
        if missing_alt > 0:
            issues.append({"type": "accessibility", "severity": "medium", "message": f"{missing_alt} images missing alt text"})

        # Check form labels
        if '<input' in html and not re.search(r'<label[^>]*for=', html):
            suggestions.append({"type": "accessibility", "description": "Add labels for form inputs"})

        return {"issues": issues, "suggestions": suggestions}

    def _analyze_css(self, css: str) -> Dict[str, Any]:
        """Analyze CSS for issues"""
        issues = []
        suggestions = []

        # Check for !important (bad practice)
        if '!important' in css:
            count = len(re.findall(r'!important', css))
            issues.append({"type": "maintainability", "severity": "medium", "message": f"{count} !important declarations"})

        # Check for inline styles (should be in external sheet)
        suggestions.append({"type": "organization", "description": "Consider moving inline styles to external CSS"})

        # Check for vendor prefixes
        if not re.search(r'-webkit-|-moz-|-ms-', css):
            suggestions.append({"type": "compatibility", "description": "Add vendor prefixes for better browser support"})

        # Check for hardcoded colors
        hardcoded_colors = len(re.findall(r'#[0-9a-fA-F]{6}', css))
        if hardcoded_colors > 10:
            suggestions.append({"type": "maintainability", "description": "Use CSS variables for colors"})

        return {"issues": issues, "suggestions": suggestions}

    def _calculate_accessibility_score(self, html: str) -> int:
        """Calculate accessibility score (0-100)"""
        score = 100

        if not re.search(r'aria-\w+', html):
            score -= 20
        if not re.search(r'<html[^>]*lang=', html):
            score -= 15
        if not re.search(r'<meta[^>]*viewport', html):
            score -= 15
        if not re.search(r'<nav', html):
            score -= 10
        if not re.search(r'<label', html):
            score -= 10

        return max(0, score)

    def _calculate_performance_score(self, css: str) -> int:
        """Calculate CSS performance score"""
        score = 100

        if len(css) > 50000:  # CSS too large
            score -= 20
        if '!important' in css:
            score -= 10

        return max(0, score)

    def _detect_design_patterns(self, html: str, css: str = None) -> List[str]:
        """Detect design patterns used"""
        patterns = []

        combined = (html or "") + (css or "")

        if 'backdrop-filter' in combined or 'blur(' in combined:
            patterns.append("glassmorphism")
        if 'box-shadow' in combined and 'inset' in combined:
            patterns.append("neumorphism")
        if 'grid' in combined:
            patterns.append("css_grid")
        if 'flex' in combined:
            patterns.append("flexbox")
        if 'animation' in combined or '@keyframes' in combined:
            patterns.append("animations")
        if 'gradient' in combined:
            patterns.append("gradients")

        return patterns

    def generate_css_enhancements(
        self,
        theme: str = "modern_dark",
        include_animations: bool = True,
        include_responsive: bool = True
    ) -> str:
        """
        Generate professional CSS enhancements.
        """
        colors = self.DESIGN_SYSTEMS.get(theme, self.DESIGN_SYSTEMS["modern_dark"])

        css = f"""/* Professional UI Enhancements - {theme} */

:root {{
  /* Color Palette */
  --bg-primary: {colors['background']};
  --bg-surface: {colors['surface']};
  --border-color: {colors['border']};
  --text-primary: {colors['text_primary']};
  --text-secondary: {colors['text_secondary']};
  --accent: {colors['accent']};
  --success: {colors['success']};
  --error: {colors['error']};
  --warning: {colors['warning']};

  /* Spacing */
  --space-xs: 4px;
  --space-sm: 8px;
  --space-md: 16px;
  --space-lg: 24px;
  --space-xl: 32px;

  /* Typography */
  --font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  --font-mono: 'SF Mono', Monaco, 'Consolas', monospace;

  /* Transitions */
  --transition-fast: 150ms ease;
  --transition-normal: 250ms ease;
  --transition-slow: 400ms ease;

  /* Shadows */
  --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.1);
  --shadow-md: 0 4px 12px rgba(0, 0, 0, 0.15);
  --shadow-lg: 0 8px 30px rgba(0, 0, 0, 0.2);

  /* Border Radius */
  --radius-sm: 4px;
  --radius-md: 8px;
  --radius-lg: 12px;
  --radius-full: 9999px;
}}

/* Base Styles */
* {{
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}}

body {{
  font-family: var(--font-family);
  background: var(--bg-primary);
  color: var(--text-primary);
  line-height: 1.6;
}}

/* Card Component */
.card {{
  background: var(--bg-surface);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-md);
  padding: var(--space-lg);
  transition: transform var(--transition-normal), box-shadow var(--transition-normal);
}}

.card:hover {{
  transform: translateY(-2px);
  box-shadow: var(--shadow-lg);
}}

/* Button Styles */
.btn {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: var(--space-sm) var(--space-md);
  border-radius: var(--radius-md);
  font-weight: 500;
  cursor: pointer;
  transition: all var(--transition-fast);
  border: none;
  outline: none;
}}

.btn-primary {{
  background: var(--accent);
  color: white;
}}

.btn-primary:hover {{
  filter: brightness(1.1);
}}

.btn-secondary {{
  background: var(--bg-surface);
  border: 1px solid var(--border-color);
  color: var(--text-primary);
}}

/* Input Styles */
.input {{
  background: var(--bg-primary);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-md);
  padding: var(--space-sm) var(--space-md);
  color: var(--text-primary);
  transition: border-color var(--transition-fast), box-shadow var(--transition-fast);
}}

.input:focus {{
  border-color: var(--accent);
  box-shadow: 0 0 0 3px rgba(88, 166, 255, 0.2);
  outline: none;
}}

/* Badge */
.badge {{
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: var(--radius-full);
  font-size: 12px;
  font-weight: 500;
}}

.badge-success {{
  background: rgba(35, 134, 54, 0.2);
  color: var(--success);
}}

.badge-error {{
  background: rgba(248, 81, 73, 0.2);
  color: var(--error);
}}

"""

        if include_animations:
            css += """
/* Animations */
@keyframes fadeIn {{
  from { opacity: 0; }}
  to { opacity: 1; }}
}}

@keyframes slideUp {{
  from {{ transform: translateY(20px); opacity: 0; }}
  to {{ transform: translateY(0); opacity: 1; }}
}}

@keyframes slideDown {{
  from {{ transform: translateY(-20px); opacity: 0; }}
  to {{ transform: translateY(0); opacity: 1; }}
}}

@keyframes scaleIn {{
  from {{ transform: scale(0.9); opacity: 0; }}
  to {{ transform: scale(1); opacity: 1; }}
}}

@keyframes pulse {{
  0%, 100% {{ opacity: 1; }}
  50% {{ opacity: 0.5; }}
}}

.animate-fade-in {{
  animation: fadeIn 0.3s ease forwards;
}}

.animate-slide-up {{
  animation: slideUp 0.4s ease forwards;
}}

.animate-slide-down {{
  animation: slideDown 0.4s ease forwards;
}}

.animate-scale-in {{
  animation: scaleIn 0.3s ease forwards;
}}

/* Staggered animations */
.stagger-1 {{ animation-delay: 0.1s; }}
.stagger-2 {{ animation-delay: 0.2s; }}
.stagger-3 {{ animation-delay: 0.3s; }}
.stagger-4 {{ animation-delay: 0.4s; }}
.stagger-5 {{ animation-delay: 0.5s; }}
"""

        if include_responsive:
            css += """
/* Responsive Design */
@media (max-width: 768px) {{
  :root {{
    --space-lg: 16px;
    --space-xl: 24px;
  }}

  .card {{
    padding: var(--space-md);
  }}
}}

@media (max-width: 480px) {{
  .btn {{
    width: 100%;
  }}
}}
"""

        return css

    def suggest_improvements(
        self,
        current_html: str = None,
        current_css: str = None
    ) -> List[UIImprovement]:
        """
        Generate specific improvement suggestions.
        """
        improvements = []

        # Analyze current UI
        analysis = self.analyze_ui(current_html, current_css)

        # Generate improvements based on analysis
        for issue in analysis.issues:
            if issue.get("severity") == "high":
                improvements.append(UIImprovement(
                    type="accessibility" if "accessibility" in issue.get("type", "") else "critical",
                    description=issue["message"],
                    priority="high"
                ))

        for suggestion in analysis.suggestions:
            improvements.append(UIImprovement(
                type=suggestion.get("type", "general"),
                description=suggestion.get("description", ""),
                priority="medium"
            ))

        # Add standard improvements
        improvements.extend([
            UIImprovement(
                type="css",
                description="Add CSS variables for consistent theming",
                code=self.generate_css_enhancements("modern_dark", False, True)[:500],
                priority="medium"
            ),
            UIImprovement(
                type="animation",
                description="Add smooth animations for better UX",
                code=self.generate_css_enhancements("modern_dark", True, False)[500:1000],
                priority="low"
            )
        ])

        return improvements

    def execute(self, task: str, context: Optional[Dict[str, Any]] = None) -> ExecutionResult:
        """
        Execute a UI design task.
        """
        import time
        start_time = time.time()

        logger.info(f"UIDesignerAgent executing: {task[:100]}...")

        task_lower = task.lower()
        content = ""

        if "analyze" in task_lower or "improve" in task_lower:
            # Analyze provided UI
            html = context.get("html") if context else None
            css = context.get("css") if context else None

            analysis = self.analyze_ui(html, css)
            content = self._format_analysis(analysis)

            if "suggest" in task_lower or "improve" in task_lower:
                improvements = self.suggest_improvements(html, css)
                content += "\n\n" + self._format_improvements(improvements)

        elif "generate" in task_lower or "create" in task_lower or "add" in task_lower:
            # Generate CSS enhancements
            theme = "modern_dark"
            if "light" in task_lower:
                theme = "modern_light"
            if "glass" in task_lower:
                theme = "glassmorphism"

            css = self.generate_css_enhancements(theme)
            content = f"# CSS Enhancements - {theme}\n\n```{css}\n```"

        else:
            # General UI design advice
            content = self._get_design_advice()

        execution_time = time.time() - start_time

        return ExecutionResult(
            agent_id=self.id,
            success=True,
            content=content,
            metadata={"task_type": "ui_design"},
            execution_time=execution_time
        )

    def _format_analysis(self, analysis: UIAnalysis) -> str:
        """Format analysis results."""
        lines = ["# UI Analysis", ""]

        lines.append(f"## Scores")
        lines.append(f"- Accessibility: {analysis.accessibility_score}/100")
        lines.append(f"- Performance: {analysis.performance_score}/100")
        lines.append("")

        if analysis.issues:
            lines.append("## Issues Found")
            for issue in analysis.issues:
                severity = issue.get("severity", "unknown")
                lines.append(f"- [{severity.upper()}] {issue['message']}")
            lines.append("")

        if analysis.suggestions:
            lines.append("## Suggestions")
            for suggestion in analysis.suggestions:
                lines.append(f"- {suggestion['description']}")
            lines.append("")

        if analysis.design_patterns:
            lines.append(f"## Detected Patterns: {', '.join(analysis.design_patterns)}")

        return "\n".join(lines)

    def _format_improvements(self, improvements: List[UIImprovement]) -> str:
        """Format improvement suggestions."""
        lines = ["# Suggested Improvements", ""]

        for i, imp in enumerate(improvements, 1):
            lines.append(f"## {i}. {imp.type.title()} - {imp.priority.title()}")
            lines.append(imp.description)
            if imp.code:
                lines.append(f"\n```css\n{imp.code[:300]}...\n```")
            lines.append("")

        return "\n".join(lines)

    def _get_design_advice(self) -> str:
        """Get general design advice."""
        return """# UI Design Guidelines

## Best Practices
1. **Consistency**: Use consistent colors, spacing, and typography
2. **Accessibility**: Add ARIA labels, proper contrast, keyboard navigation
3. **Responsive**: Design for mobile, tablet, and desktop
4. **Performance**: Minimize CSS, use lazy loading

## Modern Design Patterns
- **Glassmorphism**: Frosted glass effect with backdrop-filter
- **Neumorphism**: Soft shadows creating depth
- **Minimalism**: Clean, spacious layouts with focus on content

## Color Schemes
- Dark mode: #0d1117 background, #58a6ff accents
- Light mode: #ffffff background, #0969da accents

## Recommended CSS
- Use CSS variables for theming
- Add smooth transitions (150-250ms)
- Implement staggered animations for lists

Use the generate command to create CSS enhancements."""


# Global instance
_ui_designer_agent = None


def get_ui_designer_agent() -> UIDesignerAgent:
    """Get or create the UI designer agent instance"""
    global _ui_designer_agent
    if _ui_designer_agent is None:
        _ui_designer_agent = UIDesignerAgent()
    return _ui_designer_agent