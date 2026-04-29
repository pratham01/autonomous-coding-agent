"""
Dynamic Flow Diagram Generator Agent
Generates flow diagrams based on actual execution at runtime
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import uuid

from src.core.multi_llm_client import MultiLLMClient, ModelRole


@dataclass
class FlowNode:
    """A node in the flow diagram"""
    id: str
    label: str
    icon: str
    type: str  # input, analyze, plan, agent, tool, execute, output, reflect
    status: str = "pending"  # pending, active, done, error
    description: str = ""


@dataclass
class FlowConnection:
    """Connection between nodes"""
    from_node: str
    to_node: str
    label: str = ""


@dataclass
class FlowDiagram:
    """Complete flow diagram"""
    nodes: List[FlowNode]
    connections: List[FlowConnection]
    svg_code: str = ""


class FlowDiagramAgent:
    """
    Agent that generates dynamic flow diagrams based on execution.
    Analyzes what happened and creates appropriate visual flow.
    """

    def __init__(self, llm_client: Optional[MultiLLMClient] = None):
        self.llm_client = llm_client or MultiLLMClient()

    def generate_diagram(
        self,
        task: str,
        analysis: str,
        plan_steps: List[Dict[str, Any]],
        agents_created: List[Dict[str, Any]],
        execution_results: List[Dict[str, Any]]
    ) -> FlowDiagram:
        """
        Generate a flow diagram based on actual execution.
        """
        nodes = []
        connections = []

        # 1. Input Node (always first)
        input_node = FlowNode(
            id="input",
            label="User Input",
            icon="📥",
            type="input",
            status="done",
            description=task[:50] + "..."
        )
        nodes.append(input_node)

        # 2. Analyze Node
        analyze_node = FlowNode(
            id="analyze",
            label="Analyze",
            icon="🔍",
            type="analyze",
            status="done",
            description="Task understanding"
        )
        nodes.append(analyze_node)
        connections.append(FlowConnection("input", "analyze"))

        # 3. Plan Node
        plan_node = FlowNode(
            id="plan",
            label="Create Plan",
            icon="📋",
            type="plan",
            status="done",
            description=f"{len(plan_steps)} steps created"
        )
        nodes.append(plan_node)
        connections.append(FlowConnection("analyze", "plan"))

        # 4. Dynamic nodes based on agents created
        prev_agent_node = "plan"

        if agents_created:
            for i, agent in enumerate(agents_created):
                agent_node = FlowNode(
                    id=f"agent_{i}",
                    label=self._shorten(agent.get('name', f'Agent {i+1}'), 15),
                    icon="🤖",
                    type="agent",
                    status="done",
                    description=agent.get('purpose', '')[:30]
                )
                nodes.append(agent_node)
                connections.append(FlowConnection(prev_agent_node, f"agent_{i}"))
                prev_agent_node = f"agent_{i}"

        # 5. Execution nodes based on plan steps
        if plan_steps:
            exec_node = FlowNode(
                id="execute",
                label="Execute",
                icon="⚡",
                type="execute",
                status="done",
                description=f"{len(plan_steps)} steps executed"
            )
            nodes.append(exec_node)
            connections.append(FlowConnection(prev_agent_node, "execute"))
            prev_node = "execute"
        else:
            prev_node = prev_agent_node

        # 6. Reflect Node
        reflect_node = FlowNode(
            id="reflect",
            label="Reflect",
            icon="🧠",
            type="reflect",
            status="done",
            description="Self-improvement"
        )
        nodes.append(reflect_node)
        connections.append(FlowConnection(prev_node, "reflect"))

        # 7. Output Node
        output_node = FlowNode(
            id="output",
            label="Output",
            icon="📤",
            type="output",
            status="done",
            description="Final result"
        )
        nodes.append(output_node)
        connections.append(FlowConnection("reflect", "output"))

        # Generate SVG
        svg = self._generate_svg(nodes, connections)

        return FlowDiagram(
            nodes=nodes,
            connections=connections,
            svg_code=svg
        )

    def _shorten(self, text: str, max_len: int) -> str:
        """Shorten text to max length"""
        if len(text) <= max_len:
            return text
        return text[:max_len-3] + "..."

    def _generate_svg(self, nodes: List[FlowNode], connections: List[FlowConnection]) -> str:
        """Generate SVG code for the flow diagram"""
        # Calculate positions
        node_positions = {}
        spacing_x = 120
        spacing_y = 80
        start_x = 60
        start_y = 80

        # Position nodes in a zigzag pattern
        for i, node in enumerate(nodes):
            if i == 0:
                node_positions[node.id] = (start_x, start_y)
            elif i <= 3:
                node_positions[node.id] = (start_x + i * spacing_x, start_y)
            elif i <= 6:
                node_positions[node.id] = (start_x + (i - 3) * spacing_x, start_y + spacing_y)
            else:
                node_positions[node.id] = (start_x + (i - 6) * spacing_x, start_y + spacing_y * 2)

        # Generate SVG
        lines = []
        lines.append('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 250" style="font-family: monospace;">')

        # Draw connections first (behind nodes)
        for conn in connections:
            if conn.from_node in node_positions and conn.to_node in node_positions:
                x1, y1 = node_positions[conn.from_node]
                x2, y2 = node_positions[conn.to_node]
                # Draw line with arrow
                lines.append(f'<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#30363d"/></marker></defs>')
                lines.append(f'<line x1="{x1+50}" y1="{y1}" x2="{x2-10}" y2="{y2}" stroke="#30363d" stroke-width="2" marker-end="url(#arrow)"/>')

        # Draw nodes
        colors = {
            "input": {"bg": "#21262d", "border": "#58a6ff", "text": "#58a6ff"},
            "analyze": {"bg": "#21262d", "border": "#f0883e", "text": "#f0883e"},
            "plan": {"bg": "#21262d", "border": "#a371f7", "text": "#a371f7"},
            "agent": {"bg": "#21262d", "border": "#79c0ff", "text": "#79c0ff"},
            "execute": {"bg": "#21262d", "border": "#7ee787", "text": "#7ee787"},
            "reflect": {"bg": "#21262d", "border": "#d2a8ff", "text": "#d2a8ff"},
            "output": {"bg": "#21262d", "border": "#238636", "text": "#7ee787"},
        }

        for node in nodes:
            x, y = node_positions.get(node.id, (0, 0))
            color = colors.get(node.type, colors["agent"])

            # Node rectangle
            lines.append(f'<rect x="{x}" y="{y-20}" width="100" height="40" rx="5" fill="{color["bg"]}" stroke="{color["border"]}" stroke-width="2"/>')

            # Icon
            lines.append(f'<text x="{x+10}" y="{y-4}" font-size="16">{node.icon}</text>')

            # Label
            lines.append(f'<text x="{x+30}" y="{y+2}" font-size="10" fill="{color["text"]}">{node.label}</text>')

            # Description (smaller)
            if node.description:
                lines.append(f'<text x="{x+30}" y="{y+12}" font-size="8" fill="#8b949e">{node.description[:20]}</text>')

        lines.append('</svg>')
        return '\n'.join(lines)

    def generate_html_diagram(
        self,
        task: str,
        analysis: str,
        plan_steps: List[Dict[str, Any]],
        agents_created: List[Dict[str, Any]],
        execution_results: List[Dict[str, Any]]
    ) -> str:
        """
        Generate HTML/CSS based flow diagram (more flexible than SVG).
        """
        # Build nodes dynamically based on actual execution
        nodes_data = []

        # Always start with input
        nodes_data.append({
            "id": "input",
            "label": "Input",
            "icon": "📥",
            "status": "done",
            "description": task[:40]
        })

        # Analysis
        nodes_data.append({
            "id": "analyze",
            "label": "Analyze",
            "icon": "🔍",
            "status": "done",
            "description": "Task understanding"
        })

        # Planning
        nodes_data.append({
            "id": "plan",
            "label": "Plan",
            "icon": "📋",
            "status": "done",
            "description": f"{len(plan_steps)} steps"
        })

        # Dynamic agent nodes
        for i, agent in enumerate(agents_created):
            nodes_data.append({
                "id": f"agent_{i}",
                "label": agent.get("name", f"Agent")[8:18],  # Remove 'dynamic_' prefix
                "icon": "🤖",
                "status": "done",
                "description": agent.get("purpose", "")[:25]
            })

        # Execution
        if plan_steps:
            nodes_data.append({
                "id": "execute",
                "label": "Execute",
                "icon": "⚡",
                "status": "done",
                "description": f"{len(plan_steps)} steps"
            })

        # Reflection
        nodes_data.append({
            "id": "reflect",
            "label": "Reflect",
            "icon": "🧠",
            "status": "done",
            "description": "Learn"
        })

        # Output
        nodes_data.append({
            "id": "output",
            "label": "Output",
            "icon": "📤",
            "status": "done",
            "description": "Result"
        })

        # Generate HTML
        html = '<div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap; padding: 10px;">'

        for i, node in enumerate(nodes_data):
            # Node box
            colors = {
                "input": "#58a6ff", "analyze": "#f0883e", "plan": "#a371f7",
                "agent": "#79c0ff", "execute": "#7ee787", "reflect": "#d2a8ff", "output": "#238636"
            }
            color = colors.get(node["id"], "#79c0ff")

            html += f'''
            <div style="display: flex; flex-direction: column; align-items: center;">
                <div style="background: #21262d; border: 2px solid {color}; border-radius: 8px; padding: 8px 12px; min-width: 70px; text-align: center;">
                    <div style="font-size: 18px;">{node["icon"]}</div>
                    <div style="color: {color}; font-size: 9px; font-weight: bold; text-transform: uppercase;">{node["label"]}</div>
                    <div style="color: #8b949e; font-size: 8px; max-width: 80px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{node["description"]}</div>
                </div>
            </div>
            '''

            # Arrow (except last)
            if i < len(nodes_data) - 1:
                html += '<div style="color: #30363d; font-size: 20px;">→</div>'

        html += '</div>'
        return html


# Global instance
_flow_diagram_agent = None


def get_flow_agent() -> FlowDiagramAgent:
    """Get or create the flow diagram agent"""
    global _flow_diagram_agent
    if _flow_diagram_agent is None:
        _flow_diagram_agent = FlowDiagramAgent()
    return _flow_diagram_agent


def generate_flow_diagram(
    task: str,
    analysis: str = "",
    plan_steps: List[Dict[str, Any]] = None,
    agents_created: List[Dict[str, Any]] = None,
    execution_results: List[Dict[str, Any]] = None
) -> str:
    """Quick function to generate flow diagram HTML"""
    agent = get_flow_agent()
    return agent.generate_html_diagram(
        task=task,
        analysis=analysis or "",
        plan_steps=plan_steps or [],
        agents_created=agents_created or [],
        execution_results=execution_results or []
    )