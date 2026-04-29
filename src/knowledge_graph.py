"""
Enhanced Dynamic Knowledge Graph Generator
Creates a detailed, interactive knowledge graph with visible connections
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import uuid
import json
import logging

from src.core.multi_llm_client import MultiLLMClient

logger = logging.getLogger(__name__)
from src.core.tool_registry import get_tool_registry
from src.core.plugin_system import get_plugin_system


@dataclass
class GraphNode:
    id: str
    label: str
    node_type: str
    properties: Dict[str, Any] = field(default_factory=dict)
    connections: List[str] = field(default_factory=list)


@dataclass
class KnowledgeGraph:
    nodes: Dict[str, GraphNode] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class KnowledgeGraphAgent:
    """Advanced knowledge graph with detailed visualization"""

    NODE_COLORS = {
        "task": "#58a6ff",
        "agent": "#a371f7",
        "llm": "#f0883e",
        "tool": "#7ee787",
        "knowledge": "#d2a8ff",
        "output": "#238636",
        "step": "#79c0ff",
        "phase": "#ff7b72",
        "plugin": "#d29922",
        "context": "#a5d6ff",
        "event": "#ffa657",
        "component": "#8b949e"
    }

    NODE_ICONS = {
        "task": "📋",
        "agent": "🤖",
        "llm": "🧠",
        "tool": "🔧",
        "knowledge": "💡",
        "output": "📤",
        "step": "⚡",
        "phase": "🔄",
        "plugin": "🔌",
        "context": "📦",
        "event": "📍",
        "component": "🧩"
    }

    def __init__(self, llm_client: Optional[MultiLLMClient] = None):
        self.llm_client = llm_client or MultiLLMClient()
        self.graphs: Dict[str, KnowledgeGraph] = {}
        self.global_graph = KnowledgeGraph()

    def build_graph(
        self,
        task: str,
        analysis: str,
        plan_steps: List[Dict[str, Any]],
        agents_created: List[Dict[str, Any]],
        execution_results: List[Dict[str, Any]],
        llm_usage: Dict[str, str] = None,
        trace_events: List[Dict[str, Any]] = None,
        tool_usages: List[Dict[str, Any]] = None
    ) -> KnowledgeGraph:
        """Build a detailed knowledge graph with full lifecycle"""
        graph = KnowledgeGraph()
        graph_id = str(uuid.uuid4())[:8]
        default_model = "llama3:latest"
        tool_registry = get_tool_registry()
        plugin_system = get_plugin_system()

        # 1. Task Node - Central
        task_node = GraphNode(
            id="task",
            label=self._shorten(task, 25),
            node_type="task",
            properties={
                "full_task": task,
                "timestamp": datetime.now().isoformat(),
                "plan_steps": len(plan_steps),
                "agents_count": len(agents_created),
                "plugins_count": len(plugin_system.list_plugins()),
            }
        )
        graph.nodes[task_node.id] = task_node

        # 2. Lifecycle Phases (OODA Loop)
        phases = [
            ("phase_observe", "Observe", "Analyze task & context"),
            ("phase_orient", "Orient", "Create execution plan"),
            ("phase_decide", "Decide", "Select specialized agents"),
            ("phase_act", "Act", "Execute steps in parallel"),
            ("phase_reflect", "Reflect", "Evaluate & self-improve")
        ]
        
        prev_phase = None
        for p_id, p_label, p_desc in phases:
            phase_node = GraphNode(
                id=p_id,
                label=p_label,
                node_type="phase",
                properties={"description": p_desc}
            )
            graph.nodes[p_id] = phase_node
            task_node.connections.append(p_id)
            if prev_phase:
                graph.nodes[prev_phase].connections.append(p_id)
            prev_phase = p_id

        # 3. Correlation (Shared Context) Node
        context_node = GraphNode(
            id="shared_context",
            label="Shared Context",
            node_type="context",
            properties={"description": "Correlation data shared between all agents"}
        )
        graph.nodes[context_node.id] = context_node
        task_node.connections.append(context_node.id)

        # 3b. Core architecture components
        components = [
            ("component_event_bus", "Event Bus", "Pub/sub lifecycle events"),
            ("component_agent_registry", "Agent Registry", "Built-in and specialized subagent types"),
            ("component_tool_registry", "Tool Registry", "Registered tools and invocation history"),
            ("component_plugin_system", "Plugin System", "Dynamic plugin loading and extension points"),
            ("component_workspace", "Workspace", "Shared project filesystem"),
            ("component_ollama", "Ollama LLM", "Local model execution"),
        ]
        for component_id, label, description in components:
            component_node = GraphNode(
                id=component_id,
                label=label,
                node_type="component",
                properties={"description": description},
            )
            graph.nodes[component_id] = component_node
            context_node.connections.append(component_id)

        # 4. LLM Nodes
        model_names = set()
        if llm_usage:
            for i, (agent_id, model) in enumerate(llm_usage.items()):
                llm_node_id = f"llm_{i}"
                llm_node = GraphNode(
                    id=llm_node_id,
                    label=model.split(":")[0] if ":" in model else model,
                    node_type="llm",
                    properties={
                        "model": model,
                        "used_by": agent_id,
                        "provider": "ollama",
                    }
                )
                graph.nodes[llm_node_id] = llm_node
                model_names.add(model)
                graph.nodes["phase_decide"].connections.append(llm_node_id)
        # 5. Agent Nodes with detailed info
        for i, agent in enumerate(agents_created):
            capabilities = agent.get("capabilities", [])
            cap_names = []
            for c in capabilities[:3]:
                if isinstance(c, dict):
                    cap_names.append(c.get("name", str(c))[:25])
                else:
                    cap_names.append(str(c)[:25])

            agent_node = GraphNode(
                id=f"agent_{i}",
                label=agent.get("name", f"Agent_{i}").replace("dynamic_", "").replace("specialized_", "")[:20],
                node_type="agent",
                properties={
                    "id": agent.get("id", ""),
                    "name": agent.get("name", ""),
                    "purpose": agent.get("purpose", ""),
                    "capabilities": cap_names,
                    "llm_used": llm_usage.get(agent.get("id"), default_model) if llm_usage else default_model,
                }
            )
            graph.nodes[agent_node.id] = agent_node
            graph.nodes["phase_decide"].connections.append(agent_node.id)
            context_node.connections.append(agent_node.id)

            # Connect to LLM
            if llm_usage:
                for idx, (used_agent_id, model) in enumerate(llm_usage.items()):
                    if used_agent_id == agent.get("id"):
                        llm_node_id = f"llm_{idx}"
                        if llm_node_id in graph.nodes:
                            agent_node.connections.append(llm_node_id)
                            break
        # 6. Plan Step Nodes
        for i, step in enumerate(plan_steps):
            step_node = GraphNode(
                id=f"step_{i}",
                label=f"Step {i+1}",
                node_type="step",
                properties={
                    "step_number": i + 1,
                    "description": step.get("description", ""),
                    "status": step.get("status", "pending"),
                }
            )
            graph.nodes[step_node.id] = step_node
            graph.nodes["phase_act"].connections.append(step_node.id)

            for dependency in step.get("depends_on", []) or []:
                dependency_index = next(
                    (idx for idx, plan_step in enumerate(plan_steps) if plan_step.get("id") == dependency),
                    None
                )
                if dependency_index is not None:
                    graph.nodes[f"step_{dependency_index}"].connections.append(step_node.id)

            # Connect step to agent if possible
            for a in agents_created:
                if a.get("id") == step.get("agent_id"):
                    for node in graph.nodes.values():
                        if node.node_type == "agent" and node.properties.get("id") == a.get("id"):
                            node.connections.append(step_node.id)
                            break

        # 7. Plugin nodes
        for i, plugin in enumerate(plugin_system.list_plugins()):
            plugin_node = GraphNode(
                id=f"plugin_{i}",
                label=plugin.get("name", f"Plugin {i+1}"),
                node_type="plugin",
                properties={
                    "version": plugin.get("version", ""),
                    "description": plugin.get("description", ""),
                    "tools": plugin.get("tools", []),
                    "agents": plugin.get("agents", []),
                },
            )
            graph.nodes[plugin_node.id] = plugin_node
            graph.nodes["component_plugin_system"].connections.append(plugin_node.id)
            for tool_name in plugin.get("tools", []):
                tool_key = f"registered_tool_{tool_name}"
                if tool_key in graph.nodes:
                    plugin_node.connections.append(tool_key)
            for agent_name in plugin.get("agents", []):
                for node in graph.nodes.values():
                    if node.node_type == "agent" and agent_name in node.label:
                        plugin_node.connections.append(node.id)

        # 8. Registered tool inventory
        for tool in tool_registry.list_tools():
            tool_key = f"registered_tool_{tool.name}"
            graph.nodes[tool_key] = GraphNode(
                id=tool_key,
                label=tool.name,
                node_type="tool",
                properties={
                    "name": tool.name,
                    "category": tool.category.value,
                    "source": tool.source,
                    "description": tool.description,
                    "registered": True,
                },
            )
            graph.nodes["component_tool_registry"].connections.append(tool_key)

        # 9. Tool usage nodes
        if tool_usages:
            for i, tool in enumerate(tool_usages):
                tool_id = f"tool_{i}"
                tool_node = GraphNode(
                    id=tool_id,
                    label=tool.get("tool_name", "Tool"),
                    node_type="tool",
                    properties={
                        "name": tool.get("tool_name", ""),
                        "arguments": tool.get("arguments", {}),
                        "success": tool.get("success", False),
                        "invoked_by": tool.get("agent_id") or tool.get("invoked_by", ""),
                    }
                )
                graph.nodes[tool_id] = tool_node
                
                # Connect to agent
                agent_id = tool.get("agent_id")
                target_agent_node = None
                for node in graph.nodes.values():
                    if node.node_type == "agent" and node.properties.get("id") == agent_id:
                        target_agent_node = node
                        break
                
                if target_agent_node:
                    target_agent_node.connections.append(tool_id)
                else:
                    context_node.connections.append(tool_id)
                registered_tool_id = f"registered_tool_{tool.get('tool_name', '')}"
                if registered_tool_id in graph.nodes:
                    graph.nodes[registered_tool_id].connections.append(tool_id)

        # 10. Runtime events
        for i, event in enumerate(trace_events or []):
            event_node = GraphNode(
                id=f"event_{i}",
                label=self._shorten(event.get("type", "event"), 20),
                node_type="event",
                properties={
                    "type": event.get("type", "event"),
                    "timestamp": event.get("timestamp", ""),
                    "data": json.dumps(event.get("data", {}))[:200],
                    "source": event.get("source", ""),
                },
            )
            graph.nodes[event_node.id] = event_node
            graph.nodes["component_event_bus"].connections.append(event_node.id)
            event_type = event.get("type", "")
            if "task" in event_type:
                task_node.connections.append(event_node.id)
            elif "agent" in event_type:
                graph.nodes["phase_decide"].connections.append(event_node.id)
            elif "tool" in event_type:
                graph.nodes["phase_act"].connections.append(event_node.id)
            elif "llm" in event_type:
                graph.nodes["component_ollama"].connections.append(event_node.id)

        # 11. Output Node
        output_node = GraphNode(
            id="output",
            label="Output",
            node_type="output",
            properties={
                "success": all(r.get("success") for r in execution_results) if execution_results else False,
                "results_count": len(execution_results) if execution_results else 0,
            }
        )
        graph.nodes[output_node.id] = output_node
        graph.nodes["phase_reflect"].connections.append(output_node.id)

        graph.metadata = {
            "graph_id": graph_id,
            "task": task[:50],
            "created_at": datetime.now().isoformat(),
            "node_count": len(graph.nodes),
            "edge_count": sum(len(n.connections) for n in graph.nodes.values()),
            "model_used": ", ".join(model_names),
            "agents_count": len(agents_created),
            "steps_count": len(plan_steps),
            "plugins_count": len(plugin_system.list_plugins()),
            "tool_count": len(tool_registry.list_tools()),
            "event_count": len(trace_events or []),
        }

        self._add_to_global(graph)
        return graph

    def _extract_key_points(self, text: str) -> List[str]:
        """Extract key points from text"""
        if not text:
            return []
        sentences = text.split('.')
        return [s.strip()[:50] for s in sentences[:5] if s.strip()]

    def _add_to_global(self, graph: KnowledgeGraph):
        for node_id, node in graph.nodes.items():
            if node_id in self.global_graph.nodes:
                existing = self.global_graph.nodes[node_id]
                existing.connections.extend(node.connections)
            else:
                self.global_graph.nodes[node_id] = node

    def generate_html_graph(
        self,
        task: str,
        analysis: str,
        plan_steps: List[Dict[str, Any]],
        agents_created: List[Dict[str, Any]],
        execution_results: List[Dict[str, Any]],
        llm_usage: Dict[str, str] = None,
        trace_events: List[Dict[str, Any]] = None,
        tool_usages: List[Dict[str, Any]] = None
    ) -> str:
        """Generate detailed interactive HTML knowledge graph"""
        graph = self.build_graph(task, analysis, plan_steps, agents_created, execution_results, llm_usage, trace_events, tool_usages)

        # Simplified layers
        layers = {
            "task": [], 
            "phase": [],
            "analysis": [], 
            "context": [],
            "llm": [], 
            "agent": [], 
            "plugin": [],
            "tool": [], 
            "step": [], 
            "output": [], 
            "event": [],
            "component": [],
        }

        for node in graph.nodes.values():
            if node.node_type in layers:
                layers[node.node_type].append(node)

        # Node positions with better spacing
        nodes_html = []
        connections = []
        node_positions = {}

        layer_y = {
            "task": 60,
            "phase": 140,
            "analysis": 220,
            "context": 220,
            "llm": 300,
            "agent": 400,
            "plugin": 480,
            "tool": 560,
            "step": 640,
            "output": 720,
            "event": 800,
            "component": 880,
        }

        total_nodes = sum(len(nodes) for nodes in layers.values())
        available_width = max(total_nodes * 100 + 100, 800)

        # Position nodes
        layer_counts = {}
        for layer_name, nodes in layers.items():
            if not nodes:
                continue
            y = layer_y.get(layer_name, 50)

            for i, node in enumerate(nodes):
                layer_key = f"{layer_name}_{i}"
                if layer_name in layer_counts:
                    layer_counts[layer_name] += 1
                else:
                    layer_counts[layer_name] = 0
                x = 20 + (i * 100)
                node_positions[node.id] = (x, y)

                color = self.NODE_COLORS.get(node.node_type, "#79c0ff")
                icon = self.NODE_ICONS.get(node.node_type, "●")

                # Build detailed tooltip and escape for HTML attribute
                tooltip = self._build_detailed_tooltip(node)
                # Simple escape for single quotes to prevent breaking data-tooltip
                safe_tooltip = tooltip.replace("'", "&#39;").replace('"', "&quot;")
                
                nodes_html.append(f'''
                <div class="kg-node" style="left: {x}px; top: {y}px; border-color: {color}; cursor: pointer;"
                    data-node-id="{node.id}"
                    data-tooltip="{safe_tooltip}"
                    onclick="highlightNode('{node.id}')">
                    <div class="kg-icon">{icon}</div>
                    <div class="kg-label" style="color: {color};">{node.label}</div>
                    <div class="kg-type" style="color: #8b949e; font-size: 8px;">{node.node_type}</div>
                </div>
                ''')

        # Generate VISIBLE connections with arrows
        container_width = available_width
        container_height = 800

        for node in graph.nodes.values():
            if node.id in node_positions:
                x1, y1 = node_positions[node.id]
                for conn_id in node.connections:
                    if conn_id in node_positions:
                        x2, y2 = node_positions[conn_id]

                        # Calculate control points for curved line
                        mid_y = (y1 + y2) // 2

                        # Draw visible connection line
                        connections.append(f'''
                        <svg class="kg-connection" style="position: absolute; left: 0; top: 0; width: {container_width}px; height: {container_height}px; pointer-events: none; z-index: 0;">
                            <defs>
                                <marker id="arrowhead-{node.id}-{conn_id}" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
                                    <polygon points="0 0, 10 3.5, 0 7" fill="#58a6ff" />
                                </marker>
                            </defs>
                            <path d="M{x1+50},{y1+25} Q{x1+50},{mid_y} {x2+50},{y2+25}"
                                stroke="#58a6ff" stroke-width="2" fill="none"
                                marker-end="url(#arrowhead-{node.id}-{conn_id})" opacity="0.7"/>
                        </svg>
                        ''')

        # Summary with more details
        meta = graph.metadata
        summary = f'''
        <div class="kg-summary">
            <div class="kg-stat"><span class="stat-num">{meta.get('node_count', 0)}</span><span class="stat-label">Nodes</span></div>
            <div class="kg-stat"><span class="stat-num">{meta.get('edge_count', 0)}</span><span class="stat-label">Connections</span></div>
            <div class="kg-stat"><span class="stat-num">{meta.get('agents_count', 0)}</span><span class="stat-label">Agents</span></div>
            <div class="kg-stat"><span class="stat-num">{meta.get('steps_count', 0)}</span><span class="stat-label">Steps</span></div>
            <div class="kg-stat"><span class="stat-num">{meta.get('plugins_count', 0)}</span><span class="stat-label">Plugins</span></div>
            <div class="kg-stat"><span class="stat-num">{meta.get('tool_count', 0)}</span><span class="stat-label">Tools</span></div>
            <div class="kg-stat"><span class="stat-num">{meta.get('model_used', 'N/A')}</span><span class="stat-label">Model</span></div>
        </div>
        '''

        html = f'''
        <div class="knowledge-graph-container">
            {summary}
            <div class="kg-graph" id="kgGraph" style="position: relative; height: {container_height}px; width: 100%; max-width: {container_width}px; overflow-x: auto; overflow-y: visible; background: #0d1117; border-radius: 8px; padding: 20px; box-sizing: border-box;">
                {''.join(connections)}
                {''.join(nodes_html)}
            </div>
            <div class="kg-legend">
                <span style="color: #58a6ff;">📋 Task</span>
                <span style="color: #ff7b72;">🔄 Phase</span>
                <span style="color: #a371f7;">🤖 Agent</span>
                <span style="color: #a5d6ff;">📦 Context</span>
                <span style="color: #f0883e;">🧠 LLM</span>
                <span style="color: #7ee787;">🔧 Tool</span>
                <span style="color: #d29922;">🔌 Plugin</span>
                <span style="color: #79c0ff;">⚡ Step</span>
                <span style="color: #238636;">📤 Output</span>
                <span style="color: #d2a8ff;">💡 Analysis</span>
                <span style="color: #ffa657;">📍 Event</span>
                <span style="color: #8b949e;">🧩 Component</span>
            </div>
            <div class="kg-tooltip" id="kgTooltip"></div>
        </div>
        <script>
        (function() {{
            const tooltip = document.getElementById('kgTooltip');
            const nodes = document.querySelectorAll('.kg-node');

            nodes.forEach(node => {{
                node.addEventListener('mouseenter', function(e) {{
                    const data = this.dataset.tooltip;
                    if (data) {{
                        tooltip.innerHTML = data;
                        tooltip.style.display = 'block';
                        tooltip.style.left = (e.pageX + 15) + 'px';
                        tooltip.style.top = (e.pageY + 15) + 'px';
                        this.style.transform = 'scale(1.1)';
                        this.style.zIndex = '100';
                    }}
                }});
                node.addEventListener('mouseleave', function() {{
                    tooltip.style.display = 'none';
                    this.style.transform = 'scale(1)';
                    this.style.zIndex = '10';
                }});
                node.addEventListener('mousemove', function(e) {{
                    tooltip.style.left = (e.pageX + 15) + 'px';
                    tooltip.style.top = (e.pageY + 15) + 'px';
                }});
            }});
        }})();

        function highlightNode(nodeId) {{
            document.querySelectorAll('.kg-node').forEach(n => n.style.opacity = '0.3');
            const selected = document.querySelector('[data-node-id="' + nodeId + '"]');
            if (selected) {{
                selected.style.opacity = '1';
                selected.style.transform = 'scale(1.15)';
            }}
            setTimeout(() => {{
                document.querySelectorAll('.kg-node').forEach(n => n.style.opacity = '1');
            }}, 2000);
        }}
        </script>
        <style>
        .knowledge-graph-container {{ font-size: 11px; }}
        .kg-summary {{ display: flex; gap: 20px; padding: 12px; background: #161b22; border-radius: 8px; margin-bottom: 12px; flex-wrap: wrap; justify-content: center; }}
        .kg-stat {{ display: flex; flex-direction: column; align-items: center; text-align: center; }}
        .kg-stat .stat-num {{ font-size: 18px; font-weight: 600; color: #58a6ff; }}
        .kg-stat .stat-label {{ font-size: 10px; color: #8b949e; text-transform: uppercase; }}
        .kg-graph {{
            position: relative;
            min-height: 600px;
            overflow-x: auto;
            overflow-y: visible;
            background: #0d1117;
            border-radius: 8px;
            width: 100%;
        }}
        .kg-node {{
            position: absolute;
            background: #21262d;
            border: 2px solid;
            border-radius: 8px;
            padding: 8px 12px;
            min-width: 60px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s ease;
            z-index: 10;
        }}
        .kg-node:hover {{
            box-shadow: 0 0 20px rgba(88, 166, 255, 0.4);
        }}
        .kg-icon {{ font-size: 20px; margin-bottom: 4px; }}
        .kg-label {{ font-weight: 600; font-size: 10px; margin-bottom: 2px; }}
        .kg-type {{ font-size: 8px; text-transform: uppercase; opacity: 0.7; }}
        .kg-legend {{ display: flex; gap: 15px; padding: 10px; background: #161b22; border-radius: 6px; margin-top: 10px; flex-wrap: wrap; justify-content: center; font-size: 10px; }}
        .kg-tooltip {{
            display: none;
            position: fixed;
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 12px;
            max-width: 350px;
            font-size: 11px;
            z-index: 1000;
            box-shadow: 0 8px 30px rgba(0,0,0,0.6);
            color: #c9d1d9;
            line-height: 1.5;
        }}
        .kg-tooltip h4 {{ color: #58a6ff; margin: 0 0 8px 0; font-size: 12px; display: flex; align-items: center; gap: 6px; }}
        .kg-tooltip p {{ margin: 4px 0; color: #8b949e; font-size: 10px; }}
        .kg-tooltip .prop {{ color: #c9d1d9; background: #21262d; padding: 2px 6px; border-radius: 3px; }}
        .kg-tooltip .prop-name {{ color: #7ee787; font-weight: 500; }}
        </style>
        '''

        return html

    def _build_detailed_tooltip(self, node: GraphNode) -> str:
        """Build detailed tooltip for a node"""
        props = node.properties
        lines = [f'<h4>{self.NODE_ICONS.get(node.node_type, "●")} {node.label}</h4>']

        if node.node_type == "task":
            lines.append(f'<p><span class="prop-name">Task:</span> <span class="prop">{props.get("full_task", "N/A")[:80]}...</span></p>')
            lines.append(f'<p><span class="prop-name">Complexity:</span> <span class="prop">{props.get("complexity", "N/A")}</span></p>')
            lines.append(f'<p><span class="prop-name">Plan Steps:</span> <span class="prop">{props.get("plan_steps", 0)}</span></p>')
            lines.append(f'<p><span class="prop-name">Agents:</span> <span class="prop">{props.get("agents_count", 0)}</span></p>')

        elif node.node_type == "agent":
            lines.append(f'<p><span class="prop-name">Purpose:</span> <span class="prop">{props.get("purpose", "N/A")[:60]}...</span></p>')
            if props.get("capabilities"):
                lines.append(f'<p><span class="prop-name">Capabilities:</span></p>')
                for cap in props.get("capabilities", [])[:3]:
                    lines.append(f'<span class="prop">{cap}</span> ')
            lines.append(f'<p><span class="prop-name">LLM:</span> <span class="prop">{props.get("llm_used", "N/A")}</span></p>')
            lines.append(f'<p><span class="prop-name">Status:</span> <span class="prop">{props.get("status", "N/A")}</span></p>')

        elif node.node_type == "llm":
            lines.append(f'<p><span class="prop-name">Model:</span> <span class="prop">{props.get("model", "N/A")}</span></p>')
            lines.append(f'<p><span class="prop-name">Provider:</span> <span class="prop">{props.get("provider", "N/A")}</span></p>')
            lines.append(f'<p><span class="prop-name">Context:</span> <span class="prop">{props.get("context_window", "N/A")}</span></p>')
            lines.append(f'<p><span class="prop-name">Used by:</span> <span class="prop">{props.get("used_by", "N/A")[:15]}...</span></p>')

        elif node.node_type == "step":
            lines.append(f'<p><span class="prop-name">Step:</span> <span class="prop">{props.get("step_number", "?")}</span></p>')
            lines.append(f'<p><span class="prop-name">Description:</span> <span class="prop">{props.get("description", "N/A")[:60]}...</span></p>')
            lines.append(f'<p><span class="prop-name">Status:</span> <span class="prop">{props.get("status", "N/A")}</span></p>')
            if props.get("execution_time"):
                lines.append(f'<p><span class="prop-name">Time:</span> <span class="prop">{props.get("execution_time", 0):.2f}s</span></p>')

        elif node.node_type == "output":
            status = "✅ Success" if props.get("success") else "❌ Failed"
            lines.append(f'<p><span class="prop-name">Status:</span> {status}</p>')
            lines.append(f'<p><span class="prop-name">Results:</span> <span class="prop">{props.get("results_count", 0)}</span></p>')

        elif node.node_type == "phase":
            lines.append(f'<p><span class="prop-name">Phase:</span> <span class="prop">{node.label}</span></p>')
            lines.append(f'<p><span class="prop-name">Description:</span> <span class="prop">{props.get("description", "N/A")}</span></p>')

        elif node.node_type == "plugin":
            lines.append(f'<p><span class="prop-name">Plugin:</span> <span class="prop">{node.label}</span></p>')
            lines.append(f'<p><span class="prop-name">Type:</span> <span class="prop">{props.get("type", "Standard")}</span></p>')
            lines.append(f'<p><span class="prop-name">Tools:</span> <span class="prop">{", ".join(props.get("tools", [])) or "None"}</span></p>')
            lines.append(f'<p><span class="prop-name">Agents:</span> <span class="prop">{", ".join(props.get("agents", [])) or "None"}</span></p>')

        elif node.node_type == "context":
            lines.append(f'<p><span class="prop-name">Context:</span> <span class="prop">{node.label}</span></p>')
            lines.append(f'<p><span class="prop-name">Shared:</span> <span class="prop">{props.get("description", "N/A")}</span></p>')

        elif node.node_type == "knowledge":
            lines.append(f'<p><span class="prop-name">Summary:</span> <span class="prop">{props.get("summary", "N/A")[:80]}...</span></p>')

        elif node.node_type == "tool":
            status = "✅ Success" if props.get("success") else "❌ Failed"
            lines.append(f'<p><span class="prop-name">Tool:</span> <span class="prop">{props.get("name", "N/A")}</span></p>')
            if props.get("registered"):
                lines.append(f'<p><span class="prop-name">Category:</span> <span class="prop">{props.get("category", "N/A")}</span></p>')
                lines.append(f'<p><span class="prop-name">Source:</span> <span class="prop">{props.get("source", "N/A")}</span></p>')
                lines.append(f'<p><span class="prop-name">Description:</span> <span class="prop">{props.get("description", "N/A")[:100]}...</span></p>')
                return ''.join(lines)
            lines.append(f'<p><span class="prop-name">Status:</span> {status}</p>')
            lines.append(f'<p><span class="prop-name">Args:</span> <span class="prop">{json.dumps(props.get("arguments", {}))[:100]}...</span></p>')
            lines.append(f'<p><span class="prop-name">Result:</span> <span class="prop">{props.get("result", "N/A")[:100]}...</span></p>')

        elif node.node_type == "event":
            lines.append(f'<p><span class="prop-name">Type:</span> <span class="prop">{props.get("type", "N/A")}</span></p>')
            lines.append(f'<p><span class="prop-name">Data:</span> <span class="prop">{props.get("data", "N/A")[:50]}...</span></p>')
            lines.append(f'<p><span class="prop-name">Time:</span> <span class="prop">{props.get("timestamp", "N/A")}</span></p>')

        elif node.node_type == "component":
            lines.append(f'<p><span class="prop-name">Component:</span> <span class="prop">{node.label}</span></p>')
            lines.append(f'<p><span class="prop-name">Role:</span> <span class="prop">{props.get("description", "N/A")}</span></p>')

        return ''.join(lines)

    def _shorten(self, text: str, max_len: int) -> str:
        if not text:
            return "Unknown"
        if len(text) <= max_len:
            return text
        return text[:max_len-3] + "..."

    def export_json(self, graph: KnowledgeGraph) -> str:
        """Export graph to JSON format for interoperability."""
        data = {
            "metadata": graph.metadata,
            "nodes": [
                {
                    "id": n.id,
                    "label": n.label,
                    "type": n.node_type,
                    "properties": n.properties,
                    "connections": n.connections,
                }
                for n in graph.nodes.values()
            ],
        }
        return json.dumps(data, indent=2, default=str)

    def export_mermaid(self, graph: KnowledgeGraph) -> str:
        """Export graph to Mermaid flowchart format for Markdown rendering."""
        lines = ["```mermaid", "flowchart TD"]
        
        # Define nodes with styles
        for node in graph.nodes.values():
            color = self.NODE_COLORS.get(node.node_type, "#79c0ff")
            icon = self.NODE_ICONS.get(node.node_type, "●")
            safe_label = node.label.replace('"', '"')
            lines.append(f'    {node.id}["{icon} {safe_label}"]')
            lines.append(f'    style {node.id} fill:{color},stroke:#30363d')
        
        # Define connections
        for node in graph.nodes.values():
            for conn_id in node.connections:
                if conn_id in graph.nodes:
                    lines.append(f'    {node.id} --> {conn_id}')
        
        lines.append("```")
        return "\n".join(lines)

    def add_event_node(self, graph_id: str, event_type: str, data: Dict[str, Any], source: str = "") -> Optional[GraphNode]:
        """Add an event node to an existing graph for real-time updates."""
        graph = self.graphs.get(graph_id)
        if not graph:
            return None
        
        event_id = f"event_{len([n for n in graph.nodes.values() if n.node_type == 'event'])}"
        node = GraphNode(
            id=event_id,
            label=event_type,
            node_type="event",
            properties={
                "type": event_type,
                "data": data,
                "source": source,
                "timestamp": datetime.now().isoformat(),
            }
        )
        graph.nodes[event_id] = node
        
        # Connect to task node if exists
        if "task" in graph.nodes:
            graph.nodes["task"].connections.append(event_id)
        
        return node

    def subscribe_to_events(self) -> None:
        """Subscribe to event bus for automatic graph updates."""
        from src.core.event_bus import get_event_bus, EventType
        bus = get_event_bus()
        
        def on_tool_used(event):
            if hasattr(event, "data"):
                data = event.data if hasattr(event, "data") else {}
                # Add to all active graphs
                for graph_id in self.graphs:
                    self.add_event_node(graph_id, "tool_used", data, source="event_bus")
        
        bus.subscribe(EventType.TOOL_USED, on_tool_used)
        logger.info("KnowledgeGraphAgent subscribed to event bus")


_knowledge_graph_agent = None


def get_knowledge_agent() -> KnowledgeGraphAgent:
    global _knowledge_graph_agent
    if _knowledge_graph_agent is None:
        _knowledge_graph_agent = KnowledgeGraphAgent()
    return _knowledge_graph_agent


def generate_knowledge_graph(
    task: str,
    analysis: str = "",
    plan_steps: List[Dict[str, Any]] = None,
    agents_created: List[Dict[str, Any]] = None,
    execution_results: List[Dict[str, Any]] = None,
    llm_usage: Dict[str, str] = None,
    trace_events: List[Dict[str, Any]] = None,
    tool_usages: List[Dict[str, Any]] = None
) -> str:
    agent = get_knowledge_agent()
    return agent.generate_html_graph(
        task=task,
        analysis=analysis or "",
        plan_steps=plan_steps or [],
        agents_created=agents_created or [],
        execution_results=execution_results or [],
        llm_usage=llm_usage,
        trace_events=trace_events,
        tool_usages=tool_usages
    )
