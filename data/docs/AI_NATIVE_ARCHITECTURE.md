# AI-Native Architecture

This project now follows a hybrid AI-native pattern:

- `main agent`: one top-level self-improving orchestrator
- `skills`: reusable execution capabilities selected per task
- `task-specific agents`: specialized workers for delegated execution
- `tools/plugins`: runtime extension surface

## Recommended Folder Structure

```text
src/
  ai_native/
    main_agent.py          # Top-level self-improving orchestrator
    skills/
      registry.py          # Reusable execution skill catalog

  agents/
    self_improver.py       # Learning and improvement persistence
    coding_engineer.py     # Specialized coding worker
    research_agent.py      # Specialized research worker
    ui_designer_agent.py   # Specialized UI worker
    ...

  core/
    event_bus.py
    tool_registry.py
    plugin_system.py
    multi_llm_client.py
    workspace.py
    agent_evolution.py

  autonomous_agent.py      # Dynamic planner and executor
  multi_agent_system.py    # Runtime entrypoint that uses main_agent
  knowledge_graph.py       # Lifecycle and component visualization
```

## Agent vs Skill

Use `agents` when the system needs:

- a dedicated role with its own prompt/persona
- domain-specific execution logic
- persistent behavior across many tasks

Use `skills` when the system needs:

- reusable task capabilities
- orchestration primitives
- non-persona behaviors such as planning, routing, graphing, or self-improvement

## Current Decision

For this app, the right design is:

1. `SelfImprovingMainAgent` as the main orchestrator
2. `skills` to drive planning, routing, tool use, graphing, and reflection
3. `task-specific agents` for coding, research, UI, tutoring, and other delegated work

This gives you a cleaner AI-native architecture than making every capability a separate agent.
