# Offline Autonomous Coding Agent

A completely offline AI-powered autonomous coding agent that runs locally using Ollama and Python. No internet connection required.

## Features

- **Completely Offline**: Runs entirely on your local machine
- **Multi-Agent System**: Dynamic planning and task-specific coding subagents
- **Tool Use**: File, shell, project, media, and git tools
- **Knowledge Graph**: Execution lifecycle graph for agents, tools, plugins, and steps
- **Self-Improvement**: Records executions and analyzes improvements over time
- **Web Interface**: Trace UI and AI Studio dashboard

## Architecture

- **Backend**: Python with FastAPI
- **LLM**: Ollama (local models)
- **Database**: SQLite for user data and progress
- **Frontend**: Trace UI and AI Studio dashboard

## Quick Start

### Prerequisites

1. **Python 3.8+** installed
2. **Ollama** installed and running
3. **llama3** model downloaded (or any compatible model)

### Installation

1. Clone or navigate to the project directory:
```bash
cd /Users/pratham/auto_agent/offline_tutor
```

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure Ollama is running and has llama3:
```bash
# Check Ollama status
ollama list

# Download llama3 if not present
ollama pull llama3
```

4. Start the coding agent server:
```bash
python agent_server.py --port 5000
```

5. Open your browser and go to: `http://127.0.0.1:5000/ai-studio`

## Usage

Submit autonomous tasks such as:

- "Analyze this repository and explain the architecture"
- "Create a Python script and run it"
- "Fix this bug and update the tests"
- "Generate a knowledge graph of the execution lifecycle"

## Project Structure

```text
offline_tutor/
|-- agent_server.py
|-- docs/
|   |-- AI_NATIVE_ARCHITECTURE.md
|-- src/
|   |-- ai_native/
|   |   |-- main_agent.py          # Self-improving main orchestrator
|   |   |-- skills/
|   |       |-- registry.py        # Reusable execution skills
|   |
|   |-- agents/                    # Task-specific specialist agents
|   |-- core/                      # Runtime infrastructure
|   |-- database/                  # Persistence layer
|   |-- tutor/                     # Tutor domain orchestration
|   |-- autonomous_agent.py        # Dynamic planner/executor
|   |-- multi_agent_system.py      # System runtime entrypoint
|   |-- knowledge_graph.py         # Execution lifecycle graph
```

## AI-Native Design

This app now uses a hybrid AI-native architecture:

- `SelfImprovingMainAgent` is the top-level orchestrator
- `skills` are reusable capabilities like planning, routing, tool execution, graphing, and reflection
- `task-specific agents` handle delegated domain work such as coding, research, UI, and tutoring

Use a new agent when you need a dedicated role/persona. Use a skill when the capability should be reusable across many tasks.

## Agents

### Self-Improving Main Agent
- Top-level orchestrator
- Recommends skills for each task
- Records executions and improvement opportunities

### Autonomous Agent
- Builds plans dynamically
- Creates subagents per step
- Executes tasks in dependency-aware parallel batches

### Specialized Agents
- `coding_engineer` for code and tool-heavy tasks
- `research_agent` for context gathering and analysis
- `ui_designer_agent` for interface and design tasks
- `media_agent` for local media generation workflows

## Configuration

Edit `.env` file to customize:
- Server settings (host, port)
- Ollama model selection
- Database location

## Supported Models

The system works with any Ollama model. Recommended models:
- `llama3:latest` (balanced, good for education)
- `mistral:latest` (fast, efficient)
- `codellama:latest` (good for structured responses)

## API Endpoints

- `POST /api/execute` - Main autonomous task execution
- `GET /api/commands` - Available commands
- `GET /api/health` - System health check

## Development

### Adding New Agents

1. Create new agent class in `src/agents/`
2. Register it in the agent registry if it should be discoverable
3. Add/extend skills if the capability should be reusable across tasks

## Troubleshooting

### Ollama Connection Issues
```bash
# Check if Ollama is running
ollama list

# Restart Ollama if needed
ollama serve
```

### Database Issues
Delete `agent.db` to reset the local agent database and start fresh.

### Performance Tips
- Use smaller models for faster responses
- Adjust `MAX_TOKENS` in config for quicker responses
- Consider GPU acceleration if available

## License

This project is designed for educational and personal use.
