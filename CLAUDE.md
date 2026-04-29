# Offline Tutor - Autonomous AI Coding Agent

## Project Overview
This is an autonomous offline AI coding agent that runs completely offline using Ollama. It features a multi-agent system with self-improvement capabilities.

## Architecture
- **src/ai_native/** - Native AI app with self-improving agents
- **src/agents/** - Various specialized agents (coding, research, media, etc.)
- **src/core/** - Core functionality (tools, LLM clients, workspace)
- **src/api/** - FastAPI routes
- **data/workspace/** - Agent working sandbox (not for new projects)

## Important: Creating New Projects
When asked to create new source code or a new project:
- **DO NOT** create projects inside `data/workspace/`
- Create new projects in a **separate directory** outside this repo
- Recommended location: `~/Projects/` or a dedicated projects folder
- Each new project should have its own:
  - `pyproject.toml` or `setup.py`
  - `src/` directory structure
  - `requirements.txt` or `uv.lock`

## Running the Project
```bash
# Install dependencies
pip install -e .

# Start the API server
python main.py

# Or use uvicorn directly
uvicorn main:app --reload
```

## Testing
```bash
pytest tests/
```
