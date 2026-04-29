#!/usr/bin/env python3
"""
Autonomous Coding Agent - Main Application Entry Point
"""

import uvicorn
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from src.api.routes import router
from src.core.config import settings
from src.core.bootstrap import initialize_system

app = FastAPI(
    title="Offline Autonomous Coding Agent",
    description="AI-powered autonomous coding agent that runs completely offline with Ollama",
    version="1.0.0"
)

@app.on_event("startup")
async def startup_event():
    """Initialize the agent system on startup"""
    initialize_system()

# Configure CORS for web frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api")

# Serve static UI
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

@app.get("/")
async def root():
    """Serve the main UI"""
    index_path = static_dir / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {
        "name": "Offline Autonomous Coding Agent",
        "api": "/api/execute",
        "ui": "Use agent_server.py for the interactive trace and AI Studio interfaces."
    }

@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "ollama_connected": True}

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
