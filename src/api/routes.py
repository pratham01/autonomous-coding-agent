"""FastAPI routes for the autonomous coding agent."""

import asyncio
import json
from datetime import datetime
from typing import Any, Dict, Optional
from dataclasses import dataclass, field

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.multi_agent_system import MultiAgentSystem
from src.core.multi_llm_client import multi_llm_client

router = APIRouter()
system = MultiAgentSystem()

class ExecuteRequest(BaseModel):
    task: str
    context: Optional[Dict[str, Any]] = None


class ExecuteResponse(BaseModel):
    success: bool
    content: str
    execution_time: float
    plan: Optional[Dict[str, Any]] = None
    agents_created: list[Dict[str, Any]] = []
    metadata: Dict[str, Any] = {}
    knowledge_graph: Optional[str] = None
    flow_diagram: Optional[str] = None
    trace_events: list[Dict[str, Any]] = []
    llm_interactions: list[Dict[str, Any]] = []

class HealthResponse(BaseModel):
    status: str
    ollama_connected: bool


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check system health"""
    connection_status = multi_llm_client.test_connection()
    ollama_ok = connection_status.get("all_working", False) or bool(connection_status.get("available"))
    
    return HealthResponse(
        status="healthy" if ollama_ok else "degraded",
        ollama_connected=ollama_ok,
    )

async def event_generator():
    """Async generator that yields events from the event bus."""
    from src.core.event_bus import get_event_bus, EventType
    
    bus = get_event_bus()
    event_queue = asyncio.Queue()
    done = False
    
    def queue_callback(event):
        """Callback to put events into the queue."""
        if not event.type == EventType.TERMINAL_OUTPUT:
            event_data = {
                'type': event.type.value if hasattr(event.type, 'value') else str(event.type),
                'timestamp': event.timestamp.isoformat(),
                'data': event.data,
                'source': event.source,
                'correlation_id': event.correlation_id,
            }
            try:
                event_queue.put_nowait(event_data)
            except:
                pass
    
    # Subscribe to relevant events
    for event_type in [
        EventType.TASK_RECEIVED, EventType.TASK_PLANNING, EventType.TASK_EXECUTING,
        EventType.AGENT_CREATED, EventType.AGENT_STARTED, EventType.AGENT_PROGRESS,
        EventType.AGENT_COMPLETED, EventType.LLM_CALL, EventType.TOOL_USED,
        EventType.FILE_OPERATION, EventType.CODE_EXECUTION, EventType.TASK_COMPLETED,
        EventType.TASK_FAILED, EventType.TERMINAL_OUTPUT
    ]:
        bus.subscribe(event_type, queue_callback)
    
    try:
        while not done:
            try:
                event_data = await asyncio.wait_for(event_queue.get(), timeout=0.5)
                yield f"data: {json.dumps(event_data)}\n\n"
            except asyncio.TimeoutError:
                yield f"data: {json.dumps({'type': 'ping', 'timestamp': datetime.now().isoformat()})}\n\n"
    except GeneratorExit:
        pass
    finally:
        # Unsubscribe
        for event_type in [
            EventType.TASK_RECEIVED, EventType.TASK_PLANNING, EventType.TASK_EXECUTING,
            EventType.AGENT_CREATED, EventType.AGENT_STARTED, EventType.AGENT_PROGRESS,
            EventType.AGENT_COMPLETED, EventType.LLM_CALL, EventType.TOOL_USED,
            EventType.FILE_OPERATION, EventType.CODE_EXECUTION, EventType.TASK_COMPLETED,
            EventType.TASK_FAILED, EventType.TERMINAL_OUTPUT
        ]:
            try:
                bus.unsubscribe(event_type, queue_callback)
            except:
                pass


@router.post("/execute/stream")
async def execute_task_stream(request: ExecuteRequest):
    """Execute task with streaming events for real-time UI updates."""
    from src.core.event_bus import get_event_bus
    
    bus = get_event_bus()
    bus.clear_history()
    
    async def stream_events():
        # Start event streaming loop
        async def event_generator():
            from src.core.event_bus import EventType
            import asyncio
            
            event_queue = asyncio.Queue()
            done = False
            
            def queue_callback(event):
                event_data = {
                    'type': event.type.value if hasattr(event.type, 'value') else str(event.type),
                    'timestamp': event.timestamp.isoformat(),
                    'data': event.data,
                    'source': event.source,
                    'correlation_id': event.correlation_id,
                }
                try:
                    event_queue.put_nowait(event_data)
                except:
                    pass
            
            # Subscribe to relevant events
            subscribed = []
            for event_type in [
                EventType.TASK_RECEIVED, EventType.TASK_PLANNING, EventType.TASK_EXECUTING,
                EventType.AGENT_CREATED, EventType.AGENT_STARTED, EventType.AGENT_PROGRESS,
                EventType.AGENT_COMPLETED, EventType.LLM_CALL, EventType.TOOL_USED,
                EventType.FILE_OPERATION, EventType.CODE_EXECUTION, EventType.TASK_COMPLETED,
                EventType.TASK_FAILED, EventType.TERMINAL_OUTPUT
            ]:
                bus.subscribe(event_type, queue_callback)
                subscribed.append(event_type)
            
            try:
                # Send initial status
                yield f"data: {json.dumps({'type': 'started', 'task': request.task, 'timestamp': datetime.now().isoformat()})}\n\n"
                
                while not done:
                    try:
                        event_data = await asyncio.wait_for(event_queue.get(), timeout=0.5)
                        yield f"data: {json.dumps(event_data)}\n\n"
                    except asyncio.TimeoutError:
                        yield f"data: {json.dumps({'type': 'ping', 'timestamp': datetime.now().isoformat()})}\n\n"
            except Exception as e:
                yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
            finally:
                for event_type in subscribed:
                    try:
                        bus.unsubscribe(event_type, queue_callback)
                    except:
                        pass
        
        # Run task execution in background and stream events
        import asyncio
        
        # Create task for execution
        task_result = None
        task_error = None
        
        async def run_task():
            nonlocal task_result, task_error
            try:
                task_result = await system.execute_task(request.task, context=request.context, return_plan=True)
            except Exception as e:
                task_error = str(e)
        
        # Start execution task
        execution_task = asyncio.create_task(run_task())
        
        # Stream events while execution runs
        generator = event_generator()
        async for event in generator:
            yield event
            # Check if execution is done
            if execution_task.done():
                break
        
        # Wait for completion if not already done
        if not execution_task.done():
            await execution_task
        
        # Send final result
        if task_error:
            yield f"data: {json.dumps({'type': 'task_error', 'message': task_error})}\n\n"
        else:
            # Generate graphs
            knowledge_graph_html = ""
            flow_diagram_html = ""
            
            try:
                from src.flow_generator import generate_flow_diagram
                from src.knowledge_graph import generate_knowledge_graph
                
                llm_usage = task_result.metadata.get("llm_usage", {}) if task_result else {}
                events = bus.get_history(limit=50)
                trace_events = [{
                    'type': e.type.value if hasattr(e.type, 'value') else str(e.type),
                    'timestamp': e.timestamp.isoformat(),
                    'data': e.data,
                    'source': e.source,
                } for e in events]
                
                knowledge_graph_html = generate_knowledge_graph(
                    task=request.task,
                    analysis=task_result.plan.get('analysis', '') if task_result and task_result.plan else '',
                    plan_steps=task_result.plan.get('steps', []) if task_result and task_result.plan else [],
                    agents_created=task_result.agents_created if task_result else [],
                    execution_results=[],
                    llm_usage=llm_usage,
                    trace_events=trace_events[-20:]
                )
            except Exception as e:
                import logging
                logging.warning(f"Graph generation failed: {e}")
            
            result_data = {
                'type': 'completed',
                'success': task_result.success if task_result else False,
                'content': str(task_result.content) if task_result else '',
                'execution_time': task_result.execution_time if task_result else 0,
                'plan': task_result.plan if task_result else None,
                'agents_created': task_result.agents_created if task_result else [],
                'metadata': task_result.metadata if task_result else {},
                'knowledge_graph': knowledge_graph_html,
                'trace_events': trace_events,
            }
            yield f"data: {json.dumps(result_data)}\n\n"
    
    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@router.post("/execute", response_model=ExecuteResponse)
async def execute_task(request: ExecuteRequest):
    """Execute an autonomous coding task."""
    try:
        from src.core.event_bus import get_event_bus
        bus = get_event_bus()
        
        # Clear previous history to get only relevant events
        bus.clear_history()
        
        result = await system.execute_task(request.task, context=request.context, return_plan=True)
        
        # Get events from bus history
        events = bus.get_history(limit=50)
        trace_events = []
        for event in events:
            trace_events.append({
                'type': event.type.value if hasattr(event.type, 'value') else str(event.type),
                'timestamp': event.timestamp.isoformat(),
                'data': event.data,
                'source': event.source,
                'correlation_id': event.correlation_id,
            })
        
        # Generate flow diagram and knowledge graph
        flow_diagram_html = ""
        knowledge_graph_html = ""
        
        try:
            from src.flow_generator import generate_flow_diagram
            from src.knowledge_graph import generate_knowledge_graph
            
            llm_usage = result.metadata.get("llm_usage", {})
            
            # Generate flow diagram
            flow_diagram_html = generate_flow_diagram(
                task=request.task,
                analysis=result.plan.get('analysis', '') if result.plan else '',
                plan_steps=result.plan.get('steps', []) if result.plan else [],
                agents_created=result.agents_created,
                execution_results=[]
            )
            
            # Generate knowledge graph
            knowledge_graph_html = generate_knowledge_graph(
                task=request.task,
                analysis=result.plan.get('analysis', '') if result.plan else '',
                plan_steps=result.plan.get('steps', []) if result.plan else [],
                agents_created=result.agents_created,
                execution_results=[],
                llm_usage=llm_usage,
                trace_events=trace_events[-20:]
            )
        except Exception as e:
            import logging
            logging.warning(f"Graph generation failed: {e}")

        # Get LLM interactions from trace events
        llm_interactions = []
        for event in trace_events:
            if event.get('type') == 'llm_call' or 'llm' in str(event.get('type', '')).lower():
                llm_interactions.append(event)

        return ExecuteResponse(
            success=result.success,
            content=str(result.content),
            execution_time=result.execution_time,
            plan=result.plan,
            agents_created=result.agents_created,
            metadata=result.metadata,
            knowledge_graph=knowledge_graph_html,
            flow_diagram=flow_diagram_html,
            trace_events=trace_events,
            llm_interactions=llm_interactions
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/commands")
async def get_available_commands():
    """Get list of available autonomous coding capabilities."""
    return {
        "capabilities": [
            "autonomous task planning",
            "dynamic subagent creation",
            "tool execution",
            "plugin loading",
            "knowledge graph generation",
            "self-improvement feedback loop",
        ],
        "usage": "POST your task to /api/execute",
    }

@router.get("/models")
async def get_available_models():
    """Get information about available AI models"""
    return {
        "available_models": multi_llm_client.list_available_models(),
        "provider": "Ollama (Local)",
        "status": "offline_capable",
        "description": "Autonomous coding agent running completely offline with local LLMs",
    }
