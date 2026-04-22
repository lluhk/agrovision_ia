import os
import cv2
from fastapi import FastAPI, Request
from fastapi.responses import (
    HTMLResponse, JSONResponse, Response, StreamingResponse
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from services.config import SAVE_DIR, AGENT_EVENT_LIMIT
from services.event_repository import init_db, list_events, count_events
from services.video_monitor import start_monitor, get_current_frame, is_camera_online, generate_mjpeg
from services.ollama_client import chat_stream, check_ollama
from services.monitoring_agent import build_agent_messages, get_agent_status, AGENT_PROFILE
from services.schemas import ChatRequest

app = FastAPI(title="AgroVision AI")

os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)
os.makedirs(SAVE_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.on_event("startup")
def startup_event():
    init_db()
    start_monitor()


# ─── Dashboard ───────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    events = list_events(20)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"events": events}
    )


# ─── Health ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "AgroVision AI"}


# ─── Camera ──────────────────────────────────────────────────────────────────

@app.get("/camera/status")
def camera_status():
    online = is_camera_online()
    from services.config import CAMERA_SOURCE
    source_type = "file" if not CAMERA_SOURCE.startswith("http") else "stream"
    return {
        "online": online,
        "connected": online,
        "has_live_frame": get_current_frame() is not None,
        "source_type": source_type,
        "source": CAMERA_SOURCE
    }

@app.get("/frame")
def get_frame():
    frame = get_current_frame()
    if frame is None:
        return JSONResponse(content={"message": "Sem frame disponível."}, status_code=503)
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        return JSONResponse(content={"message": "Erro ao converter frame."}, status_code=500)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        generate_mjpeg(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ─── Events ──────────────────────────────────────────────────────────────────

@app.get("/events")
def get_events():
    return JSONResponse(content=list_events(50))


# ─── Agent ───────────────────────────────────────────────────────────────────

@app.get("/agent/status")
def agent_status():
    events = list_events(AGENT_EVENT_LIMIT)
    return get_agent_status(events)


# ─── Chat ────────────────────────────────────────────────────────────────────

@app.post("/chat")
async def chat(req: ChatRequest):
    events = list_events(AGENT_EVENT_LIMIT)
    history = [m.model_dump() for m in req.history]
    messages = build_agent_messages(req.question, history, events)

    async def stream_response():
        try:
            async for chunk in chat_stream(messages):
                yield chunk
        except Exception as e:
            yield f"\n[Erro ao conectar ao Ollama: {e}]"

    return StreamingResponse(stream_response(), media_type="text/plain")


# ─── Ollama status ───────────────────────────────────────────────────────────

@app.get("/ollama/status")
async def ollama_status():
    return await check_ollama()
