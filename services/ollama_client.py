import json
import httpx
from typing import List, Dict, AsyncGenerator
from services.config import OLLAMA_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT, OLLAMA_KEEP_ALIVE

async def chat_stream(messages: List[Dict[str, str]]) -> AsyncGenerator[str, None]:
    """Stream chat response from Ollama."""
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": True,
        "keep_alive": OLLAMA_KEEP_ALIVE,
    }

    async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
        async with client.stream("POST", OLLAMA_URL, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    content = data.get("message", {}).get("content", "")
                    if content:
                        yield content
                    if data.get("done"):
                        break
                except json.JSONDecodeError:
                    continue

async def warmup(model: str = OLLAMA_MODEL):
    """Ping Ollama to keep model warm."""
    try:
        base_url = OLLAMA_URL.replace("/api/chat", "")
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{base_url}/api/tags")
            return resp.status_code == 200
    except Exception:
        return False

async def check_ollama() -> Dict:
    """Check if Ollama is running and model is available."""
    try:
        base_url = OLLAMA_URL.replace("/api/chat", "")
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{base_url}/api/tags")
            if resp.status_code == 200:
                data = resp.json()
                models = [m["name"] for m in data.get("models", [])]
                model_available = any(OLLAMA_MODEL in m for m in models)
                return {
                    "online": True,
                    "model": OLLAMA_MODEL,
                    "model_available": model_available,
                    "available_models": models
                }
    except Exception as e:
        return {"online": False, "error": str(e)}
