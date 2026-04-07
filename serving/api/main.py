"""
FastAPI application entry point.

Start dev server:
    uvicorn serving.api.main:app --reload --port 8080

Production (via Docker Compose):
    uvicorn serving.api.main:app --host 0.0.0.0 --port 8080 --workers 4
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from .core.config import settings
from .core.vllm_client import VLLMClient
from .routers.translate import router as translate_router
import serving.api.core.vllm_client as vllm_module

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info(f"Connecting to vLLM at {settings.vllm_host} ...")
    vllm_module.vllm_client = VLLMClient()
    logger.info("vLLM client ready.")
    yield
    # Shutdown
    if vllm_module.vllm_client:
        await vllm_module.vllm_client.close()
    logger.info("Shutdown complete.")


app = FastAPI(
    title="中俄电商翻译 API",
    description="TranslateGemma 12B 精调模型，专注跨境电商中俄翻译",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(translate_router)

# Prometheus metrics at /metrics
Instrumentator().instrument(app).expose(app)


@app.get("/health")
async def health():
    return {"status": "ok", "model": settings.model_name}
