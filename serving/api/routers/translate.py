"""
Translation endpoints.

POST /translate        - single item
POST /translate/batch  - up to 50 items (concurrent, high-throughput)

Brand name post-processing: loads data/brand_name_map.json and replaces
phonetic Cyrillic transliterations with correct brand spellings.
"""

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from redis.asyncio import Redis

from ..core.config import settings
from ..core.vllm_client import VLLMClient, vllm_client
from ..schemas.models import (
    BatchTranslateRequest,
    BatchTranslateResponse,
    ContentType,
    TranslateRequest,
    TranslateResponse,
)

router = APIRouter(prefix="/translate", tags=["translation"])

SYSTEM_PROMPT = (
    "你是一名专业的跨境电商中俄翻译，专注于运动鞋、服饰、配件、美妆类目。翻译要求：\n"
    "- 使用自然的俄语电商表达风格\n"
    "- 品牌名保留原始拼写（Nike、Adidas 等，不要转写为西里尔字母）\n"
    "- 尺码、颜色等属性用俄语电商规范翻译\n"
    "- 商品标题应简洁，便于用户快速浏览\n"
    "- 商品描述保持原文的卖点聚焦风格\n"
    "- 严禁添加原文中不存在的信息"
)

# Load brand name correction map at module load time
_BRAND_MAP: dict[str, str] = {}
_brand_map_path = Path("data/brand_name_map.json")
if _brand_map_path.exists():
    with open(_brand_map_path, encoding="utf-8") as f:
        _BRAND_MAP = json.load(f)


def _build_user_message(req: TranslateRequest) -> str:
    if req.content_type == ContentType.title:
        return f"将以下商品标题从中文翻译为俄语：\n\n{req.text}"
    elif req.content_type == ContentType.attribute:
        label = f"（{req.attribute_name}）" if req.attribute_name else ""
        return f"将以下商品属性{label}从中文翻译为俄语：\n\n{req.text}"
    else:
        return f"将以下商品描述从中文翻译为俄语：\n\n{req.text}"


def _max_tokens(content_type: ContentType) -> int:
    return {
        ContentType.title: settings.max_new_tokens_title,
        ContentType.attribute: settings.max_new_tokens_attribute,
        ContentType.description: settings.max_new_tokens_description,
    }[content_type]


def _apply_brand_corrections(text: str) -> str:
    """Replace known Cyrillic brand transliterations with correct spellings."""
    for wrong, correct in _BRAND_MAP.items():
        text = text.replace(wrong, correct)
    return text


def _cache_key(req: TranslateRequest) -> str:
    raw = f"{req.content_type}:{req.attribute_name or ''}:{req.text}"
    return "translate:" + hashlib.sha256(raw.encode()).hexdigest()


def get_client() -> VLLMClient:
    if vllm_client is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    return vllm_client


async def _translate_one(req: TranslateRequest, client: VLLMClient,
                          redis: Optional[Redis] = None) -> TranslateResponse:
    # Check cache
    if redis:
        key = _cache_key(req)
        cached = await redis.get(key)
        if cached:
            return TranslateResponse(
                translation=cached.decode(),
                content_type=req.content_type,
                source_text=req.text,
                model=settings.model_name,
                cached=True,
            )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_message(req)},
    ]

    try:
        text, _ = await client.complete(
            messages=messages,
            temperature=req.temperature,
            max_tokens=_max_tokens(req.content_type),
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Model error: {e}")

    text = _apply_brand_corrections(text)

    # Write to cache (30-day TTL)
    if redis:
        await redis.set(key, text.encode(), ex=60 * 60 * 24 * 30)

    return TranslateResponse(
        translation=text,
        content_type=req.content_type,
        source_text=req.text,
        model=settings.model_name,
        cached=False,
    )


@router.post("/", response_model=TranslateResponse)
async def translate(req: TranslateRequest, client: VLLMClient = Depends(get_client)):
    return await _translate_one(req, client)


@router.post("/batch", response_model=BatchTranslateResponse)
async def batch_translate(req: BatchTranslateRequest, client: VLLMClient = Depends(get_client)):
    tasks = [_translate_one(item, client) for item in req.items]
    results = await asyncio.gather(*tasks)
    return BatchTranslateResponse(results=list(results), total_items=len(results))
