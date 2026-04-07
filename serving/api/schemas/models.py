from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ContentType(str, Enum):
    title = "title"
    attribute = "attribute"
    description = "description"


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Chinese source text")
    content_type: ContentType = Field(ContentType.title, description="Type of product content")
    attribute_name: Optional[str] = Field(None, description="Attribute name (e.g. 颜色, 尺码) for content_type=attribute")
    temperature: float = Field(0.1, ge=0.0, le=1.0)


class TranslateResponse(BaseModel):
    translation: str
    content_type: ContentType
    source_text: str
    model: str
    cached: bool = False


class BatchTranslateRequest(BaseModel):
    items: list[TranslateRequest] = Field(..., min_length=1, max_length=50)


class BatchTranslateResponse(BaseModel):
    results: list[TranslateResponse]
    total_items: int
