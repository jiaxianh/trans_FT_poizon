"""
Async client wrapping vLLM's OpenAI-compatible API.
Keeps a single httpx.AsyncClient per application lifecycle.
"""

import httpx
from .config import settings


class VLLMClient:
    def __init__(self):
        self._client = httpx.AsyncClient(
            base_url=settings.vllm_host,
            timeout=60.0,
        )

    async def complete(self, messages: list[dict], temperature: float = 0.1,
                       max_tokens: int = 256) -> tuple[str, int]:
        """
        Send a chat completion request to vLLM.
        Returns (generated_text, total_tokens).
        """
        payload = {
            "model": settings.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        response = await self._client.post("/v1/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        text = data["choices"][0]["message"]["content"].strip()
        total_tokens = data["usage"]["total_tokens"]
        return text, total_tokens

    async def close(self):
        await self._client.aclose()


# Module-level singleton, initialized in main.py lifespan
vllm_client: VLLMClient | None = None
