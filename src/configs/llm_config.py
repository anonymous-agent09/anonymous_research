# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

from dataclasses import dataclass


@dataclass
class LLMConfig:
    provider: str              # "openai" | "gemini" | "chatai api" | "local llm"
    model: str
    api_key: str
    temperature: float = 0.5
    max_tokens: int = 10000
    top_p: float = 1.0
    base_url: str | None = None   # for local LLMs provider
    timeout: int = 30
    max_retries: int = 3
    streaming: bool = False
