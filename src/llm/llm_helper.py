# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import logging

from src.rest.rest_models import RAGRequest
from src.configs.llm_config import LLMConfig

logger = logging.getLogger(__name__)

def handle_llm_provider(request: RAGRequest):
    """
    Handle different LLM providers based on the provider request.
    :param request:
    :return:
    """
    try:
        match request.llm_config.provider.lower():
            case "saia-api":
                llm_config = LLMConfig(
                    provider=request.llm_config.provider,
                    model=request.llm_config.model,
                    base_url=request.llm_config.base_url,
                    temperature=request.llm_config.temperature,
                    top_p=request.llm_config.top_p,
                    max_tokens=request.llm_config.max_tokens,
                    max_retries=request.llm_config.max_retries,
                    timeout=request.llm_config.timeout,
                    api_key=request.llm_config.api_key,
                    streaming=request.llm_config.streaming,
                )
                return llm_config
            case "openai":
                llm_config = LLMConfig(
                    provider=request.llm_config.provider,
                    model=request.llm_config.model,
                    temperature=request.llm_config.temperature,
                    top_p=request.llm_config.top_p,
                    max_tokens=request.llm_config.max_tokens,
                    max_retries=request.llm_config.max_retries,
                    timeout=request.llm_config.timeout,
                    api_key=request.llm_config.api_key,
                    streaming=request.llm_config.streaming,
                )
                return llm_config
            case "gemini":
                llm_config = LLMConfig(
                    provider=request.llm_config.provider,
                    model=request.llm_config.model,
                    temperature=request.llm_config.temperature,
                    top_p=request.llm_config.top_p,
                    max_tokens=request.llm_config.max_tokens,
                    max_retries=request.llm_config.max_retries,
                    timeout=request.llm_config.timeout,
                    api_key=request.llm_config.api_key,
                    streaming=request.llm_config.streaming,
                )
                return llm_config
            case "local_llm":
                # Handle local LLM
                return None
            case _:
                logger.error(f"Unknown LLM provider: {request.llm_config.provider}")
                return None

    except Exception as e:
        logger.error(f"Error in 'handle_llm_provider': {str(e)}")
        return None

