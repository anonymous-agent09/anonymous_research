# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

from src.configs.llm_config import LLMConfig
from src.llm.llm import OpenAIClient, GeminiClient, ChataiClient

import logging

class LLMClientFactory:
    """
    LLM client based on a model provider like Openai, Gemini, or local LLM
    """

    @staticmethod
    def create_llm_client(config: LLMConfig):
        match config.provider.lower():
            case "openai":
                return OpenAIClient(config).get_llm()
            case "gemini":
                return GeminiClient(config).get_llm()
            case "saia-api":
                return ChataiClient(config).get_llm()
            case "local_llm":
                return None #ChataiClient(config).get_llm()
            case _:
                logging.error(f"Unsupported LLM provider: {config.provider}")
                raise ValueError(f"Unsupported LLM provider: {config.provider}")




