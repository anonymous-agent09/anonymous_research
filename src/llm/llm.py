# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

from abc import ABC, abstractmethod
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from src.configs.llm_config import LLMConfig


class BaseLLMClient(ABC):

    @abstractmethod
    def get_llm(self) -> BaseChatModel:
        pass


class OpenAIClient(BaseLLMClient):

    def __init__(self, config: LLMConfig):
        self.config = config

    def get_llm(self):
        return ChatOpenAI(
            model=self.config.model,
            api_key=self.config.api_key,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            top_p=self.config.top_p,
            base_url=self.config.base_url,
            timeout=self.config.timeout,
            max_retries=self.config.max_retries,
            streaming=self.config.streaming
        )


class GeminiClient(BaseLLMClient):

    def __init__(self, config: LLMConfig):
        self.config = config

    def get_llm(self):
        return ChatGoogleGenerativeAI(
            model=self.config.model,
            api_key=self.config.api_key,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            top_p=self.config.top_p,
            base_url=self.config.base_url,
            timeout=self.config.timeout,
            max_retries=self.config.max_retries,
            streaming=self.config.streaming,
        )

class ChataiClient(BaseLLMClient):

    def __init__(self, config: LLMConfig):
        self.config = config

    def get_llm(self):
        return ChatOpenAI(
            model=self.config.model,
            api_key=self.config.api_key,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            top_p=self.config.top_p,
            base_url=self.config.base_url,
            timeout=self.config.timeout,
            max_retries=self.config.max_retries,
            streaming=self.config.streaming
        )

