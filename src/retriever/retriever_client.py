# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

from src.configs.retriever_config import BaseRetrieverConfig
from src.retriever.vespa_retriever import VespaPatentRetriever

from typing import Type


import logging


class RetrieverClientFactory:
    """
    Retriever client based on a search provider or database like Vespa-ai
    """
    retriever_provider: dict[str, Type] = {
        "vespa-ai": VespaPatentRetriever,
    }
    @classmethod
    def create_retriever_client(cls, config: BaseRetrieverConfig):
        retriever_config_type = config.retriever_config_type()
        if retriever_config_type not in cls.retriever_provider:
            logging.error(
                f"An error occurred during creating retriever client {retriever_config_type}")
            raise ValueError(f"Unsupported retriever config: {retriever_config_type}")

        # Storing a retriever class in a variable
        retriever_cls = cls.retriever_provider[retriever_config_type]
        return retriever_cls(config)
