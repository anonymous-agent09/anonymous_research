# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)


from typing import Optional, Dict, Any, Literal, List
from dataclasses import dataclass, field
from abc import ABC, abstractmethod

class BaseRetrieverConfig(ABC):
    @abstractmethod
    def retriever_config_type(self) -> str:
        """Return the retriever type"""
        pass


@dataclass
class VespaConfig(BaseRetrieverConfig):
    vespa_endpoint: str  #vespa search endpoint
    passage_schema_name: str
    doc_schema_name: str
    ranking_method: str
    embedding_endpoint:  Optional[str] = None
    query_filter: Optional[Dict[str, Any]] = None
    ranking_method_profile: str = "bm25"
    hits: int = 10
    search_type: Literal["passage", "document"] = "passage"
    embedding_model: str = "PATENT_BERT"
    passage_retrieved_fields: List[str] = field(
        default_factory=lambda: ["ID", "PNK", "PASSAGE", "SECTION"]
    )
    document_retrieved_fields: List[str] = field(
        default_factory=lambda: ["ID", "PNK", "TIEN", "ABEN", "DETDEN", "CLMEN", "PY", "PD"]
    )

    def retriever_config_type(self) -> str:
        return "vespa-ai"


