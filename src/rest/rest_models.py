# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List, Literal


class LLMConfig(BaseModel):
    provider: str = Field(..., description="Name of the LLM provider (e.g., OpenAI, Gemini, saia-api, local_llm)")
    model: str = Field(..., description="The model name to use (e.g., gpt-4o)")
    api_key: str = Field(..., description="API key for authenticating with the LLM provider")
    temperature: float = Field(0.5, description="Sampling temperature for text generation")
    max_tokens: int = Field(10000, description="Maximum number of tokens in the generated output")
    top_p: float = Field(1.0, description="Nucleus sampling parameter (top-p) for generation")
    base_url: Optional[str] = Field(None, description="A custom base URL for the LLM API")
    timeout: int = Field(30, description="Timeout in seconds for LLM API requests")
    max_retries: int = Field(3, description="Maximum number of retries for failed requests")
    streaming: bool = Field(False, description="Whether to stream responses from the LLM")


class VespaConfig(BaseModel):
    vespa_endpoint: str = Field(..., description="URL of the Vespa search endpoint")
    passage_schema_name: str = Field(..., description="Name of the Vespa schema for passages")
    doc_schema_name: str = Field(..., description="Name of the Vespa schema for documents")
    ranking_method: str = Field(..., description="Method used to rank search results")
    embedding_endpoint: str = Field(..., description="Optional endpoint for generating embeddings")
    embedding_model: str = Field("PATENT_BERT", description="Embedding model to use for similarity search")
    query_filter: Optional[Dict[str, Any]] = Field(default_factory=dict,
                                                   description="Optional filter to apply to queries")
    ranking_method_profile: str = Field("bm25", description="Ranking method profile to use")
    hits: int = Field(10, description="Number of hits/documents to retrieve per query")
    search_type: Literal["passage", "document"] = Field("passage",
                                                        description="Whether to search passages or full documents")

    @staticmethod
    def _default_passage_fields() -> List[str]:
        return ["ID", "PNK", "PASSAGE", "SECTION"]

    @staticmethod
    def _default_document_fields() -> List[str]:
        return ["ID", "PNK", "TIEN", "ABEN", "DETDEN", "CLMEN", "PY", "PD"]

    passage_retrieved_fields: List[str] = Field(
        default_factory=_default_passage_fields,
        description="Fields to retrieve for passages"
    )
    document_retrieved_fields: List[str] = Field(
        default_factory=_default_document_fields,
        description="Fields to retrieve for Patent Documents."
    )


class MemoryConfig(BaseModel):
    postgres_host: str = Field(..., description="Hostname or IP address of the database server")
    port: int = Field(..., description="Port number on which the database server is listening")
    dbname: str = Field(..., description="Name of the database to connect to")
    user: str = Field(..., description="Username for database authentication")
    password: str = Field(..., description="Password for database authentication")
    postgres_history_table: str = Field(..., description="Name of the table where chat history is stored")


class UserRequest(BaseModel):
    question: str = Field(..., description="The question asked by the user")
    user_ID: str = Field(..., description="Unique identifier for the user")
    max_search_loops: int = Field(2, description="The maximum number of search attempts the agent can make. ")

class MonitoringConfig(BaseModel):
    langfuse_host: str = Field(..., description="The Langfuse endpoint 'Self-Hosting'")
    secret_key: str = Field(..., description="The private key for Langfuse")
    public_key: str = Field(..., description="The public key for Langfuse")


class RAGRequest(BaseModel):
    llm_config: LLMConfig
    vespa_config: VespaConfig
    memory_config: MemoryConfig
    user_request: UserRequest
    monitoring_config: MonitoringConfig


class RAGResponse(BaseModel):
    question: str = Field(..., description="The user question that was asked")
    answer: str = Field(..., description="The generated answer from the RAG system")
    context: str = Field(..., description="Relevant context retrieved from patents")
    sources: List[str] = Field(
        default_factory=list,
        description="List of sources (patent numbers) used to generate the answer"
    )

