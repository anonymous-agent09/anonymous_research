from src.graph.agentic_rag_orch import AgenticRAG
from src.rest.rest_models import RAGRequest


def create_agent(request: RAGRequest) -> AgenticRAG:
    return AgenticRAG(
        llm_config=request.llm_config.dict(),
        retriever_config=request.vespa_config.dict(),
        user_query=request.user_request.question,
        user_id=request.user_request.user_ID,
        postgres_conn={
            "host": request.memory_config.postgres_host,
            "port": request.memory_config.port,
            "dbname": request.memory_config.dbname,
            "user": request.memory_config.user,
            "password": request.memory_config.password,
        },
        postgres_history_table=request.memory_config.postgres_history_table,
        max_search_loops=2
    )