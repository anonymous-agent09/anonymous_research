# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import uvicorn
import os
import logging
import sys

sys.path.append("..")
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from typing import Generator
import json

from src.graph.agentic_rag_orch import AgenticRAG
from src.llm.llm_helper import handle_llm_provider
from src.rest.rest_models import RAGResponse, RAGRequest
from src.configs.llm_config import LLMConfig
from src.configs.retriever_config import VespaConfig
from src.utils.agent_util import finalize_rag_output
from src.rest.rest_util import validate_rag_request


logger = logging.getLogger(__name__)
app = FastAPI(title="Agentic-RAG API", version="1.0")

@app.get("/")
async def root():
    return {"message": 'Welcome to the Agentic RAG API', "Health Status": "OK"}

def stream_rag_response(agentic_rag: "AgenticRAG") -> Generator[str, None, None]:
    """
    Generator function to stream chunks from AgenticRAG.
    """
    try:
        # Assuming your AgenticRAG class has a method `run_streaming` that yields chunks
        for chunk in agentic_rag.run_streaming():
            # Each chunk should be a string
            yield f"data: {json.dumps({'chunk': chunk})}\n\n"
        # Once done, signal end of stream
        yield f"data: {json.dumps({'done': True})}\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'error': str(e)})}\n\n"


@app.post("/p4s/agentic_rag/ask-rag", response_model=RAGResponse,
          summary="Run Agentic RAG service on patent data",
          description="Agentic PatentQA is an intelligent Retrieval-Augmented Generation (RAG) service designed to answer questions about patents using an agent-based workflow.",
          )
async def ask_rag_agent(request: RAGRequest):
    """
    Run the RAG system and return full response.
    """
    logger.info(f"Starting Agentic RAG API call for user '{request.user_request.user_ID}'")
    # validate the request parameters
    try:
        validated_request = validate_rag_request(request.model_dump())
        logger.info("Validating request parameters are OK...")
    except Exception as e:
        logger.error(f" The RAG request validation failed (Rest-API): {str(e)}")
        print(str(e))
        return RAGResponse(
            question="",
            answer="The RAG request validation failed (Rest-API), please check the request parameters!",
            context="",
            sources=""
        )

    try:
        llm_config = handle_llm_provider(request)
        if not llm_config:
            return RAGResponse(
                question="",
                answer="The RAG request validation failed (Rest-API), please check the request parameters!",
                context="",
                sources=""
            )

        vespa_config = VespaConfig(
            vespa_endpoint=request.vespa_config.vespa_endpoint,
            passage_schema_name=request.vespa_config.passage_schema_name,
            doc_schema_name=request.vespa_config.doc_schema_name,
            ranking_method=request.vespa_config.ranking_method,
            embedding_endpoint=request.vespa_config.embedding_endpoint,
            embedding_model=request.vespa_config.embedding_model,
            ranking_method_profile=request.vespa_config.ranking_method_profile,
            hits=request.vespa_config.hits,
            search_type=request.vespa_config.search_type,
            passage_retrieved_fields=request.vespa_config.passage_retrieved_fields,
            document_retrieved_fields=request.vespa_config.document_retrieved_fields
        )

        memory_config = {
            "host": request.memory_config.postgres_host,
            "port": request.memory_config.port,
            "dbname": request.memory_config.dbname,
            "user": request.memory_config.user,
            "password": request.memory_config.password,
            "postgres_history_table": request.memory_config.postgres_history_table
        }

        monitoring_config = {
            "host": request.monitoring_config.langfuse_host,
            "secret_key": request.monitoring_config.secret_key,
            "public_key": request.monitoring_config.public_key
        }

        # Initialize AgenticRAG
        agentic_rag = AgenticRAG(
            llm_config=llm_config,
            retriever_config=vespa_config,
            user_query=request.user_request.question,
            user_id=request.user_request.user_ID,
            memory_config=memory_config,
            monitoring_config=monitoring_config,
            max_search_loops=request.user_request.max_search_loops
        )
        if not isinstance(agentic_rag, AgenticRAG):
            logger.error("AgenticRAG instance was not created correctly")
            print("Error: AgenticRAG instance was not created correctly!!!")
            return RAGResponse(
                question="",
                answer="AgenticRAG instance was not created correctly! Please check the request parameters",
                context="",
                sources=""
            )

        # Run synchronous full response (non-streaming)
        agent_rag_response = agentic_rag.run_rag_graph_workflow()
        if agent_rag_response:
            agent_rag_response = finalize_rag_output(agent_rag_response)
            return RAGResponse(**agent_rag_response)

    except Exception as e:
        logger.error(f"An error occurred with requesting Rest-API for user '{request.user_request.user_ID}': {str(e)}")
        print(f"An error occurred with requesting Rest-API: {str(e)}")

    return RAGResponse(
        question=request.user_request.question,
        answer="No answer found! or An error occurred with requesting Rest-API",
        context="",
        sources=""
    )

@app.post("/rag/stream")
async def rag_stream_endpoint(request: RAGRequest):
    """
    Stream the RAG system response as Server-Sent Events (SSE).
    """
    try:
        # Initialize AgenticRAG
        agentic_rag = AgenticRAG(
            llm_config=request.llm_config,
            retriever_config=request.vespa_config,
            user_query=request.user_request.question,
            user_id=request.user_request.user_ID,
            postgres_conn=request.memory_config,  # adjust based on your connection handling
            postgres_history_table=request.memory_config.postgres_history_table,
            max_search_loops=2
        )

        # Return streaming response using SSE
        return StreamingResponse(
            stream_rag_response(agentic_rag),
            media_type="text/event-stream"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    logging.basicConfig(filename='agentic_rag_service_logs.log', filemode='a',
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                        level=logging.INFO,
                        datefmt='%d-%b-%y %H:%M:%S')

    uvicorn.run(app,host="127.0.0.1", port=8000)