# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import logging
import os
import time

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.agents.answer_agent import generate_answer
from src.agents.grader_agent_reflection import evaluate_document_relevance
from src.agents.out_of_scope_node import out_of_scope
from src.agents.patent_agent import ask_patent_agent
from src.agents.query_agent import regenerate_query
from src.agents.request_router_agent import route_request, continue_after_routing
from src.agents.retriever_agent import invoke_retriever
from src.configs.llm_config import LLMConfig
from src.configs.retriever_config import VespaConfig
from src.graph.state import AgenticRAGState
from src.llm.llm_client import LLMClientFactory
from src.retriever.retriever_client import RetrieverClientFactory
from src.tools.patent_passage_search_tool import retrieve_patent_passages
from src.tools.patent_search_tool import get_patent_by_number

logger = logging.getLogger(__name__)


def create_rag_graph(state: AgenticRAGState, config: RunnableConfig):

    rag_workflow = StateGraph(state, config=config)

    # Define the nodes we will cycle between
    rag_workflow.add_node("route_request", route_request)
    rag_workflow.add_node("out_of_scope", out_of_scope)
    rag_workflow.add_node("invoke_retriever", invoke_retriever)
    rag_workflow.add_node("tools_call", ToolNode([retrieve_patent_passages, get_patent_by_number]))
    rag_workflow.add_node("patent_agent", ask_patent_agent)
    rag_workflow.add_node("regenerate_query", regenerate_query)
    rag_workflow.add_node("generate_answer", generate_answer)

    rag_workflow.add_edge(START, "route_request")
    # route_request → route based on score
    rag_workflow.add_conditional_edges(
        "route_request",
        continue_after_routing,
        {
            "continue": "invoke_retriever",
            "out_of_scope": "out_of_scope",
        },
    )
    # Out of scope → END
    rag_workflow.add_edge("out_of_scope", END)
    # Retrieve node creates tool call
    rag_workflow.add_conditional_edges(
        "invoke_retriever",
        tools_condition,
        {
            "tools": "tools_call",
            END: END,
        },
    )
    # Edges taken after the `action` node is called.
    rag_workflow.add_conditional_edges(
        "tools_call",
        # Assess agent decision
        evaluate_document_relevance,
    )
    rag_workflow.add_edge("patent_agent", END)
    rag_workflow.add_edge("generate_answer", END)
    rag_workflow.add_edge("regenerate_query", "invoke_retriever")

    checkpointer = InMemorySaver()

    # Compile the rag_workflow
    logger.info("Compiling rag_workflow workflow")
    compiled_rag_graph = rag_workflow.compile(checkpointer=checkpointer)
    logger.info("✓ Graph rag_workflow compilation was successful")

    # Save to file
    png_bytes = compiled_rag_graph.get_graph().draw_mermaid_png()
    with open("workflow.png", "wb") as f:
        f.write(png_bytes)

    return compiled_rag_graph

def run_rag_graph(graph, initial_state):
    for state in graph.stream(
            input=initial_state,
            config=config,
    ):
        # Print the name of the current node and its output for each step.
        for node_name, node_output in state.items():
            print(f"Agent Node: {node_name}\n")
            # print("Agent Result:")
            print(str(node_output))  # Truncate output for display

            logger.info(f"Node executed: {node_name}")
            logger.info(f"Updates: {node_output}")

    #print("State History::", list(graph.get_state_history(config)))

def ask_rag():
    print()


if __name__ == "__main__":
    start_time = time.time()
    openai_api_key = os.getenv('OPENAI_API_KEY')


    ### Openai #####
    openai_config = LLMConfig(
        provider="openai",
        model="gpt-4o-mini",
        # base_url="http://localhost:8000/v1",
        temperature=0.3,
        api_key=openai_api_key,
    )

    chatai_api_key = os.getenv('CHATAI_API_KEY')
    chatai_api_url = os.getenv('CHATAI_API_URL')
    chatai_model = "openai-gpt-oss-120b"
    chatai_model_ = "meta-llama-3.1-8b-instruct"
    chatai_config = LLMConfig(
        provider="chatai",
        model=chatai_model,
        base_url=chatai_api_url,
        temperature=0.3,
        api_key=chatai_api_key,
    )

    ### Gemini ####
    google_api_key = os.getenv('GOOGLE_API_KEY')
    os.environ["GOOGLE_API_KEY"] = google_api_key
    gemini_config = LLMConfig(
        provider="gemini",
        model="gemini-3-flash-preview",
        temperature=0.3,
        api_key=google_api_key,
    )
    vespa_config = VespaConfig(
        vespa_endpoint=os.getenv('VESPA_ENDPOINT'),
        passage_schema_name="pt_passage",
        ranking_method="hybrid",
        embedding_endpoint=os.getenv('EMBEDDING_ENDPOINT'),
        ranking_method_profile="hybrid",
        search_type="passage",
    )

    llm = LLMClientFactory.create_llm_client(chatai_config)

    # create retriever client instance
    retriever_client = RetrieverClientFactory.create_retriever_client(
        config=vespa_config)

    # Define the system prompt instructing the agent on how to answer the user's question.
    SYSTEM_PROMPT = """You will act as assistant"""

    # Define the user's initial question about exchange rates.
    #USER_PROMPT = """Summarize this patent US20210375588A1?"""
    USER_PROMPT = "search for patent US10039927B2 and summarize it?"
    # Initialize a LangGraph thread with a unique ID for state management.
    thread_config = {"configurable": {"thread_id": "1"}}
    config: RunnableConfig = {
        "configurable": {
            "retriever_client": retriever_client,
            "llm_client": llm,
            "thread_id": "1",
            "user_id": "MSO",
            "max_search_loops": 3,

        }
    }

    graph = create_rag_graph(state= AgenticRAGState, config=config)
    # Execute the LangGraph workflow, streaming the results of each node.
    initial_state = {
        "messages": [
            HumanMessage(content=USER_PROMPT)
        ],
        "question": USER_PROMPT,
        "original_query": USER_PROMPT,
        "search_loop_count": 1,
        "max_search_loops": 2,
    }

    run_rag_graph(graph, initial_state=initial_state)


        #print("\n====================\n")