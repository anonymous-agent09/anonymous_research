# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import logging
import os
import time
import traceback
import uuid
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from dataclasses import dataclass


from src.agents.answer_agent import generate_answer
from src.agents.chat_history_agent import ask_chat_history
from src.agents.grader_agent_reflection import evaluate_document_relevance
from src.agents.out_of_scope_node import out_of_scope
from src.agents.patent_agent import ask_patent_agent
from src.agents.query_agent import regenerate_query, rephrase_user_query
from src.agents.request_router_agent import route_request, continue_after_routing
from src.agents.retriever_agent import invoke_retriever
from src.configs.llm_config import LLMConfig
from src.configs.retriever_config import VespaConfig, BaseRetrieverConfig
from src.graph.state import AgenticRAGState
from src.llm.llm_client import LLMClientFactory
from src.memory.agent_memory import delete_chat_history_before_today
from src.memory.postgres_utils import get_postgres_connection
from src.retriever.retriever_client import RetrieverClientFactory
from src.tools.patent_passage_search_tool import retrieve_patent_passages
from src.tools.patent_search_tool import get_patent_by_number, get_patents_for_multi_numbers
from src.utils.agent_util import finalize_rag_output

from langfuse import get_client
from langfuse.langchain import CallbackHandler

from src.utils.langfuse_util import create_langfuse_handler

logger = logging.getLogger(__name__)


@dataclass
class Context:
    user_id: str

class AgenticRAG:
    """
    Agentic-RAG service
    """
    def __init__(
            self,
            llm_config: LLMConfig,
            retriever_config: BaseRetrieverConfig,
            user_query: str,
            user_id: str,
            memory_config: dict,
            monitoring_config: dict,
            max_search_loops: int = 3,
    ):
        logger.info("Initializing AgenticRAGService with configuration:")
        self.llm = LLMClientFactory.create_llm_client(llm_config)
        self.retriever_client = RetrieverClientFactory.create_retriever_client(
            config=retriever_config)

        postgres_history_table = memory_config.get("postgres_history_table", "")
        memory_config.pop("postgres_history_table", None)
        postgres_conn = get_postgres_connection(memory_config)

        #create thread ID for a user
        self.thread_id = str(uuid.uuid4())

        # Initialize Langfuse client and Langfuse CallbackHandler for Langchain (tracing)
        #langfuse = get_client()
        #langfuse_handler = CallbackHandler()
        langfuse_handler = create_langfuse_handler(monitoring_config)

        config: RunnableConfig = {
            "configurable": {
                "retriever_client": self.retriever_client,
                "llm_client": self.llm,
                "thread_id": self.thread_id,
                "user_id": user_id,
                "max_search_loops": max_search_loops,
                "postgres_config": {
                    "postgres_conn": postgres_conn,
                    "postgres_history_table": postgres_history_table,
                }
            },
            "callbacks": [langfuse_handler]
        }
        self.graph_config = config
        self.state = AgenticRAGState
        self.initial_state = {
            "messages": [
                HumanMessage(content=user_query)
            ],
            "question": user_query,
            "original_query": user_query,
            "search_loop_count": 1,
            "max_search_loops": max_search_loops,
        }

        # Build graph
        self.graph = self.build_agentic_rag_graph()


    def build_agentic_rag_graph(self):
        """
        Build and compile the LangGraph workflow for Agentic RAG.
        Nodes are  functions that receive RunnableConfig and Runtime[Context].
        :return: Compiled graph ready for calling
        """
        try:
            logger.info("Building Agentic-RAG LangGraph workflow with RunnableConfig")
            rag_workflow = StateGraph(self.state, self.graph_config)

            # Define all nodes of the graph
            rag_workflow.add_node("rephrase_user_query", rephrase_user_query)
            rag_workflow.add_node("route_request", route_request)
            rag_workflow.add_node("ask_chat_history", ask_chat_history)
            rag_workflow.add_node("out_of_scope", out_of_scope)
            rag_workflow.add_node("invoke_retriever", invoke_retriever)
            rag_workflow.add_node("tools_call", ToolNode([retrieve_patent_passages, get_patent_by_number, get_patents_for_multi_numbers]))
            rag_workflow.add_node("patent_agent", ask_patent_agent)
            rag_workflow.add_node("regenerate_query", regenerate_query)
            rag_workflow.add_node("generate_answer", generate_answer)

            rag_workflow.add_edge(START, "rephrase_user_query")
            rag_workflow.add_edge("rephrase_user_query", "route_request")
            # route_request → route based on score
            rag_workflow.add_conditional_edges(
                "route_request",
                continue_after_routing,
                {
                    "continue": "invoke_retriever",
                    "out_of_scope": "out_of_scope",
                    "ask_chat_history": "ask_chat_history"
                },
            )
            # ask_chat_history → END
            rag_workflow.add_edge("ask_chat_history", END)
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

            # Graph State Persistence (Saves graph execution state)
            checkpointer = InMemorySaver()

            # Compile the rag_workflow
            logger.info("Compiling rag_workflow workflow")
            compiled_rag_graph = rag_workflow.compile(checkpointer=checkpointer)
            logger.info("✓ Graph rag_workflow compilation was successful")

            # Save to file
            # png_bytes = compiled_rag_graph.get_graph().draw_mermaid_png()
            # with open("workflow.png", "wb") as f:
            # f.write(png_bytes)

            return compiled_rag_graph

        except Exception as e:
            tb = traceback.format_exc()
            logger.error(
                f"An error occurred during compiling the agentic-RAG workflow: {str(e)} {tb}")
            print(
                f"An error occurred during compiling the agentic-RAG workflow: {str(e)} {tb}")
            return None


    def run_rag_graph_workflow(self):
        """
        Execute the agentic-RAG workflow
        :return:
        """
        try:
            # Delete all chat history for the current user where chat_date is before today.
            delete_chat_history_before_today(self.graph_config)

            rag_agents_output = []
            for state in self.graph.stream(
                    input=self.initial_state,
                    config=self.graph_config,
                    # stream_mode="values", #debug
            ):
                start = time.perf_counter()
                for agent_name, agent_output in state.items():

                    agent_result = {agent_name.upper(): agent_output}
                    rag_agents_output.append(agent_result)

                    end = time.perf_counter()
                    exe_time = end - start
                    start = exe_time
                    print(f"Agent Node: {agent_name} with {exe_time} Ms\n")
                    # print("Agent Result:")
                    #print(str(agent_output))  # Truncate output for display

                    logger.info(f"Agent/Node executed: {agent_name}")

            return rag_agents_output
        except Exception as e:
            tb = traceback.format_exc()
            logger.error(
                f"An error occurred during executing of the agentic-RAG workflow: {str(e)} {tb}")
            print(
                f"An error occurred during executing of the agentic-RAG workflow: {str(e)} {tb}")
            return []


def run_agentic_rag(user_id, qeustion):
    openai_api_key = os.getenv('OPENAI_API_KEY')


    logging.basicConfig(filename='agentic_rag_service_log.log', filemode='w',
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                        level=logging.INFO,
                        datefmt='%d-%b-%y %H:%M:%S')

    ### Openai #####
    openai_config = LLMConfig(
        provider="openai",
        model="gpt-5.4-mini", #"gpt-4o-mini", #"gpt-5.4-mini",
        # base_url="http://localhost:8000/v1",
        temperature=0.3,
        api_key=openai_api_key,
    )

    chatai_api_key = os.getenv('CHATAI_API_KEY')
    chatai_api_url = os.getenv('CHATAI_API_URL')
    chatai_model = "openai-gpt-oss-120b"
    chatai_model_ = "meta-llama-3.1-8b-instruct"
    chatai_config = LLMConfig(
        provider="saia-api",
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
        # base_url="http://localhost:8000/v1",
        temperature=0.1,
        api_key=google_api_key,
    )
    vespa_config = VespaConfig(
        vespa_endpoint=os.getenv('VESPA_ENDPOINT'),
        passage_schema_name="pt_passage",
        doc_schema_name="pt_doc",
        ranking_method="hybrid",
        embedding_endpoint=os.getenv('EMBEDDING_ENDPOINT'),
        ranking_method_profile="hybrid",
        search_type="passage",
    )
    postgres_params = {
        "host": " ",
        "port":  "",
        "dbname": " ",
        "user": "user1",
        "password": "",
        "postgres_history_table": ""
    }

    monitoring_config = {
        "host": os.getenv("LANGFUSE_BASE_URL_"),
        "public_key": os.getenv("LANGFUSE_PUBLIC_KEY_"),
        "secret_key": os.getenv("LANGFUSE_SECRET_KEY_")
    }

    #postgres_conn = get_postgres_connection(postgres_params)
    q = "Extract the list of technical concepts in the summary of this patent WO2015083155A1?"
    # q = "How cold plasma can be used for water treatment?"
    q = "How cold plasma used for cleaning?"
    #q = "I want the publication date of this patent WO20180318596A1?"
    agentic_rag = AgenticRAG(llm_config=openai_config,
                             retriever_config=vespa_config,
                             user_query=qeustion,
                             user_id=user_id,
                             memory_config=postgres_params,
                             monitoring_config=monitoring_config,
                             max_search_loops=2)

    agentic_rag_agents_output = agentic_rag.run_rag_graph_workflow()

    return finalize_rag_output(agentic_rag_agents_output)



if __name__ == "__main__":
    logging.basicConfig(filename='agentic_rag_service_log.log', filemode='w',
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                        level=logging.INFO,
                        datefmt='%d-%b-%y %H:%M:%S')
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
        provider="saia-api",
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
        model="gemini-2.5-flash",
        # base_url="http://localhost:8000/v1",
        temperature=0.3,
        api_key=google_api_key,
    )
    vespa_config = VespaConfig(
        vespa_endpoint=os.getenv('VESPA_ENDPOINT'),
        passage_schema_name="pt_passage",
        doc_schema_name="pt_doc",
        ranking_method="hybrid",
        embedding_endpoint=os.getenv('EMBEDDING_ENDPOINT'),
        ranking_method_profile="hybrid",
        search_type="passage",
    )

    postgres_params= {
        "host": "",
        "port": 5432,
        "dbname": "",
        "user": "",
        "password": "",
    }
    postgres_conn = get_postgres_connection(postgres_params)
    q = "Extract the list of technical concepts in the summary of this patent WO2015083155A1?"
    q = "How cold plasma can be used for water treatment?"
    #q = "How cold plasma used for cleaning?"
    #q = "I want the publication date of this patent US20230092209A1?"
    #q ="I want the family information of this patent US20230092209A1"
    agentic_rag = AgenticRAG( llm_config=gemini_config,
                              retriever_config= vespa_config,
                              user_query=q,
                              user_id="user1",
                              postgres_conn=postgres_conn,
                              postgres_history_table="", #research.agentic_rag_memory
                              max_search_loops=2)

    agentic_rag_agents_output = agentic_rag.run_rag_graph_workflow()
    print("=" * 80)
    #print(agentic_rag_agents_output)
    print(finalize_rag_output(agentic_rag_agents_output))
    print("=" * 80)


