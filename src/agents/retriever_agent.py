# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import logging
import os
import traceback

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from src.configs.llm_config import LLMConfig
from src.graph.state import AgenticRAGState
from src.llm.llm_client import LLMClientFactory
from src.prompt.prompts import get_retriever_prompt
from src.tools.patent_passage_search_tool import retrieve_patent_passages
from src.tools.patent_search_tool import get_patent_by_number, get_patents_for_multi_numbers

logger = logging.getLogger(__name__)

def invoke_retriever(state: AgenticRAGState, config: RunnableConfig):
    """
        AI agent that calls a model to generate a response based on the current state.
        Given the query or question, it will decide to retrieve using the retriever tool.
        :param state: Current graph state containing the User's question
        :param config: Configuration for the runnable, including LLM provider settings
        :return: Dictionary with state update
        """
    try:
        logger.info("'retriever_agent' agent started the execution")
        question = state.get("question")
        retriever_prompt = get_retriever_prompt()
        prompt = retriever_prompt.format(question=question)


        llm = config["configurable"]['llm_client']
        retriever_tool = [retrieve_patent_passages, get_patent_by_number, get_patents_for_multi_numbers]
        llm_with_tools = llm.bind_tools(retriever_tool)

        response = llm_with_tools.invoke([{"role": "user", "content": prompt}])
        logger.info("'retriever_agent' agent finished the execution")

        return {
                "messages": [response]
                }
    except Exception as e:
        tb = traceback.format_exc()
        logger.error(
            f"An error occurred in retriever_agent with the user {config["configurable"]['user_id']}  :: {str(e)} {tb}")
        print(
            f"An error occurred with retriever_agent: {str(e)} {tb}")
        return {"messages": [AIMessage(content="I apologize, unable to generate an response.")]}



