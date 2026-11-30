# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import logging
import os
import traceback

from langchain.tools import tool, ToolRuntime

from src.graph.state import AgenticRAGState

logger = logging.getLogger(__name__)

from src.utils.agent_util import format_langchain_docs, truncate_documents_by_tokens


@tool("retrieve_patent_passages",
      description=("Perform a patent passage search."
                   "Use this tool for searching patent information, and returns the most relevant passages extracted from patent documents")
      )
def retrieve_patent_passages(runtime: ToolRuntime) -> str:
    """
    Search for the top K most relevant patent passages that match the query.
    Args:
        state: a Langgraph state within A natural language search query describing the
            information or topic (Example: 'cold plasma for skin treatment')
        :param runtime: for accessing runtime information like state and config
    Returns:
        (str) A collection of patent Documents/passages with sources.

    """
    try:
        logger.info("Passage retriever tool started execution")
        config = runtime.config
        retriever_client = config["configurable"]['retriever_client']

        search_results = retriever_client.get_relevant_passages(query=runtime.state["question"])
        search_results = truncate_documents_by_tokens(docs=search_results)
        formated_search_results = format_langchain_docs(search_results)
        if formated_search_results is not None:
            logger.info("Passage retriever tool finished execution")
            return formated_search_results
        else:
            return "No data is returned by the tool, please try again!"

    except Exception as e:
        logger.error(f":An error occurred in the tool of retrieving patent passages: {str(e)}")
        return f"An error occurred in the tool of retrieving patent passages!{str(e)}"


@tool("retrieve_patent_passages_in_section",
      description=("Perform a patent passage search in specific section in patent document."
                   "Use this tool for searching patent information from specific section like abstract, description, or claims."
                   "This method extracts and returns information from selected patent sections such as the abstract, claims, description, or other specified passages. "
                   "It is used to present targeted parts of a patent relevant to the query or analysis task.")
      )
def retrieve_patent_passages_in_section(section: str, runtime: ToolRuntime) -> str:
    """
    Search for the top K most relevant patent passages in specific section that match the query.
    Args:
        state: a Langgraph state within A natural language search query describing the
            information or topic (Example: 'cold plasma for skin treatment')
        :param section: patent section, the value of this parameter should be 'abstract', 'description', or 'claims'
        :param runtime: for accessing runtime information like state and config
    Returns:
        (str) A collection of patent Documents/passages with sources.

    """
    try:
        config = runtime.config
        retriever_client = config["configurable"]['retriever_client']

        search_results = retriever_client.passage_search_with_filter(query=runtime.state["question"],
                                                                     section=section)
        formated_search_results = format_langchain_docs(search_results)
        if formated_search_results is not None:
            return formated_search_results
        else:
            return "No data is returned by the tool, please try again!"

    except Exception as e:
        logger.error(f":An error occurred in the tool of retrieving patent passages with filter: {str(e)}")
        return f"An error occurred in the tool of retrieving patent passages!{str(e)}"
