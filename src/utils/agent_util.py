# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import logging
import traceback

from langchain_core.messages import HumanMessage
import tiktoken
from langchain_core.documents import Document
from typing import List, Any
import os

logger = logging.getLogger(__name__)


def finalize_rag_output(rag_agents_output_list: List[Any]):
    """
    Parse a list of RAG agent outputs and return output dictionary
    :param rag_agents_output_list:
    :return: {question, answer, sources, context}
    """
    agent_list = ["GENERATE_ANSWER", "PATENT_AGENT", "ASK_CHAT_HISTORY", "OUT_OF_SCOPE"]
    if not rag_agents_output_list:
        return None
    try:
        for agent_dict in rag_agents_output_list:
            for agent, output in agent_dict.items():
                if agent in agent_list:
                    rag_response = output.get("rag_response", {})
                    return {
                        "question": output.get("question", ""),
                        "answer": rag_response.get("answer", ""),
                        "sources": rag_response.get("sources", ""),
                        "context": output.get("doc_search_results", "")
                    }
    except Exception as e:
        tb = traceback.format_exc()
        logger.error(
            f"An error occurred with finalize_rag_output: {str(e)} {tb}")
        return None


def get_latest_query(messages: List) -> str:
    """Get the latest user query from messages.

    :param messages: List of messages
    :returns: Latest query text
    :raises ValueError: If no user query found
    """
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content

    raise ValueError("No user query found in messages")


formatted_doc = (
    "Document start\n"
    f"This Document belongs to the source 'source'\n"
    f"Content: 'doc.page_content'\n"
    "Document end\n"
)


def format_langchain_docs(docs):
    try:
        formatted = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "section")
            formatted.append(f"Patent Number: {source} :: Content: {doc.page_content}")
        return "\n".join(formatted)

    except Exception as e:
        logging.error(
            f"An error occurred with format_langchain_docs: {str(e)}")
        print(f"An error occurred with format_langchain_docs: {str(e)}")
        return None


def truncate_documents_by_tokens(
        docs: List[Document],
        max_tokens: int = 120000,
        model: str = "gpt-4o-mini"
) -> List[Document]:
    """
    Truncate a list of LangChain Documents from the end
    so that the total token count does not exceed max_tokens.

    Args:
        docs: List of LangChain Document objects.
        max_tokens: Maximum allowed total tokens.
        model: LLM model name for tokenization.

    Returns:
        List[Document]: truncated list of documents.
    """

    os.environ['HTTP_PROXY'] = 'http://proxy.fiz-karlsruhe.de:8888'
    os.environ['HTTPS_PROXY'] = 'http://proxy.fiz-karlsruhe.de:8888'
    try:
        encoding = tiktoken.encoding_for_model(model)
        # Compute tokens per document
        token_counts = [len(encoding.encode(doc.page_content)) for doc in docs]
        total_tokens = sum(token_counts)

        # If total tokens already within limit, return as is
        if total_tokens <= max_tokens:
            return docs.copy()

        truncated_docs = docs.copy()

        # Remove documents from the end until under max_tokens
        while truncated_docs and total_tokens > max_tokens:
            removed_doc = truncated_docs.pop()  # remove last document
            removed_tokens = token_counts[len(truncated_docs)]  # corresponding token count
            total_tokens -= removed_tokens

        return truncated_docs

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(
            f"An error occurred with truncate_documents_by_tokens : {str(e)} {tb}")
        return docs


def truncate_context_by_tokens(context: str,
                            remove_from: str = "end",
                            max_tokens: int = 120000,
                            model: str = "gpt-4o-mini") -> str:
    """
    Truncate text from the end if it exceeds the maximum token limit.

    Args:
        context (str): Input text
        remove_from (str): Where to remove tokens from ("start" or "end")
        max_tokens (int): Maximum allowed tokens
        model: LLM model name for tokenization.

    Returns:
        str: Truncated text within token limit
    """
    try:
        encoding = tiktoken.encoding_for_model(model)
        tokens = encoding.encode(context)

        if len(tokens) <= max_tokens:
            return context

        if remove_from == "start":
            truncated_tokens = tokens[-max_tokens:]
        else:  # default remove from end
            truncated_tokens = tokens[:max_tokens]
        truncated_text = encoding.decode(truncated_tokens)

        return truncated_text
    except Exception as e:
        tb = traceback.format_exc()
        logger.error(
            f"An error occurred with truncate_context_by_tokens : {str(e)} {tb}")
        return context





