# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import logging
import traceback

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig

from src.graph.state import AgenticRAGState, SearchQuery
from src.memory.agent_memory import get_chat_history, get_last_n_chat_history_formatted
from src.prompt.prompts import get_query_generator_prompt, get_rephrase_user_query_prompt
from pydantic import BaseModel, Field, ValidationError
from src.agents.agent_output_validation import validate_llm_output
from src.utils.agent_util import truncate_context_by_tokens

logger = logging.getLogger(__name__)


def regenerate_query(state: AgenticRAGState, config: RunnableConfig):
    """AI agent that generates a search query based on the User's question.
    Args:
        state: Current graph state containing the User's question.
        config: Configuration for the runnable, including LLM provider settings.

    Returns:
        Dictionary with state update, including search_query key containing the generated query
    """

    try:
        logger.info("'regenerate_query' agent started the execution")
        question = state['question']
        llm = config["configurable"]['llm_client']
        query_generator_prompt = get_query_generator_prompt()
        prompt = query_generator_prompt.format(question=question, research_gap=state['research_gap'])
        response = llm.with_structured_output(SearchQuery).invoke([{"role": "user", "content": prompt}])
        validated_response = validate_llm_output(response, SearchQuery)
        logger.info("'regenerate_query' agent finished the execution")

        return {"question": validated_response.query,
                "search_loop_count": state.get("search_loop_count") + 1,
                "messages": [HumanMessage(content=validated_response.query)]
                }

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(
            f"An error occurred in query-Agent with the user {config["configurable"]['user_id']}  : {str(e)} {tb}")
        return {
            "messages": [AIMessage(content="I apologize, unable to generate a query.")]
        }


def rephrase_user_query(state: AgenticRAGState, config: RunnableConfig):
    """AI agent that reformulates user queries,
        transforming follow-up questions into complete, standalone questions.
    Args:
        state: Current graph state containing the User's question.
        config: Configuration for the runnable, including LLM provider settings.

    Returns:
        Dictionary with state update, including search_query key containing the generated query
    """

    try:
        logger.info("'rephrase_user_query' agent started the execution")
        question = state['question']
        llm = config["configurable"]['llm_client']
        rephrase_user_query_prompt = get_rephrase_user_query_prompt()

        # Get the chat history from The RAG memory
        chat_history = get_chat_history(config=config, formatted=False)
        last_n_chat_history = get_last_n_chat_history_formatted(history_json=chat_history, last_n=3)
        last_n_chat_history = truncate_context_by_tokens(context=last_n_chat_history, remove_from="start")

        prompt = rephrase_user_query_prompt.format(question=question, chat_history=last_n_chat_history)
        response = llm.with_structured_output(SearchQuery).invoke([{"role": "user", "content": prompt}])
        validated_response = validate_llm_output(response, SearchQuery)
        logger.info("'rephrase_user_query' agent finished the execution")

        return {"question": validated_response.query,
                "rephrased_question": validated_response.query,
                "messages": [HumanMessage(content=validated_response.query)]
                }

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(
            f"An error occurred in query-Agent with the user {config["configurable"]['user_id']}: {str(e)} {tb}")
        return {
            "question": state['question'],
            "rephrased_question": state['question']
            #"messages": [AIMessage(content="I apologize, unable to rephrase the user query.")]
        }
