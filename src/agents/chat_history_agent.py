# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import logging
import traceback

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from src.graph.state import AgenticRAGState
from src.memory.agent_memory import get_chat_history
from src.prompt.prompts import get_chat_history_prompt
from src.utils.agent_util import truncate_context_by_tokens

logger = logging.getLogger(__name__)


def ask_chat_history(state: AgenticRAGState, config: RunnableConfig):
    """
    AI agent that used for answering user questions from chat history.
    :param state: Current graph state containing the User's question.
    :param config: Configuration for the runnable, including LLM provider settings.
    :return:
    """
    try:
        logger.info("ask_chat_history Agent started execution")
        question = state['rephrased_question']
        llm = config["configurable"]['llm_client']

        chat_history_prompt = get_chat_history_prompt()
        chat_history_context = get_chat_history(config=config)
        chat_history_context = truncate_context_by_tokens(context=chat_history_context,
                                                          remove_from="start")
        prompt = chat_history_prompt.format(question=question,
                                            chat_history=chat_history_context)

        response = llm.with_config(temperature=0.3).invoke(
            [{"role": "user", "content": prompt}])
        answer = response.content
        logger.info("ask_chat_history Agent finished execution")
        return {"question": state["original_query"],
                "rag_response":
                    {
                        "answer": answer,
                        "sources": None
                    },
                "doc_search_results": None
                }

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(
            f"An error occurred in ask_chat_history-Agent with the user {config["configurable"]['user_id']}  :: {str(e)} {tb}")
        print(
            f"An error occurred with ask_chat_history-Agent: {str(e)} {tb}")
        return {
            "messages": [AIMessage(content="I apologize, unable to generate an response.")],
            "question": state["original_query"],
            "rag_response":
                {
                    "answer": "I apologize, unable to generate an response.",
                    "sources": []
                },
            "doc_search_results": ""
        }
