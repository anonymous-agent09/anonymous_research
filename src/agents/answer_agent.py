# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import logging
import traceback
import os

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from src.agents.agent_output_validation import validate_llm_output
from src.graph.state import AgenticRAGState, AnswerResult
from src.memory.agent_memory import add_update_user_history, get_chat_history
from src.prompt.prompts import get_question_answer_prompt

logger = logging.getLogger(__name__)



def generate_answer(state: AgenticRAGState, config: RunnableConfig):
    """
    AI agent that generates answer based on provided context.
    :param state: Current graph state containing the User's question.
    :param config: Configuration for the runnable, including LLM provider settings.
    :return: Dictionary with state update, including the question answer.
    """
    try:
        logger.info("generate_answer Agent started execution")
        question = state['rephrased_question']
        llm = config["configurable"]['llm_client']
        context = state["messages"][-1].content
        question_answer_prompt = get_question_answer_prompt()
        prompt = question_answer_prompt.format(question=question, context=context)
        response = llm.with_structured_output(AnswerResult).invoke([{"role": "user", "content": prompt}])
        validated_response = validate_llm_output(response, AnswerResult)

        # add Question and answer into RAG memory
        add_update_user_history(question, validated_response, config)
        logger.info("generate_answer Agent finished execution")

        return {"question": state["original_query"],
                "rag_response":
                    {
                        "answer": validated_response.answer,
                        "sources": validated_response.source
                    },
                "doc_search_results": str(context)
                }

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(
            f"An error occurred in Answer-Agent with the user {config["configurable"]['user_id']}  :: {str(e)} {tb}")
        print(
            f"An error occurred with Answer-Agent: {str(e)} {tb}")
        return {
            "messages": [AIMessage(content="I apologize, unable to generate an response.")],
            "rag_response":
                {
                    "answer": "I apologize, unable to generate an response.",
                    "sources": []
                },
            "doc_search_results": ""
            }




