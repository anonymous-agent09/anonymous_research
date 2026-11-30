# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)
import logging
import traceback

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from src.agents.agent_output_validation import validate_llm_output
from src.graph.state import AgenticRAGState, AnswerResult
from src.memory.agent_memory import add_update_user_history
from src.prompt.prompts import get_patent_prompt

logger = logging.getLogger(__name__)


def ask_patent_agent(state: AgenticRAGState, config: RunnableConfig):
    """
    AI agent for answering user questions related to a specific patent.
    :param state: Current graph state containing the User's question.
    :param config: Configuration for the runnable, including LLM provider settings.
    :return:
    """
    try:
        logger.info("ask_patent_agent Agent started execution")
        question = state['rephrased_question']
        context = state["messages"][-1].content
        llm = config["configurable"]['llm_client']

        patent_agent_prompt = get_patent_prompt()
        prompt = patent_agent_prompt.format(question=question, context=context)

        response = llm.with_config(temperature=0.3).with_structured_output(AnswerResult).invoke(
            [{"role": "user", "content": prompt}])
        validated_response = validate_llm_output(response, AnswerResult)

        # add Question and answer into RAG memory
        add_update_user_history(question, validated_response, config)
        logger.info("ask_patent_agent Agent finished execution")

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
            f"An error occurred in Patent-Agent with the user {config["configurable"]['user_id']}  :: {str(e)} {tb}")
        print(
            f"An error occurred with Patent-Agent: {str(e)} {tb}")
        return {
            "messages": [AIMessage(content="I apologize, unable to generate an response.")],
            "rag_response":
                {
                    "answer": "I apologize, unable to generate an response.",
                    "sources": []
                },
            "doc_search_results": ""
            }
