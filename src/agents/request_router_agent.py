# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import logging
import traceback

from langchain_core.runnables import RunnableConfig

from src.agents.agent_output_validation import validate_llm_output
from src.graph.state import AgenticRAGState, RequestGrader
from src.memory.agent_memory import get_chat_history
from src.prompt.prompts import  get_request_routing_prompt

logger = logging.getLogger(__name__)


def route_request(state: AgenticRAGState, config: RunnableConfig):
    """
    AI agent that evaluates whether the user query is within scope of patents and academic research papers
    :param state:  Current agent state
    :param config:
    :return: Dictionary with request_routing_result
    """
    try:
        logger.info("route_request Agent started execution")
        question = state['question']
        llm = config["configurable"]['llm_client']

        chat_history_context = get_chat_history(config)
        request_router_prompt = get_request_routing_prompt()
        prompt = request_router_prompt.format(question=question,
                                              chat_history=chat_history_context)
        response = llm.with_config(temperature=0.0).with_structured_output(RequestGrader).invoke(
            [{"role": "user", "content": prompt}])
        validated_response = validate_llm_output(response, RequestGrader)
        logger.info("route_request Agent finished execution")

        return {"request_routing_result": validated_response}

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(
            f"An error occurred in 'rout_request_agent' with the user {config["configurable"]['user_id']}  :: {str(e)} {tb}")
        print(
            f"An error occurred with 'rout_request_agent': {str(e)} {tb}")
        response = RequestGrader(
            patent_score=1,
            reason=f"LLM validation failed, using conservative default: {str(e)}"
        )
        return {"request_routing_result": response}


def continue_after_routing(state: AgenticRAGState):
    """Determine whether to continue or reject based on request routing results.

       This function checks the route_request score against a threshold.
       If the score is above threshold, continue; otherwise route to out_of_scope.

       :param state: Current agent state with route_request results
       :param runtime: Runtime context containing guardrail threshold
       :returns: "continue" if score >= threshold, "out_of_scope" otherwise
       """
    try:
        logger.info("continue_after_routing NODE started execution")
        request_routing_result = state.get("request_routing_result")
        if not request_routing_result:
            logger.warning("No request_routing_result found, defaulting to continue")
            return "continue"

        patent_score = request_routing_result.patent_score
        history_score = request_routing_result.history_score

        if history_score >= 3 and patent_score < 3:
            return "ask_chat_history"

        logger.info(f"request_routing score: {patent_score}, threshold: >=2")
        return "continue" if patent_score >= 2 else "out_of_scope"

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(
            f"An error occurred in 'continue_after_routing' :: {str(e)} {tb}")
        print(
            f"An error occurred with 'continue_after_routing': {str(e)} {tb}")
        return "out_of_scope"



