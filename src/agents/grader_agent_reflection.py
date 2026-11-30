# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)


import logging
import traceback

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig

from src.graph.state import AgenticRAGState

load_dotenv()
from typing import Literal
from src.prompt.prompts import get_document_grade_prompt
from pydantic import BaseModel, Field
from src.agents.agent_output_validation import validate_llm_output

logger = logging.getLogger(__name__)

class DocumentGrader(BaseModel):
    """Grade documents/passages using a relevance score from 0 to 5."""
    relevance_score: int = Field(
        description="Relevance score from 0 to 5, where 0 means not relevant and 5 means very highly relevant"
    )
    research_gap: int = Field(
        description="Describe what information is missing or needs clarification ."
    )

def evaluate_document_relevance(state: AgenticRAGState, config: RunnableConfig) -> Literal[
    "generate_answer", "regenerate_query", "patent_agent", "out_of_scope"]:
    """
    AI agent that assigns a relevance score (0–5) to documents or passages based on their relevance to user query.
    :param state:  Current graph state containing the User's question.
    :param config: Configuration for the runnable, including LLM provider settings.
    :return:   String literal indicating the next node to visit ("generate_answer" or "regenerate_query")
    """
    try:
        logger.info("evaluate_document_relevance Agent started execution")
        question = state['question']
        context = state["messages"][-1].content
        llm = config["configurable"]['llm_client']
        document_grade_prompt = get_document_grade_prompt()
        prompt = document_grade_prompt.format(question=question, context=context)
        response = llm.with_config(temperature=0.0).with_structured_output(DocumentGrader).invoke(
            [{"role": "user", "content": prompt}])
        validated_response = validate_llm_output(response, DocumentGrader)

        #check if the tool call is about any specific patent
        try:
            last_message = state["messages"][-1]
            tool_name = last_message.name
            if tool_name == 'get_patent_by_number' or tool_name == 'get_patents_for_multi_numbers':
                return "patent_agent"

        except ValueError as ex:
            logger.error(
                f"An error occurred in Grader-Agent in getting the tool name and routing to 'patent_agent' node, with the user {config["configurable"]['user_id']}  ::: {str(ex)} ")


        max_search_loops = state['max_search_loops']
        if state["search_loop_count"] > max_search_loops:
            return "generate_answer"

        if validated_response.relevance_score >= 3 and state["search_loop_count"] <= max_search_loops:
            return "generate_answer"
        else:
            state['research_gap'] = validated_response.research_gap
            return "regenerate_query"

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(
            f"An error occurred in  Grader-Agent with the user {config["configurable"]['user_id']}  :: {str(e)} {tb}")
        print(
            f"An error occurred with Grader-Agent: {str(e)} {tb}")
        return "out_of_scope"
