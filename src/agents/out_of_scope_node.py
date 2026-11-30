# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import logging

from langchain_core.messages import AIMessage
from src.graph.state import AgenticRAGState

logger = logging.getLogger(__name__)

def out_of_scope(state: AgenticRAGState):
    """Handle out-of-scope user request with a helpful message.

        This agent responds to queries that are outside the patents or scientific research

        :param state: Current agent state
        :returns: Dictionary with messages containing the out-of-scope response
        """
    logger.info("NODE: out_of_scope")

    question = state['question']

    # Generate helpful response message
    response_text = (
        "I apologize, but I can only help you with questions about patents and academic research papers "
        f"Your question: '{question}'\n\n"
        "This appears to be outside my domain of expertise. For questions like this, you might want to try:\n"
        "- General-purpose AI assistants like CHATGPT or Google-Gemini.!\n"
        "If you have a question about within patent domain, I'd be happy to help!"
    )
    logger.info("Responding with out-of-scope message")

    return {"question": state["original_query"],
                "rag_response":
                    {
                        "answer": response_text,
                        "sources": []
                    },
                "doc_search_results": ""
                }

