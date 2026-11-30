# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import logging
import traceback

from langchain.tools import tool, ToolRuntime
from pydantic import BaseModel
from typing import List

from src.utils.agent_util import truncate_context_by_tokens

logger = logging.getLogger(__name__)


@tool("get_patent_by_number",
      description=("This tool searches and returns patent data associated with "
                   "a given patent number (e.g., 'US8822018B2', 'EP8822018A1'). "
                   "The retrieved information may include the patent title, abstract, "
                   "detailed description, claims, and assignee information.")
      )
def get_patent_by_number(patent_number: str, runtime: ToolRuntime) -> str:
    """
    Retrieve patent information using a patent number.

    This tool searches and returns patent data associated with
    a given patent number (e.g., "US8822018B2", "EP8822018A1").
    The retrieved information may include the patent title, abstract,
    detailed description, claims, and assignee information.

    This tool should be used when a user requests information about a
    specific patent or provides a patent number and asks for details,
    summaries, or analysis related to that patent.
    :param patent_number: patent_number (str): A valid patent number "US8822018B2", "EP8822018A1".
    :return: (str) patent information corresponding to the provided patent number.
    """
    try:
        logger.info("A single Patent retriever tool started execution")
        config = runtime.config
        retriever_client = config["configurable"]['retriever_client']

        patent_doc = retriever_client.search_patent_doc_by_patent_number(patent_number=patent_number)

        if patent_doc is not None:
            logger.info("A single Patent retriever tool finished execution")
            return truncate_context_by_tokens(context=str(patent_doc))
        else:
            return "No data is returned for the patent Number " + patent_number

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f":An error occurred in the tool of retrieving patent information by patent_number: {str(e)}")
        return f"An error occurred in the tool of retrieving patent information by patent_number!{str(tb)}"


class PatentInput(BaseModel):
    patent_numbers: List[str]


@tool("get_patents_for_multi_numbers",
      description=("This tool retrieves multiple patents by a list of patent numbers "
                   " (e.g., ['US8822018B2', 'EP8822018A1']). "
                   "The retrieved information may include collection of patent title, abstract, "
                   "detailed description, claims, and assignee information."),
      args_schema=PatentInput
      )
def get_patents_for_multi_numbers(patent_numbers: List[str], runtime: ToolRuntime) -> str:
    """
    Retrieve multiple patents by their numbers.

    This tool searches and returns patent data associated with
    a given list of patent numbers (e.g., ["US8822018B2", "EP8822018A1"]).
    The retrieved information may include collection of the patent title, abstract,
    detailed description, claims, and assignee information.

    This tool should receive a list of patent numbers (python list)
    :param patent_numbers: a List of patent numbers : A valid list ["US8822018B2", "EP8822018A1"].
    :return: (str) collection of patent information corresponding to the provided list of patent numbers.
    """
    try:
        logger.info("A multi Patents retriever tool started execution")
        config = runtime.config
        retriever_client = config["configurable"]['retriever_client']

        collected_docs = []

        for patent_number in patent_numbers:
            patent_doc = retriever_client.search_patent_doc_by_patent_number(patent_number=patent_number)
            if patent_doc:
                collected_docs.append(f"=== Patent {patent_number} ===\n{patent_doc}")

        # Combine everything into one large string
        combined_result = "\n\n".join(collected_docs)
        logger.info("A multi Patents retriever tool finished execution")
        return truncate_context_by_tokens(context=combined_result)

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f":An error occurred in the tool of retrieving patent information by list of patent_numbers: {str(e)}")
        return f"An error occurred in the tool of retrieving patent information by list of patent_numbers!{str(tb)}"


@tool("get_patent_family_information",
      description=("This tool searches and returns patent family information associated with "
                   "a given patent number (e.g., 'US8822018B2', 'EP8822018A1'). "
                   "The retrieved information may include a list of simple patent families "
                   " and a list of extended patent families.")
      )
def get_patent_family_information(patent_number: str, runtime: ToolRuntime) -> str:
    """
    Retrieve patent families for a patent number.

    This tool searches for and returns patent family information associated
    with a given patent number (e.g., "US8822018B2").
   The retrieved information may include a list of simple patent families
   and a list of extended patent families.

    :param patent_number: patent number. Example: "US8822018B2"
    :return: (str) patent family information
    """
    try:
        config = runtime.config
        retriever_client = config["configurable"]['retriever_client']

        family_infos = retriever_client.search_patent_family_information(patent_number=patent_number)
        if family_infos is not None:
            return str(family_infos)
        else:
            return "No family information is returned for the patent Number " + patent_number

    except Exception as e:
        logger.error(f":An error occurred in the tool of retrieving family patent information by patent_number: {str(e)}")
        return f"An error occurred in the tool of retrieving family patent information by patent_number!{str(e)}"

