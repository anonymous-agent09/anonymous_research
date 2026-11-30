# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)


import os
import json
import time
import traceback

from src.configs.llm_config import LLMConfig
from src.configs.retriever_config import VespaConfig
from src.eval.eval_util import convert_vespa_output_to_json_str
from src.llm.llm_client import LLMClientFactory
from src.retriever.retriever_client import RetrieverClientFactory

from dotenv import load_dotenv
load_dotenv()

def create_qa_from_patent_problem_solution_pair(context, llm_client):
    """
    Create a question-answer pair for problem-solution pair (context)
    :param context:
    :param llm_client:
    :return:
    """
    question_prompt_template = f"""You will be provided with a context containing a **problem–solution pair** extracted from a patent or scientific text.

        Your task is to generate:
        1. A **concise, research-oriented question** that is derived from the given problem.
        2. A **concise answer** that reflects the solution provided in the problem–solution pair.

        ### Requirements:
        - The **question** must:
            - Clearly reflect the problem described.
            - Be understandable to a researcher unfamiliar with the context.
            - Be specific and factually grounded in the provided problem.
            - Avoid generic or vague formulations such as:
                “What is the invention?”, “How does the invention work?”, 
                “What embodiment…?”, “What are the claims…?”, or 
                “What is the objective of the invention/embodiments?”, or 
                "... according to the embodiment.. ", or 
                "...according to the invention...", or 
                "...according to the figure...", or 
                "...according to the disclosure...".

        - The **answer** must:
            - Directly describe the solution corresponding to the problem.
            - Be based strictly on the provided solution text.
            - Be well described, accurate, and free from hallucinations.

        ### Instructions:
        - Read the Problem and the Solution carefully.
        - Do not add information beyond the given problem–solution pair.
        - Ensure the question–answer pair is self-contained and technically precise.

        ### Output Format:
        Return your response as a JSON object with the following structure:
        {{
          "question": "<question derived from the problem>",
          "answer": "<answer derived from the solution>"
        }}

        context: '''{context}'''
        OUTPUT:
        """

    system_prompt = "You are generating scientific questions"
    qa_pair = response = llm_client.invoke(
        [
            {"role": "system","content": system_prompt},
            {"role": "user", "content": question_prompt_template}
        ])

    return qa_pair.content


def extract_problem_solution_from_patent(context, llm_client):
    """
    Extract the problem-solution pair from a patent text
    :param context:
    :param llm_client:
    :return:
    """
    prob_sol_prompt_template = f"""You will be provided with a context containing the Title, Abstract, and Description of a patent document.

        Your task is to generate **one concise problem–solution pair** based solely on the provided text.

        ### Requirements:
          Each **problem** must:
            - Clearly describe the **technical problem** or challenge addressed by the patent.
            - Be directly related to the technical content described in the context.
            - Clearly describe the problem so that it is easy to understand by a researcher.
            - Be specific, factual, and research-oriented.
            - Be understandable to any researcher unfamiliar with the provided text.

          Each **solution** must:
            - Clearly describe the **technical solution** proposed in the patent to address the identified problem.
            - Be based strictly on the provided text (Title, Abstract, and Description).
            - Be concise, accurate, and free from assumptions or hallucinations.
            - With each solution, include the following details when available in the Description part:
                - An example that illustrates the solution.
                - A description of the method, device, apparatus, system, approach used.
                - Any known results, experiments, or performance outcomes.
                - The advantages and limitations of the solution.

       ### Instructions:
            - Read the TITLE, ABSTRACT, and DESCRIPTION carefully.
            - First, identify the **technical problem** addressed by the patent. (THIS IS A MUST.)
            - Then, extract and summarize the **solution** as described in the patent. (THIS IS A MUST.)
            - Add examples, describe the methods, and results (if any) to each solution.
            - Do not infer or assume information beyond the provided content.
            - Ensure the problem–solution pair is clear, technically focused, and self-contained.

        ### Output Format:
           Return your response as a JSON object with the following structure:
            {{
              "problem": "<the identified technical problem>",
              "solution": "<the corresponding technical solution with details>"
            }}

        context: '''{context}'''
        OUTPUT:
        """

    system_prompt = "You are generating a concise problem–solution pair from patent."
    response = llm_client.invoke(
        [
            {"role": "system","content": system_prompt},
            {"role": "user", "content": prob_sol_prompt_template}
        ])
    prob_solu = response.content
    return prob_solu


def write_to_file(qa_data_json, file_name):
    with open(file_name, "a", encoding="utf-8") as f:
        f.write(qa_data_json + "\n")


def create_qa_data(vespa_patent_data, llm_client, output_file_name):
    try:
        vespa_patent_data_str = convert_vespa_output_to_json_str(vespa_patent_data)
        data = json.loads(vespa_patent_data_str)
        data_size= len(data["data"])
        print(data_size)
        for counter in range(0, 99):
            if counter >= len(data["data"]):
                break

            patent = data["data"][counter]

            PN = patent["Patent No"]
            ti = patent["Title"]
            ab = patent["Abstract"]
            detd = ' '.join(patent["Description"])
            clms = ' '.join(patent["Claims"])

            patent = "TITLE: " + ti + ". \n ABSTRACT: " + ab + ".  \n DESCRIPTION: " + detd
            prob_sol = extract_problem_solution_from_patent(context=patent, llm_client=llm_client)
            prob_sol_json = json.loads(prob_sol)
            context = "Problem: " + prob_sol_json["problem"] + "\n Solution: " + prob_sol_json["solution"]
            qa = create_qa_from_patent_problem_solution_pair(context=context, llm_client=llm_client)
            #qa = json.loads(qa)

            result = {"PN": PN, "QA": qa, "context": context}

            qa_json = json.dumps(result, separators=(',', ':'), ensure_ascii=False)
            write_to_file(qa_json, file_name=output_file_name)
            print(PN + " is written into a file..")
            time.sleep(20)

    except Exception as error:
        tb = traceback.format_exc()
        print(f"An exception occurred: {error} {tb}")





if __name__ == "__main__":

    chatai_api_key = os.getenv('CHATAI_API_KEY')
    chatai_api_url = os.getenv('CHATAI_API_URL')
    chatai_model = "openai-gpt-oss-120b"
    chatai_config = LLMConfig(
        provider="saia-api",
        model=chatai_model,
        base_url=chatai_api_url,
        temperature=0.3,
        api_key=chatai_api_key,
    )
    llm_client = LLMClientFactory.create_llm_client(chatai_config)

    vespa_config = VespaConfig(
        vespa_endpoint=os.getenv('VESPA_ENDPOINT'),
        passage_schema_name="",
        doc_schema_name="",
        ranking_method="",
        hits=200,
        embedding_endpoint=os.getenv('EMBEDDING_ENDPOINT'),
        ranking_method_profile="",
        search_type="",
    )
    # create retriever client instance
    retriever_client = RetrieverClientFactory.create_retriever_client(
        config=vespa_config)
    patent_docs = retriever_client.document_search(query="Material Extrusion Fused Deposition Modeling Pellet-based extrusion")
    create_qa_data(patent_docs,llm_client=llm_client, output_file_name= "data/am_Material_Extrusionjson")







