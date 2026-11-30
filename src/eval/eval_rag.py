# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import csv
import json
import requests
import time

def call_agentic_rag_api(api_request_payload: dict,
                         endpoint: str = "",
                         timeout: int = 60):
    """
    Call the Agentic RAG API endpoint with the provided payload.

    Args:
        api_request_payload (dict): Configuration and user request payload for the Agentic RAG service.
        endpoint (str): URL of the Agentic RAG API endpoint.
        timeout (int): Request timeout in seconds.

    Returns:
        dict: JSON response from the API.

    Raises:
        requests.exceptions.RequestException: If the API request fails.
    """

    try:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json"
        }

        response = requests.post(
            endpoint,
            json=api_request_payload,
            headers=headers,
            timeout=timeout
        )

        # Raise exception for HTTP errors
        response.raise_for_status()

        return response.json()

    except requests.exceptions.RequestException as e:
        print(f"Error calling Agentic RAG API: {e}")
        return None



def get_rag_response(question):
    api_request_payload = {
        "llm_config": {
            "provider": "openai",
            "model": "gpt-5.4-mini",
            "api_key": "",
            "temperature": 0.5,
            "max_tokens": 10000,
            "top_p": 1,
            "base_url": "",
            "timeout": 30,
            "max_retries": 3,
            "streaming": False
        },
        "vespa_config": {
            "vespa_endpoint": "",
            "passage_schema_name": "",
            "doc_schema_name": "",
            "ranking_method": "",
            "embedding_endpoint": "",
            "query_filter": {
                "additionalProp1": {}
            },
            "ranking_method_profile": "",
            "hits": 10,
            "search_type": "",
            "embedding_model": "",
            "passage_retrieved_fields": ["ID", "PNK", "PASSAGE", "SECTION"],
            "document_retrieved_fields": ["ID", "PNK", "TIEN", "ABEN", "DETDEN", "CLMEN", "PY", "PD"]
        },
        "memory_config": {
            "postgres_host": "",
            "port": 5432,
            "dbname": "",
            "user": "",
            "password": "",
            "postgres_history_table": ""
        },
        "user_request": {
            "question": question,
            "user_ID": "xxx",
            "max_search_loops": 3
        },
        "monitoring_config": {
            "langfuse_host": "",
            "secret_key": "",
            "public_key": ""
        }
    }

    rag_response = call_agentic_rag_api(api_request_payload)
    if rag_response:
        return rag_response

    return {
        "question": question,
        "answer": " ",
        "sources": [],
        "context": ""
    }

def process_eval_questions(input_csv, output_csv, get_rag_response):
    """
    Reads questions from input_csv, calls get_answer(question),
    and writes results to output_csv row by row.
    """

    with open(input_csv, "r", newline="", encoding="utf-8") as infile, \
         open(output_csv, "w", newline="", encoding="utf-8") as outfile:

        reader = csv.DictReader(infile)

        fieldnames = [
            "ID",
            "PNK",
            "question",
            "raw_answer",
            "rag_answer",
            "sources",
            "context"
        ]

        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            print(row["PNK"])
            question = row["question"]

            result = get_rag_response(question)
            time.sleep(5)

            sources = result.get("sources", [])

            # convert list to the required string format
            sources_str = json.dumps(sources)

            writer.writerow({
                "ID": row["ID"],
                "PNK": row["PNK"],
                "question": question,
                "raw_answer": row["answer"],
                "rag_answer": result.get("answer", "").replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n"),
                "sources": sources,
                "context": result.get("context", "").replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n")
            })


if __name__ == "__main__":
    process_eval_questions("data/csv/bm_qa.csv", "data/rag_output/bm_rag.csv", get_rag_response)