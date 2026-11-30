# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import traceback
import logging
from langchain_core.documents import Document
from vespa.io import VespaQueryResponse
from typing import List, Optional
import json

import requests


def vespa_passage_result_to_langchain_document(vespa_result: VespaQueryResponse) -> Optional[List[Document]]:
    """
    Convert the Vespa search results into Langchain Documents
    :param vespa_result:
    :return: List of Langchain Documents
    """
    try:
        data = vespa_result.json['root']['children']
        documents = [
            Document(
                page_content=item['fields']['PASSAGE'],
                metadata={
                    "source": item['fields']['PNK'],
                    "section": item['fields']['SECTION']
                }
            )
            for item in data
        ]
        return documents
    except Exception as e:
        tb = traceback.format_exc()
        logging.error(f"An error occurred during converting vespa search results to Langchain Document: {str(e)}\n{tb}")
        return None




def get_embedding_vector(txt: str, embedding_model_endpoint: str, embedding_model: str):
    """
    Encode text into vector embeddings
    :param txt: a free text like a sentence
    :param embedding_model_endpoint: the endpoint of the embedding service
    :param embedding_model: name of the embedding model
    :return:
    """
    try:
        sentence = [txt]
        payload = {"sentences": sentence,
                   "transformer_model": embedding_model,
                   "normalize": True
                   }
        resp = requests.post(url=embedding_model_endpoint, data=json.dumps(payload))
        if resp.status_code != 200:
            print('Post /query/ {}'.format(resp.status_code))
        response_json = resp.json()
        return response_json['embeddings'][0]
    except Exception as e:
        tb = traceback.format_exc()
        logging.error(
            f"An error occurred encode text into embedding vectors: {str(e)}\n{tb}")
        return None
