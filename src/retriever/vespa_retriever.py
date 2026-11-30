# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import re
import traceback
import os

from vespa.application import Vespa

from src.configs.retriever_config import VespaConfig
from langchain_core.documents import Document

from typing import List, Optional
import logging


from src.utils.retriever_util import vespa_passage_result_to_langchain_document, get_embedding_vector
logger = logging.getLogger(__name__)

class VespaPatentRetriever():
    """
    Vespa-based retriever for patent or passage search.
    """

    def __init__(self, config: VespaConfig):
        self.config = config

    def search(self, query: str):
        """
        Vespa search (passage or document search)
        :return:
        """
        match self.config.search_type.lower():
            case "passage":
                return self.passage_search(query=query)
            case "document":
                return None
            case _:
                logger.error(f"Unsupported search: {self.passage_search()}")
                raise ValueError(f"Unsupported search: {self.passage_search()}")

    def passage_search(self, query: str):
        """
        Apply Vespa passage search
        :param query: a search query as a free text
        :return: a list of Langchain Documents
        """
        os.environ['HTTP_PROXY'] = ''
        os.environ['HTTPS_PROXY'] = ''
        try:
            passage_retrieved_fields = self.config.passage_retrieved_fields
            passage_retrieved_fields = ", ".join(passage_retrieved_fields)

            query = re.sub('[^a-zA-Z]', ' ', query)
            vespa_app = Vespa(url=self.config.vespa_endpoint)
            match self.config.ranking_method.lower():
                case "lexical":
                    yql = {
                        "yql": "select " + passage_retrieved_fields + " from " + self.config.passage_schema_name + " where userQuery() ",
                        "query": query,
                        "hits": self.config.hits,
                        "ranking": {
                            "profile": self.config.ranking_method_profile
                        },
                        "type": "weakAnd"
                    }

                    results = vespa_app.query(body=yql)
                    logger.info("successfully run the lexical passage retrieval")
                    return results

                case "semantic":
                    query_vector = get_embedding_vector(txt=query,
                                                        embedding_model_endpoint=self.config.embedding_endpoint,
                                                        embedding_model=self.config.embedding_model)

                    yql = {
                        "yql": "select " + passage_retrieved_fields + " from " + self.config.passage_schema_name + " where   ([{'targetHits':500}]nearestNeighbor(PASSAGE_EMB,passage_vector_query));",
                        "query": query,
                        "hits": self.config.hits,
                        "ranking": {
                            "profile": self.config.ranking_method_profile
                        },
                        "ranking.features.query(passage_vector_query)": query_vector
                    }

                    results = vespa_app.query(body=yql)
                    logger.info("successfully run the semantic passage retrieval")
                    return results

                case "hybrid":
                    query_vector = get_embedding_vector(txt=query,
                                                        embedding_model_endpoint=self.config.embedding_endpoint,
                                                        embedding_model=self.config.embedding_model)

                    yql = {
                        "yql": "select " + passage_retrieved_fields + " from " + self.config.passage_schema_name + " where userQuery() and  ([{'targetHits':500}]nearestNeighbor(PASSAGE_EMB,passage_vector_query));",
                        "query": query,
                        "hits": self.config.hits,
                        "ranking": {
                            "profile": self.config.ranking_method_profile
                        },
                        "ranking.features.query(passage_vector_query)": query_vector
                    }

                    results = vespa_app.query(body=yql)
                    logger.info("successfully run the hybrid passage retrieval")
                    return results

                case _:
                    logger.error(f"Unsupported Vespa passage search method: {self.config.search_type}")
                    raise ValueError(f"Unsupported Vespa document search method: {self.config.search_type}")


        except Exception as e:
            tb = traceback.format_exc()
            logger.error(
                f"An error occurred during Vespa passage search: {str(e)} {tb}")
            return None

    def get_relevant_passages(self, query: str) -> Optional[List[Document]]:
        """
        Extract the top relevant_passage from vespa patent index
        :param query:
        :return:
        """
        #relevant_passages = self.search(query=query)
        relevant_passages = self.passage_search(query=query)
        return vespa_passage_result_to_langchain_document(relevant_passages)

    def document_search(self, query: str):
        """
        Apply Vespa passage search
        :param query: a search query as a free text
        :return: a list of Langchain Documents
        """
        os.environ['HTTP_PROXY'] = ''
        os.environ['HTTPS_PROXY'] = ''
        try:
            document_retrieved_fields = self.config.document_retrieved_fields
            document_retrieved_fields = ", ".join(document_retrieved_fields)

            query = re.sub('[^a-zA-Z]', ' ', query)
            yql = None
            vespa_app = Vespa(url=self.config.vespa_endpoint)
            match self.config.ranking_method.lower():
                case "lexical":
                    yql = {
                        "yql": "select " + document_retrieved_fields + " from " + self.config.doc_schema_name + " where userQuery() and RFM=1",
                        "query": query,
                        "hits": self.config.hits,
                        "ranking": {
                            "profile": self.config.ranking_method_profile
                        },
                        "type": "weakAnd"
                    }
                    results = vespa_app.query(body=yql)
                    return results

                case "semantic":
                    query_vector = get_embedding_vector(txt=query,
                                                        embedding_model_endpoint=self.config.embedding_endpoint,
                                                        embedding_model=self.config.embedding_model)

                    yql = {
                        "yql": "select " + document_retrieved_fields + " from " + self.config.doc_schema_name + " where   ([{'targetHits':200}]nearestNeighbor(ABEN_EMB,ab_vector_query)) and RFM=1;",
                        "query": query,
                        "hits": self.config.hits,
                        "ranking": {
                            "profile": self.config.ranking_method_profile
                        },
                        "ranking.features.query(ab_vector_query)": query_vector
                    }
                    results = vespa_app.query(body=yql)
                    return results

                case "hybrid":
                    query_vector = get_embedding_vector(txt=query,
                                                        embedding_model_endpoint=self.config.embedding_endpoint,
                                                        embedding_model=self.config.embedding_model)

                    yql = {
                        "yql": "select " + document_retrieved_fields + " from " + self.config.doc_schema_name + " where userQuery() and  ([{'targetHits':200}]nearestNeighbor(ABEN_EMB,ab_vector_query)) and RFM=1;",
                        "query": query,
                        "hits": self.config.hits,
                        "ranking": {
                            "profile": self.config.ranking_method_profile
                        },
                        "ranking.features.query(ab_vector_query)": query_vector
                    }
                    results = vespa_app.query(body=yql)
                    return results

                case _:
                    logger.error(f"Unsupported Vespa document search method: {self.config.search_type}")
                    raise ValueError(f"Unsupported Vespa document search method: {self.config.search_type}")


        except Exception as e:
            tb = traceback.format_exc()
            logger.error(
                f"An error occurred during Vespa document search: {str(e)} {tb}")
            return None


    def search_patent_doc_by_patent_number(self, patent_number: str):
        """
        Retrieve patent information related to a patent number
        :param patent_number: it is a PNK of patent
        :return:
        """
        os.environ['HTTP_PROXY'] = ''
        os.environ['HTTPS_PROXY'] = ''
        try:
            yql = {
                "yql": "select * from "+ self.config.doc_schema_name +" where PNK contains '" + patent_number + "'",
                "hits": 1
            }

            vespa_app = Vespa(url=self.config.vespa_endpoint)
            vespa_result = vespa_app.query(body=yql)

            data = vespa_result.json.get('root', {}).get('children', [])
            if not data:
                return None
            # Convert to formatted string
            formatted_strings = []

            for item in data:
                fields = item['fields']
                pnk = fields.get('PNK', '')
                title = fields.get('TIEN', '')
                abstract = fields.get('ABEN', '')
                detailed_desc = "\n".join(fields.get('DETDEN', []))
                claims = "\n".join(fields.get('CLMEN', []))
                assignees = fields.get('PA', '')
                publication_date = fields.get('PD', '')
                inventors = fields.get('IN', '')

            formatted_string = f"""
            INFORMATION of PATENT-NUMBER: {pnk}
            TITLE:\n [TI001] {title} 
            ABSTRACT:\n [AB001] {abstract} 
            DETAILED DESCRIPTION:\n {detailed_desc} 
            CLAIMS:\n {claims} 
            ASSIGNEES: {assignees}
            PUBLICATION-DATE: {publication_date}
            INVENTORS: {inventors}
            FAMILY-INFORMATION(Family Members): {self.search_patent_family_information(patent_number=pnk)}
            """

            formatted_strings.append(formatted_string)

            # Join all formatted strings into one
            final_output = "\n".join(formatted_strings)
            return final_output


        except Exception as e:
            tb = traceback.format_exc()
            logger.error(
                f"An error occurred with search_patent_doc_by_patent_number: {str(e)} {tb}")
            return None


    def search_patent_family_information(self, patent_number: str):
        """
        Retrieve Family patent information related to a patent number
        :param patent_number: a patent number (PNK)
        :return:
        """
        try:
            yql = {
                "yql": "select AN, SFN, EFN from "+self.config.doc_schema_name+" where PNK contains '" + patent_number + "'",
                "hits": 1
            }
            vespa_app = Vespa(url=self.config.vespa_endpoint)
            vespa_result = vespa_app.query(body=yql)

            data = vespa_result.json.get('root', {}).get('children', [])
            if not data:
                return None

            for item in data:
                fields = item['fields']
                EFN = fields.get('EFN', '')
                SFN = fields.get('SFN', '')
                AN = fields.get('AN', '')


            EFN_PNKS = self.search_PNKs_by_family_no(EFN, "EFN")
            SFN_PNKS = self.search_PNKs_by_family_no(SFN, "SFN")
            AN_PNKS = self.search_PNKs_by_family_no(AN, "AN")

            formatted_string = f"""
            FAMILY INFORMATION of PATENT-NUMBER: {patent_number}
                National Patent Families: {AN_PNKS}
                Simple Patent Families: {SFN_PNKS}
                Extended Patent Families: {EFN_PNKS}
            """

            return formatted_string

        except Exception as e:
            tb = traceback.format_exc()
            logger.error(
                f"An error occurred with search_patent_family_information: {str(e)} {tb}")
            return None

    def search_PNKs_by_family_no(self, family_number: str, family_field_name:str):
        """
        Retrieve Family patent information related to a patent number
        :param family_number:
        :param patent_number: a patent number (PNK)
        :return:
        """
        try:
            yql = {
                "yql": "select PNK from " + self.config.doc_schema_name + " where " + family_field_name + " contains '" + family_number + "'",
            }
            vespa_app = Vespa(url=self.config.vespa_endpoint)
            vespa_result = vespa_app.query(body=yql)

            data = vespa_result.json.get('root', {}).get('children', [])
            if not data:
                return None
            formatted_pnks = []
            for item in data:
                fields = item['fields']
                pnk = fields.get('PNK', '')
                formatted_pnks.append(pnk)

            return formatted_pnks

        except Exception as e:
            tb = traceback.format_exc()
            logger.error(
                f"An error occurred with search_PNKs_by_family_no: {str(e)} {tb}")
            return None


    def passage_search_with_filter(self, query: str, section:str):
        """
        Apply Vespa passage search with filter (AB, DETD, or CLMs)
        :param query: a search query as a free text
        :param section: field name (passage filter)
        :return: a list of Langchain Documents
        """
        os.environ['HTTP_PROXY'] = ''
        os.environ['HTTPS_PROXY'] = ''
        try:
            passage_retrieved_fields = self.config.passage_retrieved_fields
            passage_retrieved_fields = ", ".join(passage_retrieved_fields)

            query = re.sub('[^a-zA-Z]', ' ', query)
            vespa_app = Vespa(url=self.config.vespa_endpoint)
            match self.config.ranking_method.lower():
                case "lexical":
                    yql = {
                        "yql": f"select {passage_retrieved_fields}  from {self.config.passage_schema_name}  where userQuery() and SECTION contains '{section}'",
                        "query": query,
                        "hits": self.config.hits,
                        "ranking": {
                            "profile": self.config.ranking_method_profile
                        },
                        "type": "weakAnd"
                    }
                    results = vespa_app.query(body=yql)
                    return vespa_passage_result_to_langchain_document(results)

                case "semantic":
                    query_vector = get_embedding_vector(txt=query,
                                                        embedding_model_endpoint=self.config.embedding_endpoint,
                                                        embedding_model=self.config.embedding_model)

                    yql = {
                        "yql": "select " + passage_retrieved_fields + " from " + self.config.passage_schema_name + " where ([{'targetHits':500}]nearestNeighbor(PASSAGE_EMB,passage_vector_query)) and SECTION contains '"+section+"';",
                        "query": query,
                        "hits": self.config.hits,
                        "ranking": {
                            "profile": self.config.ranking_method_profile
                        },
                        "ranking.features.query(passage_vector_query)": query_vector
                    }

                    results = vespa_app.query(body=yql)
                    return vespa_passage_result_to_langchain_document(results)

                case "hybrid":
                    query_vector = get_embedding_vector(txt=query,
                                                        embedding_model_endpoint=self.config.embedding_endpoint,
                                                        embedding_model=self.config.embedding_model)

                    yql = {
                        "yql": "select " + passage_retrieved_fields + " from " + self.config.passage_schema_name + " where userQuery() and  ([{'targetHits':500}]nearestNeighbor(PASSAGE_EMB,passage_vector_query)) and SECTION contains '"+section+"';",
                        "query": query,
                        "hits": self.config.hits,
                        "ranking": {
                            "profile": self.config.ranking_method_profile
                        },
                        "ranking.features.query(passage_vector_query)": query_vector
                    }

                    results = vespa_app.query(body=yql)
                    return vespa_passage_result_to_langchain_document(results)

                case _:
                    logger.error(f"Unsupported Vespa passage search method: {self.config.search_type}")
                    raise ValueError(f"Unsupported Vespa document search method: {self.config.search_type}")


        except Exception as e:
            tb = traceback.format_exc()
            logger.error(
                f"An error occurred during Vespa passage search: {str(e)} {tb}")
            return None












