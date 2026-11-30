# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import json

import psycopg2
from langchain_core.runnables import RunnableConfig

import logging

from datetime import date

from src.graph.state import AnswerResult
from src.memory.postgres_utils import ConnParams, get_postgres_connection

logger = logging.getLogger(__name__)


def chat_history_to_string(history_json):
    """
    history_json = list[dict] loaded from jsonb
    """
    formatted = []

    for item in history_json:
        formatted.append(
            f"USER: {item['question']}\n"
            f"ASSISTANT: {item['answer']}"
        )

    return "\n\n".join(formatted)


def format_rag_chat(user_query: str, rag_response: AnswerResult):
    rag_answer = rag_response.answer
    formated_chat = f"""USER: {user_query} \nASSISTANT: {rag_answer}"""
    return formated_chat


def add_update_user_history(user_query: str, rag_response: AnswerResult, config: RunnableConfig):
    """
    Insert new record or append history if user_id exists.
    :param rag_response:
    :param config:
    :return:
    """
    try:
        logger.info("add or update user history in RAG memory")
        # new_chat_input = format_rag_chat(user_query, rag_response)
        conn = config["configurable"]["postgres_config"]['postgres_conn']
        user_id = config["configurable"]['user_id']
        thread_id = config["configurable"]['thread_id']
        table_name = config["configurable"]["postgres_config"]['postgres_history_table']

        # ---- Build JSON entry ----
        new_chat_input = {
            "question": user_query,
            "answer": rag_response.answer,
        }
        # JSON array containing one element
        new_history_json = json.dumps([new_chat_input])

        cursor = conn.cursor()
        today = date.today()
        query = f"""
                    INSERT INTO {table_name} (user_id, chat_date, history)
                    VALUES (%s, %s, %s::jsonb)
                    ON CONFLICT (user_id, chat_date)
                    DO UPDATE SET
                        history = COALESCE({table_name}.history, '[]'::jsonb)
                                  || EXCLUDED.history,
                        updated_at = CURRENT_TIMESTAMP;
                """
        # insert_statement = ("insert into " + table_name + " values(%s, %s, %s)")
        # Values to insert
        values = (user_id, today, new_history_json)
        cursor.execute(query, values)

        conn.commit()
        logger.info(user_id + ": history record was inserted/updated successfully into the database.")
    except (Exception, psycopg2.Error) as error:
        logger.error("Failed to insert record into the table 'add_update_user_history'", str(error))
        return None


def get_chat_history(config: RunnableConfig, formatted: bool = True):
    """
    Retrieve chat history for a specific user_id.
    :param formatted:
    :param config:
    :return: (str) Chat history string if exists, otherwise None
    """
    try:
        logger.info("Retrieve all chat history for a user from the RAG memory")
        conn = config["configurable"]["postgres_config"]['postgres_conn']
        user_id = config["configurable"]['user_id']
        table_name = config["configurable"]["postgres_config"]['postgres_history_table']

        cursor = conn.cursor()
        today = date.today()
        query = f"""
                SELECT history
                FROM {table_name}
                WHERE user_id = %s AND chat_date = %s
            """
        cursor.execute(query, (user_id, today))
        result = cursor.fetchone()
        if result:
            if formatted:
                return chat_history_to_string(result[0])
            return result[0]
        return None

    except (Exception, psycopg2.Error) as error:
        print("Failed to get the chat history data from the table", str(error))
        logger.error("Failed to get the chat history data from the table", str(error))
        return ""
    finally:
        if cursor:
            cursor.close()


def get_last_n_chat_history_formatted(history_json: list, last_n: int) -> str:
    """
    Return the last n user chats formatted as:
    USER: question
    ASSISTANT: ai answer
    """
    if not history_json:
        return ""
    try:
        if last_n > len(history_json):
            last_n = len(history_json)

        # Get last two questions safely
        last_n_history = history_json[-last_n:]
        # Format output
        formatted = [
            f"USER: {item.get('question', '')}\nASSISTANT: {item.get('answer', '')}"
            for item in last_n_history
            if item.get("question")
        ]
        return "\n".join(formatted)

    except (Exception, psycopg2.Error) as error:
        print("Failed to get the last chat history data from the table", error)
        logger.error("Failed to get the last chat history data from the table", str(error))
        return ""


def delete_chat_history_before_today(config: RunnableConfig):
    """
    Delete all chat history where chat_date is before today for a specific user.
    :param config:
    :return: nothing
    """
    try:
        logger.info("Remove the old chat history for the current user")
        conn = config["configurable"]["postgres_config"]['postgres_conn']
        table_name = config["configurable"]["postgres_config"]['postgres_history_table']
        user_ID = config["configurable"]["user_id"]
        cursor = conn.cursor()
        query = f"""
                DELETE FROM {table_name}
                WHERE chat_date < CURRENT_DATE and user_id = '{user_ID}';
            """

        cursor.execute(query)

        deleted_rows = cursor.rowcount
        conn.commit()

        logger.info(f"{deleted_rows} old chat history deleted successfully.")

    except (Exception, psycopg2.Error) as error:
        conn.rollback()
        logger.error("Error deleting old records 'delete_chat_history_before_today':", str(error))


def delete_all_chat_history_for_user(conn_params: ConnParams, user_ID: str, table_name:str):
    """
    Delete all chat history for a specific user.
    :param config:
    :return: nothing
    """
    try:
        logger.info(f"Remove the all chat history for the current user {user_ID}")
        conn = get_postgres_connection(conn_params)

        cursor = conn.cursor()
        query = f"""
                DELETE FROM {table_name}
                WHERE user_id = '{user_ID}';
            """

        cursor.execute(query)

        deleted_rows = cursor.rowcount
        conn.commit()

        logger.info(f"{deleted_rows} old chat history deleted successfully for {user_ID}.")

    except (Exception, psycopg2.Error) as error:
        conn.rollback()
        logger.error(f"Error deleting the chat history records fir {user_ID} 'delete_all_chat_history_for_user':", str(error))
