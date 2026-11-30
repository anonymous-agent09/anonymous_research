# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import psycopg2
from psycopg2.extensions import connection as PGConnection
import logging
from typing import Dict, Union

from src.graph.state import AgenticRAGState

logger = logging.getLogger(__name__)

ConnParams = Dict[str, Union[str, int]]


def get_postgres_connection(conn_params: ConnParams) -> PGConnection:
    """
    Establish and return a PostgreSQL connection.

    Returns:
        psycopg2.extensions.connection: A live PostgreSQL connection.
    """
    try:
        conn = psycopg2.connect(**conn_params)
        return conn
    except psycopg2.Error as e:
        logger.error(f"Failed to connect to PostgreSQL: {e}")
        print(f"Failed to connect to PostgreSQL: {e}")
        raise


