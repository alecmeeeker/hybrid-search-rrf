"""
Database connection management for hybrid-search-rrf.
"""

import os
import logging
from contextlib import contextmanager
from typing import Generator

import psycopg
from psycopg.rows import dict_row

logger = logging.getLogger(__name__)

DEFAULT_DSN = "dbname=hybrid_search user=postgres host=localhost port=5433"


@contextmanager
def get_connection(dsn: str = None) -> Generator[psycopg.Connection, None, None]:
    """Get a database connection as a context manager."""
    dsn = dsn or os.environ.get("DB_DSN", DEFAULT_DSN)
    conn = None
    try:
        conn = psycopg.connect(dsn, row_factory=dict_row)
        yield conn
    finally:
        if conn is not None:
            conn.close()
