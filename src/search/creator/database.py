from typing import Any
from pathlib import Path
import sqlite3
import logging

logger = logging.getLogger(__name__)


class DatabaseConnection:
    def __init__(self, path: str | Path):
        self._path = path
        self._connection = sqlite3.connect(self._path, check_same_thread=False)

    def __del__(self):
        self._connection.close()

    def list_tables(self) -> list[str]:
        """
        List all tables in the database.

        Returns:
            List of table names

        Raises:
            sqlite3.Error: If database operation fails
        """
        try:
            cursor = self._connection.cursor()
            try:
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
                return [row[0] for row in cursor.fetchall()]
            finally:
                cursor.close()
        except sqlite3.Error as e:
            logger.error(f"Database error listing tables: {e}")
            raise

    def get_table_schema(self, table_name: str) -> str:
        """
        Get the CREATE TABLE statement for a table.

        Args:
            table_name: Name of the table

        Returns:
            SQL CREATE TABLE statement

        Raises:
            sqlite3.Error: If database operation fails
            ValueError: If table doesn't exist
        """
        if not table_name or not isinstance(table_name, str):
            raise ValueError("table_name must be a non-empty string")

        try:
            cursor = self._connection.cursor()
            try:
                # Use parameterized query for safety
                cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?;", (table_name,))
                result = cursor.fetchone()

                if result is None:
                    raise ValueError(f"Table '{table_name}' does not exist")

                return result[0]
            finally:
                cursor.close()
        except sqlite3.Error as e:
            logger.error(f"Database error getting schema for table '{table_name}': {e}")
            raise

    def get_table_statistics(self, table_name: str) -> dict[str, Any]:
        """
        Get statistics for a table.

        Args:
            table_name: Name of the table to get statistics for

        Returns:
            Dictionary containing table statistics (row count)

        Raises:
            sqlite3.Error: If database operation fails
            ValueError: If table_name is invalid
        """
        if not table_name or not isinstance(table_name, str):
            raise ValueError("table_name must be a non-empty string")

        # Validate table exists to prevent SQL injection
        valid_tables = self.list_tables()
        if table_name not in valid_tables:
            raise ValueError(f"Table '{table_name}' does not exist in database")

        try:
            cursor = self._connection.cursor()
            try:
                # Use parameterized query - note: table names can't be parameterized
                # but we've validated it exists above
                cursor.execute("SELECT COUNT(*) FROM ?;", (table_name,))
                result = cursor.fetchone()

                if result is None:
                    logger.warning(f"No result returned for table '{table_name}'")
                    return {"rows": 0}

                return {"rows": result[0]}
            finally:
                cursor.close()
        except sqlite3.Error as e:
            logger.error(f"Database error getting statistics for table '{table_name}': {e}")
            raise

    def get_table_data(self, table_name: str, limit: int = 100) -> list[tuple]:
        """
        Get sample data from a table.

        Args:
            table_name: Name of the table
            limit: Maximum number of rows to return (default: 100)

        Returns:
            List of tuples containing row data

        Raises:
            sqlite3.Error: If database operation fails
            ValueError: If parameters are invalid
        """
        if not table_name or not isinstance(table_name, str):
            raise ValueError("table_name must be a non-empty string")

        if not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")

        # Validate table exists
        valid_tables = self.list_tables()
        if table_name not in valid_tables:
            raise ValueError(f"Table '{table_name}' does not exist in database")

        try:
            cursor = self._connection.cursor()
            try:
                # Table name validated above, limit is parameterized
                cursor.execute("SELECT * FROM ? LIMIT ?;", (table_name, limit))
                return cursor.fetchall()
            finally:
                cursor.close()
        except sqlite3.Error as e:
            logger.error(f"Database error getting data from table '{table_name}': {e}")
            raise
