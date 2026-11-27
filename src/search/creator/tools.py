"""
Database query tools for AI agents.

This module provides a set of tools that enable AI agents to interact with databases,
analyze schemas, inspect data types, execute SQL queries, and perform web searches.
"""

import json
import sqlite3
from contextlib import suppress
from enum import Enum
from pathlib import Path
from typing import Literal
from urllib.parse import quote

import pandas as pd
from duckduckgo_search import DDGS
from langchain_core.tools import BaseTool, tool
from risk_assessment.classification import Identifier
from risk_assessment.classification.identifiers import DictionaryIdentifier
from risk_assessment.classification.identifiers.date import DateTime
from risk_assessment.classification.identifiers.geography import City, Country, CountryCode, UnitedStateState
from risk_assessment.classification.identifiers.healthcare.icd import MedicalCode
from risk_assessment.classification.identifiers.national_identifier import SSN, NationalIdentity
from risk_assessment.classification.identifiers.person import Etnicity, Gender, Name, Religion


class SearchEngine(str, Enum):
    """Enumeration of supported search engines."""

    DUCKDUCKGO = "duckduckgo"
    GOOGLE = "google"
    SEMANTIC_SCHOLAR = "semantic_scholar"
    WIKIPEDIA = "wikipedia"


def _connect(path: str | Path) -> sqlite3.Connection:
    """Open a SQLite database read-only (writes raise ``OperationalError``)."""
    if Path(str(path)).exists():
        uri = f"file:{quote(str(Path(path).resolve()))}?mode=ro"
        return sqlite3.connect(uri, uri=True, check_same_thread=False)
    return sqlite3.connect(path, check_same_thread=False)


def _q(identifier: str) -> str:
    """Quote an SQL identifier so names with hyphens/spaces work and injection is impossible."""
    return '"' + str(identifier).replace('"', '""') + '"'


def _detect_data_source_type(path: str | Path) -> Literal["sqlite", "csv", "json", "jsonl"]:
    """
    Detect the type of data source based on file extension or connection string.

    Args:
        path: Path to file or connection string

    Returns:
        Type of data source: "sqlite", "csv", "json", or "jsonl"
    """
    path_str = str(path)

    # Check if it's a file path
    if Path(path_str).exists():
        suffix = Path(path_str).suffix.lower()
        if suffix == ".csv":
            return "csv"
        elif suffix == ".json":
            return "json"
        elif suffix == ".jsonl":
            return "jsonl"
        elif suffix in [".db", ".sqlite", ".sqlite3"]:
            return "sqlite"
        else:
            # Default to sqlite for unknown extensions
            return "sqlite"
    else:
        # If file doesn't exist, assume it's a database connection string
        return "sqlite"


def create_database_tools(path: str | Path) -> list[BaseTool]:
    """
    Create a set of tools for AI agents to query and analyze a data source.

    Args:
        path: Path to data file (CSV, JSON, JSONL, SQLite) or database connection string

    Returns:
        List of tool functions that can be used by LangChain/LangGraph agents
    """

    data_source_type = _detect_data_source_type(path)

    # Load data into pandas DataFrame for file-based sources
    data_dict: dict[str, pd.DataFrame] | None = None
    if data_source_type == "csv":
        df = pd.read_csv(path)
        # For CSV, treat it as a single table with the filename as table name
        table_name = Path(path).stem
        data_dict = {table_name: df}
    elif data_source_type == "json":
        df = pd.read_json(path)
        table_name = Path(path).stem
        data_dict = {table_name: df}
    elif data_source_type == "jsonl":
        df = pd.read_json(path, lines=True)
        table_name = Path(path).stem
        data_dict = {table_name: df}

    @tool
    def get_schema(table_name: str | None = None) -> str:
        """
        Get the database schema information.

        Args:
            table_name: Optional table name to get schema for specific table.
                       If None, returns schema for all tables.

        Returns:
            JSON string containing schema information including table names,
            column names, data types, and constraints.
        """
        try:
            if data_source_type == "sqlite":
                conn = _connect(path)
                cursor = conn.cursor()

                if table_name:
                    # Get schema for specific table
                    cursor.execute(f"PRAGMA table_info({_q(table_name)})")
                    columns = cursor.fetchall()
                    schema = {
                        "table": table_name,
                        "columns": [
                            {
                                "name": col[1],
                                "type": col[2],
                                "not_null": bool(col[3]),
                                "default_value": col[4],
                                "primary_key": bool(col[5]),
                            }
                            for col in columns
                        ],
                    }
                else:
                    # Get schema for all tables
                    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
                    tables = cursor.fetchall()
                    schema = {"tables": []}

                    for table in tables:
                        table_name = table[0]
                        cursor.execute(f"PRAGMA table_info({_q(table_name)})")
                        columns = cursor.fetchall()
                        schema["tables"].append(
                            {
                                "name": table_name,
                                "columns": [
                                    {
                                        "name": col[1],
                                        "type": col[2],
                                        "not_null": bool(col[3]),
                                        "default_value": col[4],
                                        "primary_key": bool(col[5]),
                                    }
                                    for col in columns
                                ],
                            }
                        )

                conn.close()
                return json.dumps(schema, indent=2)
            else:
                # For file-based sources (CSV, JSON, JSONL)
                if data_dict is None:
                    return json.dumps({"error": "Data not loaded"})

                if table_name:
                    if table_name not in data_dict:
                        return json.dumps({"error": f"Table '{table_name}' not found"})
                    df = data_dict[table_name]
                    schema = {
                        "table": table_name,
                        "columns": [
                            {
                                "name": col,
                                "type": str(df[col].dtype),
                                "not_null": bool(~df[col].isnull().any()),
                                "default_value": None,
                                "primary_key": False,
                            }
                            for col in df.columns
                        ],
                    }
                else:
                    # Get schema for all tables (in this case, just one)
                    schema = {"tables": []}
                    for tbl_name, df in data_dict.items():
                        schema["tables"].append(
                            {
                                "name": tbl_name,
                                "columns": [
                                    {
                                        "name": col,
                                        "type": str(df[col].dtype),
                                        "not_null": bool(~df[col].isnull().any()),
                                        "default_value": None,
                                        "primary_key": False,
                                    }
                                    for col in df.columns
                                ],
                            }
                        )
                return json.dumps(schema, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    @tool
    def list_tables() -> list[str]:
        """
        List all tables in the database.

        Returns:
            List of table names.
        """
        try:
            if data_source_type == "sqlite":
                conn = _connect(path)
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
                tables = [row[0] for row in cursor.fetchall()]
                conn.close()
                return tables
            else:
                # For file-based sources, return the single table name
                if data_dict is None:
                    return []
                return list(data_dict.keys())
        except Exception:
            return []

    @tool
    def get_column_types(table_name: str) -> str:
        """
        Get data types for all columns in a specific table.

        Args:
            table_name: Name of the table to inspect

        Returns:
            JSON string containing column names and their data types.
        """
        try:
            if data_source_type == "sqlite":
                conn = _connect(path)
                cursor = conn.cursor()
                cursor.execute(f"PRAGMA table_info({_q(table_name)})")
                columns = cursor.fetchall()

                column_types = {col[1]: col[2] for col in columns}

                conn.close()
                return json.dumps({"table": table_name, "column_types": column_types}, indent=2)
            else:
                # For file-based sources
                if data_dict is None:
                    return json.dumps({"error": "Data not loaded"})
                if table_name not in data_dict:
                    return json.dumps({"error": f"Table '{table_name}' not found"})
                df = data_dict[table_name]
                column_types = {col: str(df[col].dtype) for col in df.columns}
                return json.dumps({"table": table_name, "column_types": column_types}, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    @tool
    def preview_data(table_name: str, limit: int = 5) -> str:
        """
        Preview sample data from a table.

        Args:
            table_name: Name of the table to preview
            limit: Number of rows to return (default: 5)

        Returns:
            JSON string containing sample rows from the table.
        """
        try:
            if data_source_type == "sqlite":
                conn = _connect(path)
                cursor = conn.cursor()

                # Get column names
                cursor.execute(f"PRAGMA table_info({_q(table_name)})")
                columns = [col[1] for col in cursor.fetchall()]

                # Get sample data
                cursor.execute(f"SELECT * FROM {_q(table_name)} LIMIT {int(limit)}")
                rows = cursor.fetchall()

                data = {
                    "table": table_name,
                    "columns": columns,
                    "rows": [dict(zip(columns, row)) for row in rows],
                    "row_count": len(rows),
                }

                conn.close()
                return json.dumps(data, indent=2)
            else:
                # For file-based sources
                if data_dict is None:
                    return json.dumps({"error": "Data not loaded"})
                if table_name not in data_dict:
                    return json.dumps({"error": f"Table '{table_name}' not found"})
                df = data_dict[table_name]
                sample_df = df.head(limit)

                data = {
                    "table": table_name,
                    "columns": list(df.columns),
                    "rows": sample_df.to_dict(orient="records"),
                    "row_count": len(sample_df),
                }
                return json.dumps(data, indent=2, default=str)
        except Exception as e:
            return json.dumps({"error": str(e)})

    @tool
    def get_table_statistics(table_name: str) -> str:
        """
        Get statistical information about a table.

        Args:
            table_name: Name of the table to analyze

        Returns:
            JSON string containing statistics like row count, column count, etc.
        """
        try:
            if data_source_type == "sqlite":
                conn = _connect(path)
                cursor = conn.cursor()

                # Get row count
                cursor.execute(f"SELECT COUNT(*) FROM {_q(table_name)}")
                row_count = cursor.fetchone()[0]

                # Get column info
                cursor.execute(f"PRAGMA table_info({_q(table_name)})")
                columns = cursor.fetchall()
                column_count = len(columns)

                stats = {
                    "table": table_name,
                    "row_count": row_count,
                    "column_count": column_count,
                    "columns": [col[1] for col in columns],
                }

                conn.close()
                return json.dumps(stats, indent=2)
            else:
                # For file-based sources
                if data_dict is None:
                    return json.dumps({"error": "Data not loaded"})
                if table_name not in data_dict:
                    return json.dumps({"error": f"Table '{table_name}' not found"})
                df = data_dict[table_name]

                stats = {
                    "table": table_name,
                    "row_count": len(df),
                    "column_count": len(df.columns),
                    "columns": list(df.columns),
                }
                return json.dumps(stats, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    @tool
    def execute_query(sql_query: str, limit: int | None = 100) -> str:
        """
        Execute a SQL query against the database.

        Args:
            sql_query: SQL query to execute (SELECT statements only for safety)
            limit: Maximum number of rows to return (default: 100)

        Returns:
            JSON string containing query results or error message.
        """
        try:
            # Basic safety check - only allow SELECT queries
            stripped_query = sql_query.strip().rstrip(";").strip()
            if not stripped_query.upper().startswith("SELECT") or ";" in stripped_query:
                return json.dumps({"error": "Only a single SELECT statement is allowed for safety reasons"})

            if data_source_type == "sqlite":
                conn = _connect(path)
                cursor = conn.cursor()

                # Add LIMIT if not present
                if "LIMIT" not in sql_query.upper():
                    sql_query = f"{sql_query.rstrip(';')} LIMIT {limit}"

                cursor.execute(sql_query)
                rows = cursor.fetchall()

                # Get column names from cursor description
                columns = [desc[0] for desc in cursor.description] if cursor.description else []

                result = {
                    "query": sql_query,
                    "columns": columns,
                    "rows": [dict(zip(columns, row)) for row in rows],
                    "row_count": len(rows),
                }

                conn.close()
                return json.dumps(result, indent=2)
            else:
                # For file-based sources, use pandas query
                if data_dict is None:
                    return json.dumps({"error": "Data not loaded"})
                # SQL queries not yet implemented for file-based sources
                return json.dumps({"error": "SQL queries not supported for file-based sources. Use preview_data, get_column_distinct_values, or other tools instead.", "query": sql_query})
        except Exception as e:
            return json.dumps({"error": str(e), "query": sql_query})

    @tool
    def get_column_distinct_values(table_name: str, column_name: str, limit: int = 50) -> str:
        """
        Get distinct values for a specific column.

        Args:
            table_name: Name of the table
            column_name: Name of the column
            limit: Maximum number of distinct values to return (default: 50)

        Returns:
            JSON string containing distinct values and their counts.
        """
        try:
            if data_source_type == "sqlite":
                conn = _connect(path)
                cursor = conn.cursor()

                query = f"""
                    SELECT {_q(column_name)}, COUNT(*) as count
                    FROM {_q(table_name)}
                    GROUP BY {_q(column_name)}
                    ORDER BY count DESC
                    LIMIT {int(limit)}
                """

                cursor.execute(query)
                rows = cursor.fetchall()

                result = {
                    "table": table_name,
                    "column": column_name,
                    "distinct_values": [{"value": row[0], "count": row[1]} for row in rows],
                    "total_distinct": len(rows),
                }

                conn.close()
                return json.dumps(result, indent=2)
            else:
                # For file-based sources
                if data_dict is None:
                    return json.dumps({"error": "Data not loaded"})
                if table_name not in data_dict:
                    return json.dumps({"error": f"Table '{table_name}' not found"})
                df = data_dict[table_name]

                if column_name not in df.columns:
                    return json.dumps({"error": f"Column '{column_name}' not found in table '{table_name}'"})

                value_counts = df[column_name].value_counts().head(limit)

                result = {
                    "table": table_name,
                    "column": column_name,
                    "distinct_values": [{"value": str(val), "count": int(count)} for val, count in value_counts.items()],
                    "total_distinct": len(value_counts),
                }
                return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # Return database tools only (no search_web for safety during exploration)
    return [
        get_schema,
        list_tables,
        get_column_types,
        preview_data,
        get_table_statistics,
        execute_query,
        get_column_distinct_values,
    ]


def create_knowledge_tools() -> list[BaseTool]:
    """
    Create a set of knowledge enrichment tools for AI agents.

    These tools allow agents to search external sources for context and information.
    Separated from database tools to ensure database exploration remains focused
    and objective.

    Returns:
        List of knowledge enrichment tools (web search, etc.)
    """

    @tool
    def search_web(query: str, search_engine: str = "duckduckgo", max_results: int = 5) -> str:
        """
        Search the web using a specified search engine to find information.

        Args:
            query: The search query string
            search_engine: Search engine to use. Allowed values: "duckduckgo" (default),
                          "google", "semantic_scholar", "wikipedia"
            max_results: Maximum number of results to return (default: 5)

        Returns:
            JSON string containing search results with titles, URLs, and snippets.
        """
        try:
            # Validate search engine
            try:
                engine = SearchEngine(search_engine.lower())
            except ValueError:
                allowed = [e.value for e in SearchEngine]
                return json.dumps({"error": f"Invalid search engine '{search_engine}'. Allowed values: {allowed}", "query": query})

            results = []

            # Route to appropriate search engine
            if engine == SearchEngine.DUCKDUCKGO:
                ddgs = DDGS()
                search_results = ddgs.text(query, max_results=max_results)

                for result in search_results:
                    results.append({"title": result.get("title", ""), "url": result.get("href", ""), "snippet": result.get("body", "")})

            elif engine == SearchEngine.GOOGLE:
                # Use DuckDuckGo's Google-like search (no API key needed)
                ddgs = DDGS()
                search_results = ddgs.text(f"site:google.com {query}", max_results=max_results)

                for result in search_results:
                    results.append({"title": result.get("title", ""), "url": result.get("href", ""), "snippet": result.get("body", ""), "source": "google"})

            elif engine == SearchEngine.SEMANTIC_SCHOLAR:
                # Search Semantic Scholar for academic papers
                ddgs = DDGS()
                search_results = ddgs.text(f"site:semanticscholar.org {query}", max_results=max_results)

                for result in search_results:
                    results.append({"title": result.get("title", ""), "url": result.get("href", ""), "snippet": result.get("body", ""), "source": "semantic_scholar"})

            elif engine == SearchEngine.WIKIPEDIA:
                # Search Wikipedia
                ddgs = DDGS()
                search_results = ddgs.text(f"site:wikipedia.org {query}", max_results=max_results)

                for result in search_results:
                    results.append({"title": result.get("title", ""), "url": result.get("href", ""), "snippet": result.get("body", ""), "source": "wikipedia"})

            return json.dumps({"query": query, "search_engine": engine.value, "results": results, "count": len(results)}, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e), "query": query, "search_engine": search_engine})

    # Return knowledge enrichment tools
    return [
        search_web,
    ]


def create_semantic_tools(path: str | Path) -> list[BaseTool]:
    """
    Create a set of semantic type identification tools for AI agents.

    These tools analyze actual table data (not just schema) to identify semantic types
    of columns, such as: person names, dates, medical codes, identifiers, etc.

    Args:
        path: Path to data file or database connection string

    Returns:
        List of semantic analysis tools
    """

    data_source_type = _detect_data_source_type(path)

    # Load data for file-based sources
    if data_source_type == "csv":
        df = pd.read_csv(path)
        table_name = Path(path).stem
        data_dict = {table_name: df}
    elif data_source_type == "json":
        df = pd.read_json(path)
        table_name = Path(path).stem
        data_dict = {table_name: df}
    elif data_source_type == "jsonl":
        df = pd.read_json(path, lines=True)
        table_name = Path(path).stem
        data_dict = {table_name: df}
    else:
        data_dict = None

    class Numeric(Identifier):
        def is_of_this_type(self, text: str) -> bool:
            with suppress(Exception):
                v = float(text)
                if v is not None:
                    return True
            return False

    class Continent(DictionaryIdentifier):
        def __init__(self) -> None:
            super().__init__(
                "Continent",
                [
                    "Africa",
                    "Asia",
                    "Europe",
                    "North America",
                    "Oceania",
                    "South America",
                ],
                True,
            )

    identifiers: list[Identifier] = [
        DateTime(),
        # person
        Gender(),
        Religion(),
        SSN(),
        Etnicity(),
        NationalIdentity(),
        Name(),
        # medical
        MedicalCode(),
        # location
        City(),
        Country(),
        UnitedStateState(),
        CountryCode(),
        Continent(),
        # numeric
        Numeric(),
    ]

    @tool
    def identify_semantic_types(table_name: str, sample_size: int = 100) -> str:
        """
        Identify semantic types for all columns in a table by analyzing sample data.

        This tool samples rows from the specified table and classifies each column's
        semantic type (e.g., person_name, date, medical_code, identifier, etc.).
        Some columns may be marked as None if the semantic type cannot be determined.

        Args:
            table_name: Name of the table to analyze
            sample_size: Number of rows to sample for analysis (default: 100)

        Returns:
            JSON string containing semantic type classifications for each column.
            Format: {
                "table": "table_name",
                "sample_size": <number of rows actually sampled>,
                "columns": {
                    "column_name": "semantic_type" or null,
                    ...
                }
            }
        """
        try:
            if data_source_type == "sqlite":
                with _connect(path) as conn:
                    cursor = conn.cursor()

                    # Get table schema
                    cursor.execute(f"PRAGMA table_info({_q(table_name)})")
                    columns = cursor.fetchall()
                    column_names = [col[1] for col in columns]

                    # Sample data from table
                    query = f"SELECT * FROM {_q(table_name)} LIMIT {int(sample_size)}"
                    cursor.execute(query)
                    rows = cursor.fetchall()

                counters = {column_name: {} for column_name in column_names}

                for row in rows:
                    for idx, column_name in enumerate(column_names):
                        value = str(row[idx])
                        for identifier in identifiers:
                            if identifier.is_of_this_type(value):
                                counters[column_name][str(identifier)] = counters[column_name].get(str(identifier), 0) + 1
            else:
                # For file-based sources
                if data_dict is None:
                    return json.dumps({"error": "Data not loaded"})
                if table_name not in data_dict:
                    return json.dumps({"error": f"Table '{table_name}' not found"})

                df = data_dict[table_name]
                sample_df = df.head(sample_size)
                column_names = list(df.columns)

                counters = {column_name: {} for column_name in column_names}

                for _, row in sample_df.iterrows():
                    for column_name in column_names:
                        value = str(row[column_name])
                        for identifier in identifiers:
                            if identifier.is_of_this_type(value):
                                counters[column_name][str(identifier)] = counters[column_name].get(str(identifier), 0) + 1

                rows = sample_df.to_dict(orient="records")

            semantic_types = {}

            for column_name in column_names:
                column_counter = counters[column_name]
                if len(column_counter):
                    (best_type, _) = max(column_counter.items(), key=lambda t: t[1])
                    semantic_types[column_name] = best_type
                else:
                    semantic_types[column_name] = None

            result = {
                "table": table_name,
                "sample_size": len(rows),
                "columns": semantic_types,
                "column_count": len(column_names),
                "classified_count": sum(1 for v in semantic_types.values() if v is not None),
            }

            return json.dumps(result, indent=2)

        except Exception as e:
            return json.dumps({"error": str(e), "table": table_name})

    # Return semantic analysis tools
    return [
        identify_semantic_types,
    ]
