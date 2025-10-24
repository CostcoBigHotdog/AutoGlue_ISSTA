import sqlite3
from typing import List, Dict, Any
import logging

import shared_states
from utils.gherkin_step_searcher import connect_db


def extract_code_from_range(file_path: str, start_line: int, end_line: int, context_lines: int = 0):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        start_idx = max(0, start_line - context_lines)
        end_idx = min(len(lines), end_line + 1 + context_lines)

        snippet_lines = lines[start_idx:end_idx]
        snippet = "".join(snippet_lines)
        return snippet
    except Exception as e:
        logging.error(f"Failed to extract code snippet from {file_path}: {e}")
        return None


def search_symbol_sql(keyword: str):
    """Search symbols from SQLite database by name."""
    conn = connect_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT name, kind, container, file_path, start_line, end_line
        FROM symbols
        WHERE name LIKE ?
        ORDER BY name
    """, (f"%{keyword}%",))
    rows = cur.fetchall()
    conn.close()
    return rows