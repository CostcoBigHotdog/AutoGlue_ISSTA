import sqlite3
from typing import List, Dict, Any
import logging
import os

import shared_states
from shared_states import BDDRuntimeContext


def connect_project_db():
    """Connect to SQLite database."""
    return sqlite3.connect(shared_states.ProjectInfo.project_symbol_database_path)


def extract_code_from_range_with_mask(runtime: BDDRuntimeContext, abs_file_path: str, start_line: int, end_line: int, context_lines: int = 0) -> str | None:
    """
    Extract code from a file within the given JDTLS range.
    JDTLS/LSP: range.end is exclusive.
    Optionally include surrounding context lines.
    Skip lines that belong to the Ground Truth region.
    """
    try:
        if runtime is None:
            logging.error("Ground Truth is None, cannot extract snippet.")
            return None

        gt_file_path = os.path.join(
            runtime.project_info.project_root,
            runtime.file_path
        )

        with open(abs_file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        start_idx = max(0, start_line - context_lines)
        end_idx = min(len(lines), end_line + context_lines)

        snippet_lines = []
        # skip lines that belong to the Ground Truth region
        for i in range(start_idx, end_idx):
            if (
                abs_file_path == gt_file_path
                and runtime.start_line <= i < runtime.end_line
            ):
                continue

            snippet_lines.append(lines[i])

        return "".join(snippet_lines)

    except Exception as e:
        logging.error(f"Failed to extract snippet from {abs_file_path}: {e}")
        return None



def extract_code_from_range(file_path: str, start_line: int, end_line: int, context_lines: int = 0):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        start_idx = max(0, start_line - context_lines)
        end_idx = min(len(lines), end_line + context_lines)

        return "".join(lines[start_idx:end_idx])

    except Exception as e:
        logging.error(f"Failed to extract code snippet from {file_path}: {e}")
        return None


# TODO: exclude Ground Truth
def search_symbol_sql(keyword: str):
    """Search symbols from SQLite database by name."""
    conn = connect_project_db()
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