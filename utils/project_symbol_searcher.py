import sqlite3
from typing import List, Dict, Any
import logging
import os

import shared_states
from shared_states import GroundTruthType


def connect_project_db():
    """Connect to SQLite database."""
    return sqlite3.connect(shared_states.ProjectInfo.project_symbol_database_path)


def extract_code_from_range_with_mask(gt: GroundTruthType, abs_file_path: str, start_line: int, end_line: int, context_lines: int = 0) -> str | None:
    """
    Extract a code snippet from the given file and line range, optionally 
    including surrounding context lines. Skip lines that match the current
    Ground Truth region.
    """
    try:
        if gt is None:
            logging.error("Ground Truth is None, cannot extract code snippet with mask.")
            return None
        gt_file_path = os.path.join(shared_states.ProjectInfo.project_root, gt.get("file_path"))
        with open(abs_file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        start_idx = max(0, start_line - context_lines)
        end_idx = min(len(lines), end_line + 1 + context_lines)

        snippet_lines = []
        for i in range(start_idx, end_idx):
            # Skip lines in the Ground Truth region of the same file
            if (
                abs_file_path == gt_file_path
                and gt.get("start_line") <= i <= gt.get("end_line")
            ):
                continue
            snippet_lines.append(lines[i])

        return "".join(snippet_lines)

    except Exception as e:
        logging.error(f"Failed to extract code snippet from {abs_file_path}: {e}")
        return None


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