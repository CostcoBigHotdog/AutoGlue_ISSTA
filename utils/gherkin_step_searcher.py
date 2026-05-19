import sqlite3
from typing import List, Dict, Any

import shared_states


def connect_gherkin_db():
    """Connect to SQLite database."""
    return sqlite3.connect(shared_states.ProjectInfo.gherkin_step_dataset_path)


def get_same_scenario_steps(step_text: str) -> List[Dict[str, Any]]:
    """
    Get all steps in the same scenario as the given step text.
    Exclude the ground truth step_definition_id if provided.
    """
    conn = connect_gherkin_db()
    cur = conn.cursor()
    gt = shared_states.ground_truth.get()
    exclude_step_definition_id = gt.get("step_definition_id")

    cur.execute(
        """
        SELECT feature_id, scenario_id
        FROM steps
        WHERE step = ?
        LIMIT 1
    """,
        (step_text,),
    )
    row = cur.fetchone()
    if not row or row[1] is None:
        conn.close()
        return []

    feature_id, scenario_id = row

    if exclude_step_definition_id is not None:
        cur.execute(
            """
            SELECT step, keyword, step_definition_id, is_background
            FROM steps
            WHERE scenario_id = ?
            AND step_definition_id != ?
            ORDER BY id
        """,
            (scenario_id, exclude_step_definition_id),
        )
    else:
        cur.execute(
            """
            SELECT step, keyword, step_definition_id, is_background
            FROM steps
            WHERE scenario_id = ?
            ORDER BY id
        """,
            (scenario_id,),
        )

    results = [
        {"step": s, "keyword": k, "step_definition_id": sid, "is_background": bool(b)}
        for s, k, sid, b in cur.fetchall()
    ]

    conn.close()
    return results


def get_same_feature_steps(step_text: str) -> List[Dict[str, Any]]:
    """
    Get all steps in the same feature as the given step text,
    excluding steps in the same scenario and the ground truth id if provided.
    """
    conn = connect_gherkin_db()
    cur = conn.cursor()
    gt = shared_states.ground_truth.get()
    exclude_step_definition_id = gt.get("step_definition_id")

    cur.execute(
        """
        SELECT feature_id, scenario_id
        FROM steps
        WHERE step = ?
        LIMIT 1
    """,
        (step_text,),
    )
    row = cur.fetchone()
    if not row:
        conn.close()
        return []

    feature_id, scenario_id = row

    if exclude_step_definition_id is not None:
        cur.execute(
            """
            SELECT step, keyword, step_definition_id, is_background
            FROM steps
            WHERE feature_id = ?
            AND (scenario_id IS NULL OR scenario_id != ?)
            AND step_definition_id != ?
            ORDER BY id
        """,
            (feature_id, scenario_id, exclude_step_definition_id),
        )
    else:
        cur.execute(
            """
            SELECT step, keyword, step_definition_id, is_background
            FROM steps
            WHERE feature_id = ?
            AND (scenario_id IS NULL OR scenario_id != ?)
            ORDER BY id
        """,
            (feature_id, scenario_id),
        )

    results = [
        {"step": s, "keyword": k, "step_definition_id": sid, "is_background": bool(b)}
        for s, k, sid, b in cur.fetchall()
    ]

    conn.close()
    return results


def search_steps_by_keyword(keyword: str, limit: int = 20) -> List[Dict[str, Any]]:
    """
    Search steps globally by keyword, excluding the given step_definition_id if provided.
    """
    conn = connect_gherkin_db()
    cur = conn.cursor()
    gt = shared_states.ground_truth.get()
    exclude_step_definition_id = gt.get("step_definition_id")

    if exclude_step_definition_id is not None:
        cur.execute(
            """
            SELECT step, keyword, step_definition_id, feature_id, scenario_id
            FROM steps
            WHERE step LIKE ?
            AND step_definition_id != ?
            ORDER BY id
            LIMIT ?
        """,
            (f"%{keyword}%", exclude_step_definition_id, limit),
        )
    else:
        cur.execute(
            """
            SELECT step, keyword, step_definition_id, feature_id, scenario_id
            FROM steps
            WHERE step LIKE ?
            ORDER BY id
            LIMIT ?
        """,
            (f"%{keyword}%", limit),
        )

    results = [
        {
            "step": s,
            "keyword": k,
            "step_definition_id": sid,
            "feature_id": fid,
            "scenario_id": scid,
        }
        for s, k, sid, fid, scid in cur.fetchall()
    ]

    conn.close()
    return results
