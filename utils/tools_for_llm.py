import logging
from typing import List, Dict, Any
import os
import json

from utils import LSP_client
from utils import LSP_command
from utils.LSP_manager import LSPManager
from utils import gherkin_step_searcher
from utils import project_symbol_searcher

from langchain_core.tools import tool

import shared_states



@tool
def get_relevant_gherkin_steps():
    """
    Get the relevant Gherkin steps from the same scenario and feature.
    """
    gt = shared_states.ground_truth.get()
    step_text = gt.get("step")
    if not step_text:
        logging.warning("Ground truth step_text is not set.")
        return []

    scenario_steps = gherkin_step_searcher.get_same_scenario_steps(step_text)
    feature_steps = gherkin_step_searcher.get_same_feature_steps(step_text)

    return {
        "scenario_steps": scenario_steps,
        "feature_steps": feature_steps
    }



@tool
def search_gherkin_steps_from_query(query: str):
    """
    Search similar Gherkin steps from project by a text query.
    """
    results = gherkin_step_searcher.search_steps_by_keyword(query)
    return results
    


@tool
def get_step_definition(step: str):
    """
    Return the step definition (glue code) for a given Gherkin step.
    This performs an exact match using the JSON dataset, not fuzzy search.
    It excludes the current ground truth step.
    """
    gt = shared_states.ground_truth.get()
    if gt.get("step") == step:
        return {"message": "Ground truth step is excluded."}

    scenarios_json_path = os.path.join(shared_states.ProjectInfo.meta_data_path, "scenarios.json")
    with open(scenarios_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    step_definition_id = None
    for item in data:
        if item.get("step") == step:
            step_definition_id = item.get("step_definition_id")
    if step_definition_id is not None:
        step_definition_json_path = os.path.join(shared_states.ProjectInfo.meta_data_path, "step_definitions.json")
        with open(step_definition_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            if item.get("id") == step_definition_id:
                return {
                    "file_path": item["file_info"]["path"],
                    "glue_code": item["glue_code"].strip()
                }
    return {f"No step definition found for: {step}"}



@tool
def search_symbol_definition(keyword: str):
    """
    Search the project symbol database by name and return matching code snippets.

    Args:
        keyword: Symbol(class or method) name.

    Returns:
        A list of matching symbols. Each item includes:
        - name: symbol name
        - kind: symbol type from LSP
        - container: parent scope or class name
        - file_path: absolute path of the source file
        - start_line, end_line: line range of the definition
        - code: extracted source code snippet
    """
    rows = project_symbol_searcher.search_symbol_sql(keyword)
    results = []
    for name, kind, container, file_path, start_line, end_line in rows:
        file_path = os.path.join(shared_states.ProjectInfo.project_root, file_path)
        code = project_symbol_searcher.extract_code_from_range_with_mask(abs_file_path=file_path, start_line=start_line, end_line=end_line)
        results.append({
            "name": name,
            "kind": kind,
            "container": container,
            "file_path": file_path,
            # "start_line": start_line,
            # "end_line": end_line,
            "code": code
        })
    return results
