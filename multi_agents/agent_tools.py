import logging
from typing import List, Dict, Any
import os
import json
import pandas as pd
from dotenv import load_dotenv
import sqlite3

from langchain.tools import tool, ToolRuntime
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from chromadb import PersistentClient

import shared_states
from shared_states import GroundTruthType
from shared_states import steps_vectorstore, glue_code_vectorstore
from utils.project_symbol_searcher import extract_code_from_range_with_mask



@tool(
    "get_gherkin_steps_in_same_scenarios_and_features",
    description="Get useful Gherkin context from the same scenario or feature."
)
def get_gherkin_steps_in_same_scenarios_and_features(
    runtime: ToolRuntime[GroundTruthType]
) -> Dict[str, Any]:
    gt = runtime.context
    gt_feature = gt.get("feature")
    gt_scenario = gt.get("scenario")     # None / "" → background
    gt_step = gt.get("step")
    gt_step_definition_id = gt.get("step_definition_id")

    csv_path = os.path.join(shared_states.ProjectInfo.meta_data_path, "scenarios.csv")
    steps_df = pd.read_csv(csv_path)

    # Only consider rows with valid glue code
    steps_df = steps_df[steps_df["step_definition_id"] != -1]

    # Normalize scenario column: treat None / "" / NaN as background
    steps_df["scenario"] = steps_df["scenario"].fillna("").astype(str)
    is_background_df = steps_df["scenario"].str.strip() == ""

    # ------ background steps (same feature, no scenario) ------
    background_steps = (
        steps_df[
            (steps_df["feature"] == gt_feature) &
            (is_background_df) &
            (steps_df["step"] != gt_step)
        ]
        [["step", "step_definition_id"]]
        .drop_duplicates(subset=["step"])
        .to_dict(orient="records")
    )

    # ------ same feature (but different scenario) ------
    same_feature = (
        steps_df[
            (steps_df["feature"] == gt_feature) &
            (~is_background_df) &
            (steps_df["scenario"] != gt_scenario) &
            (steps_df["step"] != gt_step) &
            (steps_df["step_definition_id"] != gt_step_definition_id)
        ]
        [["step", "step_definition_id"]]
        .drop_duplicates(subset=["step"])
        .to_dict(orient="records")
    )

    # case 1: current step is a BACKGROUND step
    if gt_scenario is None or str(gt_scenario).strip() == "":
        context_msg = (
            f"This step belongs to the *Background* of feature `{gt_feature}`. "
            f"Background steps run before every scenario."
        )
        return {
            "context": context_msg,
            "background_steps": background_steps,
            "same_feature": same_feature,
        }

    # ------ same scenario (only if current step belongs to a scenario) ------
    same_scenario = (
        steps_df[
            (steps_df["feature"] == gt_feature) &
            (steps_df["scenario"] == gt_scenario) &
            (steps_df["step"] != gt_step) &
            (steps_df["step_definition_id"] != gt_step_definition_id)
        ]
        [["step", "step_definition_id"]]
        .drop_duplicates(subset=["step"])
        .to_dict(orient="records")
    )

    # case 2: normal SCENARIO step
    context_msg = (
        f"This step belongs to scenario `{gt_scenario}` of feature `{gt_feature}`."
    )
    return {
        "context": context_msg,
        "background_steps": background_steps,
        "same_scenario": same_scenario,
        "same_feature": same_feature,
    }




@tool("look_up_glue_code_for_a_given_gherkin_step", description="look up step definition for a given Gherkin step, return the step definition code for a given Gherkin step if it exists.")
def look_up_glue_code_for_a_given_gherkin_step(step: str, step_definition_id: int, runtime: ToolRuntime[GroundTruthType]) -> List[Dict[str, Any]]:
    # logging.info(f"Looking up step definition for step: {step} with id: {step_definition_id}")
    gt = runtime.context
    gt_feature = gt.get("feature")
    gt_scenario = gt.get("scenario")
    gt_step = gt.get("step")
    gt_step_definition_id = gt.get("step_definition_id")


    if step_definition_id == gt_step_definition_id and step == gt_step:
        return "You are trying to look the ground truth step definition, which is not existed in the project."

    csv_path = os.path.join(shared_states.ProjectInfo.meta_data_path, "step_definitions.csv")
    glue_codes = pd.read_csv(csv_path)

    matched = glue_codes[glue_codes["step_definition_id"] == step_definition_id]


    if matched.empty:
        return [{"glue_code": None, "message": "Step definition not found for the given Gherkin step."}]

    return [{"glue_code": code} for code in matched["glue_code"].tolist()]



@tool("semantic_search_gherkin_steps", description="Perform semantic search to find similar Gherkin steps in the project with a query.")
def semantic_search_gherkin_steps(query: str, runtime: ToolRuntime[GroundTruthType]):
    logging.info(f">>> Performing semantic step search for query: {query}")

    gt = runtime.context
    gt_step_definition_id = gt.get("step_definition_id")

    # Get more first, filter later
    retriever = steps_vectorstore.as_retriever(search_kwargs={"k": 200})
    results = retriever.invoke(query)

    unique_results = []
    seen_step_def_ids = set()  # dedupe based on step_definition_id

    for r in results:
        step_def_id = r.metadata.get("step_definition_id")

        if step_def_id == gt_step_definition_id:
            continue
        if step_def_id in seen_step_def_ids:
            continue

        seen_step_def_ids.add(step_def_id)
        unique_results.append(r)

        # stop when collected 5
        if len(unique_results) >= 5:
            break

    return unique_results



@tool("semantic_search_glue_codes", description="Perform semantic search to find similar glue codes in the project with a query.")
def semantic_search_glue_codes(query: str, runtime: ToolRuntime[GroundTruthType]):
    logging.info(f">>> Performing semantic glue codes search for query: {query}")

    gt = runtime.context
    gt_step_definition_id = gt.get("step_definition_id")

    # Get more first, filter later
    retriever = glue_code_vectorstore.as_retriever(search_kwargs={"k": 200})
    results = retriever.invoke(query)

    unique_results = []
    seen_step_def_ids = set()  # dedupe based on step_definition_id

    for r in results:
        step_def_id = r.metadata.get("step_definition_id")

        if step_def_id == gt_step_definition_id:
            continue
        if step_def_id in seen_step_def_ids:
            continue

        seen_step_def_ids.add(step_def_id)
        unique_results.append(r)

        # stop when collected 5
        if len(unique_results) >= 5:
            break

    return unique_results



@tool("get_project_structure", description="Return the directory tree of the project's workspace, listing subfolders and java files in a hierarchical tree format.")
def get_project_structure():
    project_workspace = shared_states.ProjectInfo.project_workspace
    
    def generate_tree(root, indent=""):
        """Recursively generate directory tree, only include .java files"""
        entries = sorted(os.listdir(root))
        entries = [e for e in entries if not e.startswith(".")]  # ignore hidden folders

        java_files = [e for e in entries if e.endswith(".java")]
        subdirs = [e for e in entries if os.path.isdir(os.path.join(root, e))]

        tree_lines = []

        # add java files
        for idx, file in enumerate(java_files):
            connector = "└── " if idx == len(java_files) - 1 and not subdirs else "├── "
            tree_lines.append(f"{indent}{connector}{file}")

        # recursively add subdirectories
        for idx, subdir in enumerate(subdirs):
            connector = "└── " if idx == len(subdirs) - 1 else "├── "
            tree_lines.append(f"{indent}{connector}{subdir}/")

            next_indent = indent + ("    " if idx == len(subdirs) else "│   ")
            tree_lines.extend(generate_tree(os.path.join(root, subdir), next_indent))

        return tree_lines

    return generate_tree(project_workspace)
    



# LSP SymbolKind mapping
SYMBOL_KIND_MAP = {
    1: "File",
    2: "Module",
    3: "Namespace",
    4: "Package",
    5: "Class",
    6: "Method",
    7: "Property",
    8: "Field",
    9: "Constructor",
    10: "Enum",
    11: "Interface",
    12: "Function",
    13: "Variable",
    14: "Constant",
    15: "String",
    16: "Number",
    17: "Boolean",
    18: "Array",
}


@tool("read_file_symbol_tree", description="Return the symbol tree for a given Java file in the project.")
def read_file_symbol_tree(rel_path: str):
    db_path = shared_states.ProjectInfo.file_symbol_path

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT raw_json FROM symbols WHERE file_path = ?", (rel_path,))
    row = cur.fetchone()
    conn.close()

    if not row:
        return {"error": f"No symbol tree found for: {rel_path}"}

    raw_symbols = json.loads(row[0])

    def convert_symbol(sym):
        node = {
            "name": sym.get("name"),
            "kind": SYMBOL_KIND_MAP.get(sym.get("kind"), sym.get("kind")),
        }

        detail = sym.get("detail", "")
        if detail:  # only keep detail when not empty
            node["detail"] = detail

        children = [convert_symbol(c) for c in sym.get("children", [])]
        if children:  # only keep children when not empty
            node["children"] = children

        return node

    symbols = [convert_symbol(sym) for sym in raw_symbols]

    return {
        "file": rel_path,
        "symbols": symbols
    }


@tool("look_up_symbol_definition", description="Given a symbol name and file path, return its code definition.")
def look_up_symbol_definition(symbol_name: str, file_path: str, runtime: ToolRuntime[GroundTruthType]) -> dict:
    file_symbol_db_path = shared_states.ProjectInfo.file_symbol_path
    project_workspace = shared_states.ProjectInfo.project_workspace
    abs_file_path = os.path.join(project_workspace, file_path)
    gt = runtime.context

    # --- Load file symbol tree (raw json) ---
    conn = sqlite3.connect(file_symbol_db_path)
    cur = conn.cursor()
    cur.execute("SELECT raw_json FROM symbols WHERE file_path = ?", (file_path,))
    row = cur.fetchone()
    conn.close()

    if not row:
        return {"error": f"File not indexed or not found: {file_path}"}

    raw_symbols = json.loads(row[0])

    # Recursive DFS search for matching symbol
    def find_symbol(sym_list):
        for sym in sym_list:
            name = sym.get("name", "")
            if symbol_name in name:  # partial match to support overload / params
                return sym

            child = sym.get("children")
            if child:
                found = find_symbol(child)
                if found:
                    return found
        return None

    target = find_symbol(raw_symbols)
    if not target:
        return {"error": f"Symbol '{symbol_name}' not found in symbol tree."}

    # --- Extract line range ---
    start = target["range"]["start"]["line"]
    end = target["range"]["end"]["line"]

    # --- Read code snippet using your existing function ---
    snippet = extract_code_from_range_with_mask(gt, abs_file_path, start, end, context_lines=0)

    return {
        "file": file_path,
        "symbol": symbol_name,
        "code": snippet or "Failed to extract snippet."
    }