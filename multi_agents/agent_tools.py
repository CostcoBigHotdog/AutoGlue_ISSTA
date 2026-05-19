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


from shared_states import BDDRuntimeContext
from utils.project_symbol_searcher import extract_code_from_range_with_mask


@tool
def view_feature_file(runtime: ToolRuntime[BDDRuntimeContext]):
    """Look up the feature file corresponding to the current Gherkin step in the project."""
    project_root = runtime.context.project_info.project_root
    gt = runtime.context
    gt_feature = gt.feature
    if not gt_feature:
        return {"error": "No 'feature' value found in context."}

    feature_keyword = f"Feature:"
    feature_name = gt_feature

    matched_results = []

    for root, _, files in os.walk(project_root):
        for file in files:
            if file.endswith(".feature"):
                abs_path = os.path.join(root, file)

                try:
                    with open(abs_path, "r", encoding="utf-8") as f:
                        content = f.read()

                        if feature_keyword in content and feature_name in content:
                            matched_results.append(
                                {
                                    "file_path": os.path.relpath(
                                        abs_path, project_root
                                    ),
                                    "content": content,
                                }
                            )

                except Exception:
                    continue

    if not matched_results:
        return {
            "message": f"No matching feature file found that contains 'Feature: {feature_name}'."
        }

    return matched_results


@tool
def get_gherkin_steps_in_same_scenarios_and_features(
    runtime: ToolRuntime[BDDRuntimeContext],
):
    """Get other Gherkin steps in the same scenario or feature as the current step."""
    gt = runtime.context
    gt_feature = gt.feature
    gt_scenario = gt.scenario
    gt_step = gt.step
    gt_step_definition_id = gt.step_definition_id

    csv_path = os.path.join(
        runtime.context.project_info.meta_data_path, "scenarios.csv"
    )
    steps_df = pd.read_csv(csv_path)

    steps_df = steps_df[steps_df["step_definition_id"] != -1]

    steps_df["scenario"] = steps_df["scenario"].fillna("").astype(str)
    is_background_df = steps_df["scenario"].str.strip() == ""

    background_steps = (
        steps_df[
            (steps_df["feature"] == gt_feature)
            & (is_background_df)
            & (steps_df["step"] != gt_step)
        ][["step", "step_definition_id"]]
        .drop_duplicates(subset=["step"])
        .to_dict(orient="records")
    )

    same_feature = (
        steps_df[
            (steps_df["feature"] == gt_feature)
            & (~is_background_df)
            & (steps_df["scenario"] != gt_scenario)
            & (steps_df["step"] != gt_step)
            & (steps_df["step_definition_id"] != gt_step_definition_id)
        ][["step", "step_definition_id"]]
        .drop_duplicates(subset=["step"])
        .to_dict(orient="records")
    )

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

    same_scenario = (
        steps_df[
            (steps_df["feature"] == gt_feature)
            & (steps_df["scenario"] == gt_scenario)
            & (steps_df["step"] != gt_step)
            & (steps_df["step_definition_id"] != gt_step_definition_id)
        ][["step", "step_definition_id"]]
        .drop_duplicates(subset=["step"])
        .to_dict(orient="records")
    )

    context_msg = (
        f"This step belongs to scenario `{gt_scenario}` of feature `{gt_feature}`."
    )
    return {
        "context": context_msg,
        "background_steps": background_steps,
        "same_scenario": same_scenario,
        "same_feature": same_feature,
    }


@tool
def view_step_definition_for_gherkin_step(
    step: str, runtime: ToolRuntime[BDDRuntimeContext]
):
    """Look up the step definition for a given Gherkin step in the project."""

    gt = runtime.context
    gt_step = gt.step
    if step == gt_step:
        return "You are trying to look up the target step itself, which has no glue code in this project."

    scenarios_csv = os.path.join(
        runtime.context.project_info.meta_data_path, "scenarios.csv"
    )
    step_defs_csv = os.path.join(
        runtime.context.project_info.meta_data_path, "step_definitions.csv"
    )

    scenarios_df = pd.read_csv(scenarios_csv)
    step_defs_df = pd.read_csv(step_defs_csv)

    matched = scenarios_df[scenarios_df["step"] == step]

    if matched.empty:
        return [{"glue_code": None, "message": "No matching step found in project"}]

    step_definition_id = matched.iloc[0]["step_definition_id"]

    if step_definition_id == -1:
        return [
            {
                "glue_code": None,
                "message": "This step has no glue code. Maybe it's not implemented yet.",
            }
        ]

    result = step_defs_df[step_defs_df["step_definition_id"] == step_definition_id]

    if result.empty:
        return [
            {
                "glue_code": None,
                "message": f"No glue code found for step_definition_id={step_definition_id}",
            }
        ]

    return [{"glue_code": code} for code in result["glue_code"].tolist()]


@tool
def look_up_glue_code_for_a_given_gherkin_step(
    step: str, step_definition_id: int, runtime: ToolRuntime[BDDRuntimeContext]
):
    """Look up the glue code for a given Gherkin step in the project."""

    gt = runtime.context
    gt_feature = gt.feature
    gt_scenario = gt.scenario
    gt_step = gt.step
    gt_step_definition_id = gt.step_definition_id

    if step_definition_id == gt_step_definition_id and step == gt_step:
        return "You are trying to look the ground truth step definition, which is not existed in the project."

    csv_path = os.path.join(
        runtime.context.project_info.meta_data_path, "step_definitions.csv"
    )
    glue_codes = pd.read_csv(csv_path)

    matched = glue_codes[glue_codes["step_definition_id"] == step_definition_id]

    if matched.empty:
        return [
            {
                "glue_code": None,
                "message": "Step definition not found for the given Gherkin step.",
            }
        ]

    return [{"glue_code": code} for code in matched["glue_code"].tolist()]


@tool
def semantic_search_gherkin_steps(query: str, runtime: ToolRuntime[BDDRuntimeContext]):
    """Perform embedding-based semantic search to find similar Gherkin steps. Return the steps along with their feature, scenario, and glue code."""
    logging.info(f">>> Performing semantic step search for query: {query}")

    gt = runtime.context
    gt_step_definition_id = gt.step_definition_id

    step_defs_csv = os.path.join(
        runtime.context.project_info.meta_data_path, "step_definitions.csv"
    )
    step_defs_df = pd.read_csv(step_defs_csv)

    retriever = runtime.context.project_info.steps_vectorstore.as_retriever(
        search_kwargs={"k": 200}
    )
    results = retriever.invoke(query)

    unique_results = []
    seen_step_def_ids = set()

    for r in results:
        step_def_id = r.metadata.get("step_definition_id")

        if step_def_id == gt_step_definition_id:
            continue

        if step_def_id in seen_step_def_ids:
            continue
        seen_step_def_ids.add(step_def_id)

        glue_code_row = step_defs_df[step_defs_df["step_definition_id"] == step_def_id]

        if not glue_code_row.empty:
            glue_code = glue_code_row.iloc[0]["glue_code"]
        else:
            glue_code = None

        unique_results.append(
            {
                "step": r.page_content,
                "feature": r.metadata.get("feature"),
                "scenario": r.metadata.get("scenario"),
                "step_definition": glue_code,
            }
        )

        if len(unique_results) >= 5:
            break

    return unique_results


@tool
def semantic_search_step_definitions(
    query: str, runtime: ToolRuntime[BDDRuntimeContext]
):
    """Perform embedding-based semantic search to find similar step definitions in the project with a query."""
    logging.info(f">>> Performing semantic step definitions search for query: {query}")

    gt = runtime.context
    gt_step_definition_id = gt.step_definition_id

    retriever = runtime.context.project_info.glue_code_vectorstore.as_retriever(
        search_kwargs={"k": 200}
    )
    results = retriever.invoke(query)

    unique_results = []
    seen_step_def_ids = set()

    for r in results:
        step_def_id = r.metadata.get("step_definition_id")

        if step_def_id == gt_step_definition_id:
            continue
        if step_def_id in seen_step_def_ids:
            continue

        seen_step_def_ids.add(step_def_id)
        unique_results.append(r)

        if len(unique_results) >= 5:
            break

    return unique_results


@tool
def get_project_structure(runtime: ToolRuntime[BDDRuntimeContext]):
    """Return a list of Java file paths in the project."""
    project_symbol_path = runtime.context.project_info.project_symbol_path

    df = pd.read_csv(project_symbol_path)

    if "file_path" not in df.columns:
        return {"error": "CSV does not contain file_path column"}

    java_files = (
        df["file_path"]
        .dropna()
        .astype(str)
        .apply(lambda p: p.replace("\\", "/").split("/")[-1])
        .loc[lambda s: s.str.endswith(".java")]
        .unique()
        .tolist()
    )

    return java_files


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


@tool
def read_file_symbol_tree(filename: str, runtime: ToolRuntime[BDDRuntimeContext]):
    """Read the symbol tree(s) for a given file name (no path). Return all matches whose path ends with this filename."""
    project_symbol_path = runtime.context.project_info.project_symbol_path

    if not project_symbol_path:
        return {
            "error": f"Project symbol dataset file not found: {project_symbol_path}"
        }

    df = pd.read_csv(project_symbol_path)

    df = df[df["file_path"].astype(str).str.endswith(filename)]

    if df.empty:
        return {"error": f"No symbol info found for filename ending with: {filename}"}

    def map_kind(x):
        try:
            x = int(x)
            return SYMBOL_KIND_MAP.get(x, x)
        except Exception:
            return x

    df["kind"] = df["kind"].apply(map_kind)

    results = []

    for file_path, group in df.groupby("file_path"):
        symbols = []

        for _, row in group.iterrows():
            symbol = {
                "name": row["name"],
                "kind": row["kind"],
            }

            container = row.get("container")
            if pd.notna(container) and container != "":
                symbol["container"] = container

            symbols.append(symbol)

        results.append({"file": file_path, "symbols": symbols})

    return results


@tool
def look_up_symbol_code(symbol_name: str, runtime: ToolRuntime[BDDRuntimeContext]):
    """Look up a specific symbol name in the entire project and return its code snippet."""
    project_symbol_path = runtime.context.project_info.project_symbol_path
    project_root = runtime.context.project_info.project_root
    gt = runtime.context

    if not os.path.exists(project_symbol_path):
        return [
            {"error": f"Project symbol dataset file not found: {project_symbol_path}"}
        ]
    df = pd.read_csv(project_symbol_path)

    matches = df[
        df["name"].str.contains(symbol_name, case=False, na=False, regex=False)
    ]

    if matches.empty:
        return [{"message": f"No occurrences found for symbol: {symbol_name}"}]

    matched_names = set(matches["name"])
    filtered = matches[~matches["container"].isin(matched_names)]

    final_df = filtered if not filtered.empty else matches

    results = []
    for _, row in final_df.iterrows():
        file_path = row["file_path"]
        abs_file_path = os.path.join(project_root, file_path)
        start = int(row["start_line"])
        end = int(row["end_line"])
        snippet = extract_code_from_range_with_mask(
            gt, abs_file_path, start, end, context_lines=0
        )
        results.append(
            {
                "symbol": row["name"],
                "file_path": file_path,
                "code": snippet or "Failed to extract code.",
            }
        )

        if len(results) >= 3:
            break

    return results
