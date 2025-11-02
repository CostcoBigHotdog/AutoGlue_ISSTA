import logging
from typing import List, Dict, Any
import os
import json
import pandas as pd

from langchain_core.tools import tool

import shared_states


@tool("get_relevant_gherkin_steps", description="get the Gherkin steps from the same feature and scenario.")
def get_relevant_gherkin_steps() -> List[Dict[str, Any]]:
    # get ground truth (feature, scenario, step, step_definition_id)
    # logging.info("Getting relevant Gherkin steps based on ground truth.")
    gt = shared_states.ground_truth.get()
    gt_feature = gt.get("feature")
    gt_scenario = gt.get("scenario")
    gt_step = gt.get("step")
    gt_step_definition_id = gt.get("step_definition_id")


    import pandas as pd
    csv_path = os.path.join(shared_states.ProjectInfo.meta_data_path, "scenarios.csv")
    steps_df = pd.read_csv(csv_path)

    # Only consider rows with valid step_definition_id (exclude -1 / missing glue code)
    steps_df = steps_df[steps_df["step_definition_id"] != -1]

    # same scenario
    same_scenario = steps_df[
        (steps_df["feature"] == gt_feature) &
        (steps_df["scenario"] == gt_scenario) &
        (steps_df["step"] != gt_step) &
        (steps_df["step_definition_id"] != gt_step_definition_id)
    ].copy()

    same_scenario.drop_duplicates(subset=["step"], inplace=True)
    same_scenario = same_scenario[["step", "step_definition_id"]].to_dict(orient="records")

    #  same feature
    same_feature = steps_df[
        (steps_df["feature"] == gt_feature) &
        (steps_df["scenario"] != gt_scenario) &
        (steps_df["step"] != gt_step) &
        (steps_df["step_definition_id"] != gt_step_definition_id)
    ].copy()

    same_feature.drop_duplicates(subset=["step"], inplace=True)
    same_feature = same_feature[["step", "step_definition_id"]].to_dict(orient="records")

    return {
        "same_scenario": same_scenario,
        "same_feature": same_feature,
    }



@tool("look_up_step_definition", description="look up step definition for a given Gherkin step, return the step definition code for a given Gherkin step if it exists.")
def look_up_step_definition(step: str, step_definition_id: int) -> List[Dict[str, Any]]:
    # logging.info(f"Looking up step definition for step: {step} with id: {step_definition_id}")
    gt = shared_states.ground_truth.get()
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





@tool("get project structure", description="Look up the project file tree and return project structure")
def look_up_project_file_tree() -> List[str]:
    pass
