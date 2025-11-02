import logging
from typing import List, Dict, Any
import os
import json
import pandas as pd
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

import shared_states


# ========== Load environment ==========
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",     # embedding model
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)



@tool("get_relevant_gherkin_steps", description="get the Gherkin steps from the same feature and scenario.")
def get_relevant_gherkin_steps() -> List[Dict[str, Any]]:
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



@tool("semantic_search_similar_steps", description="Perform semantic search to find similar Gherkin steps in the project with a query.")
def semantic_search_similar_steps(query: str):
    vector_db_dir = shared_states.ProjectInfo.meta_data_path + "/steps_vector_db"
    gt = shared_states.ground_truth.get()
    gt_step_definition_id = gt.get("step_definition_id")

    # Load vector store
    vectorstore = Chroma(
        persist_directory=vector_db_dir,
        embedding_function=embeddings,
    )

    # Get more first, filter later
    retriever = vectorstore.as_retriever(search_kwargs={"k": 200})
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


