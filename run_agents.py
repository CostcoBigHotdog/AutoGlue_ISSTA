import logging
import os
from dotenv import load_dotenv
import asyncio
import json
import pandas as pd
import argparse

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


from shared_states import BDDRuntimeContext, build_project_context, embeddings

from multi_agents.agents import invoke_langgraph

# baseline
# from baselines.rag_baseline import invoke_langgraph



# ====== logging settings ======
LOG_PATH = "logs/run_agents.log"
logging.basicConfig(
    filename=LOG_PATH,
    filemode='w',
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO
)


# ====== Global concurrency limit ======
SEM_LIMIT = 10
semaphore = asyncio.Semaphore(SEM_LIMIT)


# ====== Async worker for each step ======
async def process_step(step_item, step_definitions_df, project_info):
    """Generate glue code for one Gherkin step."""
    async with semaphore:
        # get all step info
        step = step_item["step"]
        feature = step_item["feature"]
        scenario = step_item["scenario"]
        step_def_id = int(step_item["step_definition_id"])

        matched_step_definition = step_definitions_df[step_definitions_df["step_definition_id"] == step_def_id]
        if not matched_step_definition.empty:
            row = matched_step_definition.iloc[0]
            symbol = row.get("symbol", "")
            file_path = row.get("file_path", "")
            start_line = int(row.get("start_line", 0))
            end_line = int(row.get("end_line", 0))
            code = row.get("glue_code", "")
        else:
            logging.error(f"When get the ground truth info, step definition ID {step_def_id} not found in the dataset.")
            raise ValueError(f"Step definition ID {step_def_id} not found in step_definitions_df.")

        runtime = BDDRuntimeContext(
            feature=feature,
            scenario=scenario,
            step=step,

            symbol=symbol,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            code=code,
            step_definition_id=step_def_id,

            project_info=project_info,
        )


        logging.info(f"Processing project {runtime.project_info.project_name}, step: {runtime.step}")


        # send to LLM
        structured_response = await invoke_langgraph(runtime, step)

        # pack result
        return {
            "step": step,
            "step_definition_id": step_def_id,
            "ground_truth_code": runtime.code,
            "generated_code": structured_response.result if structured_response else "",
            "explanation": structured_response.explanation if structured_response else ""
        }
    


# ====== Main async entry ======
async def main():
    args = parse_args()

    project_info = build_project_context(
        project_name=args.project_name,
        project_root=args.project_root,
        meta_data_path=args.meta_data_path,
        embeddings=embeddings,
    )

    # Load CSV data
    scenarios_path = os.path.join(project_info.meta_data_path, "scenarios.csv")
    step_defs_path = os.path.join(project_info.meta_data_path, "step_definitions.csv")
    scenarios_df = pd.read_csv(scenarios_path)
    step_definitions_df = pd.read_csv(step_defs_path)

    # Only valid steps, drop duplicate step text
    valid_steps_df = scenarios_df[scenarios_df["step_definition_id"] != -1] 
    valid_steps_df.drop_duplicates(subset=["step"], inplace=True)

    # select a subset for testing only
    # LIMIT = 1
    # valid_steps_df = valid_steps_df[:LIMIT]
    # valid_steps_df = valid_steps_df[70:90]
    valid_steps_df = valid_steps_df[20:21]
    # SEED = 114514
    # valid_steps_df = valid_steps_df.sample(n=5, random_state=SEED)

    # Turn into list of dict for iterating
    valid_steps = valid_steps_df.to_dict(orient="records")
    logging.info(f"Loaded {len(valid_steps)} valid steps from CSV. Concurrency={SEM_LIMIT}")

    # Create tasks
    tasks = []
    for step_item in valid_steps:
        task = asyncio.create_task(process_step(step_item, step_definitions_df, project_info))
        tasks.append(task)

    # gather results
    results = await asyncio.gather(*tasks, return_exceptions=True)

    final = []
    for res in results:
        if isinstance(res, Exception):
            logging.error(f"Task failed: {res}")
            final.append({"error": str(res)})
        else:
            final.append(res)

    output_dir = os.path.join("output", "java", project_info.project_name)
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "results_01_03.json")
    # save_path = os.path.join(output_dir, "baseline_results.json")

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    logging.info(f"All valid steps processed. Results saved to {save_path}.")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project_name",
        type=str,
        required=True
    )
    parser.add_argument(
        "--project_root",
        type=str,
        required=True
    )
    parser.add_argument(
        "--meta_data_path",
        type=str,
        required=True
    )

    return parser.parse_args()


# ====== Run script ======
if __name__ == "__main__":
    asyncio.run(main())