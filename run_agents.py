import logging
import os
from dotenv import load_dotenv
import asyncio
import contextvars
import json
import pandas as pd

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

import shared_states
from shared_states import GroundTruthType

from multi_agents.agents import supervisor_agent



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
async def process_step(step_item, step_definitions_df):
    """Generate glue code for one Gherkin step."""
    async with semaphore:
        # get all step info
        step = step_item["step"]
        feature = step_item["feature"]
        scenario = step_item["scenario"]
        step_def_id = int(step_item["step_definition_id"])  # important: ensure numeric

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

        gt:GroundTruthType = {
            "feature": feature,
            "scenario": scenario,
            "step": step,

            "symbol": symbol,
            "file_path": file_path,
            "start_line": start_line,
            "end_line": end_line,
            "code": code,
            "step_definition_id": step_def_id

        }

        logging.info(f"Processing step: {json.dumps(gt)}")


        # send to LLM
        human_message = HumanMessage(content=f"Generate glue code for the step:\n{gt['step']}\n")
        response = await supervisor_agent.ainvoke(
            {"messages": [human_message]},
            context=gt
            )
        structured_response = response["structured_response"]

        logging.info("\n" + "\n".join(m.pretty_repr() for m in response["messages"]))

        # pack result
        return {
            "step": step,
            "step_definition_id": step_def_id,
            "ground_truth_code": gt.get("code", ""),
            "generated_code": structured_response.result if structured_response else "",
            "context": structured_response.context if structured_response else "",
            "reason": structured_response.reason if structured_response else ""
        }
    


# ====== Main async entry ======
async def main():
    """Main async entry point."""

    # Load CSV data
    scenarios_path = os.path.join(shared_states.ProjectInfo.meta_data_path, "scenarios.csv")
    step_defs_path = os.path.join(shared_states.ProjectInfo.meta_data_path, "step_definitions.csv")
    scenarios_df = pd.read_csv(scenarios_path)
    step_definitions_df = pd.read_csv(step_defs_path)

    # Only valid steps, drop duplicate step text
    valid_steps_df = scenarios_df[scenarios_df["step_definition_id"] != -1] 
    valid_steps_df.drop_duplicates(subset=["step"], inplace=True)
    LIMIT = 1
    valid_steps_df = valid_steps_df[:LIMIT]
    # valid_steps_df = valid_steps_df[70:90]
    # SEED = 42  # 你想要的随机种子
    # valid_steps_df = valid_steps_df.sample(n=20, random_state=SEED)

    # Turn into list of dict for iterating
    valid_steps = valid_steps_df.to_dict(orient="records")
    logging.info(f"Loaded {len(valid_steps)} valid steps from CSV. Concurrency={SEM_LIMIT}")

    # Create tasks
    tasks = []
    for step_item in valid_steps:
        task = asyncio.create_task(process_step(step_item, step_definitions_df))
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

    with open("async_results_11_04.json", "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    logging.info("All valid steps processed. Results saved to async_results_11_04.json.")


# ====== Run script ======
if __name__ == "__main__":
    asyncio.run(main())