import logging
import os
from dotenv import load_dotenv
import asyncio
import contextvars
import json
import pandas as pd

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

import shared_states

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

        step = step_item["step"]
        step_def_id = int(step_item["step_definition_id"])  # important: ensure numeric

        gt = shared_states.ground_truth.get().copy()
        gt["step"] = step
        gt["step_definition_id"] = step_def_id
        gt["feature"] = step_item["feature"]
        gt["scenario"] = step_item["scenario"]

        matched_step_definition = step_definitions_df[step_definitions_df["step_definition_id"] == step_def_id]
        if not matched_step_definition.empty:
            row = matched_step_definition.iloc[0]
            gt.update({
                "symbol": row.get("symbol", ""),
                "file_path": row.get("file_path", ""),
                "start_line": int(row.get("start_line", 0)),
                "end_line": int(row.get("end_line", 0)),
                "code": row.get("glue_code", ""),
            })

    
        shared_states.ground_truth.set(gt)
        logging.info(f"Processing step: {json.dumps(gt)}")


        # send to LLM
        human_message = HumanMessage(content=f"Generate glue code for the step:\n{step}")
        response = await supervisor_agent.ainvoke({"messages": [human_message]})
        structured = response["structured_response"]

        for m in response["messages"]:
            logging.info("\n" + m.pretty_repr())

        # pack result
        return {
            "step": step,
            "step_definition_id": step_def_id,
            "ground_truth_code": gt.get("code", ""),
            "generated_code": structured.result if structured else "",
            "context": structured.context if structured else "",
            "reason": structured.reason if structured else ""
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
    # LIMIT = 30
    # valid_steps_df = valid_steps_df[:LIMIT]
    valid_steps_df = valid_steps_df[70:90]

    # Turn into list of dict for iterating
    valid_steps = valid_steps_df.to_dict(orient="records")
    logging.info(f"Loaded {len(valid_steps)} valid steps from CSV. Concurrency={SEM_LIMIT}")

    # Create tasks
    tasks = []
    for step_item in valid_steps:
        ctx = contextvars.copy_context()
        task = asyncio.create_task(ctx.run(process_step, step_item, step_definitions_df))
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

    with open("async_results_11_02.json", "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    logging.info("All valid steps processed. Results saved to async_results_11_02.json.")


# ====== Run script ======
if __name__ == "__main__":
    asyncio.run(main())