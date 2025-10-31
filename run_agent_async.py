import os
import json
import asyncio
import logging
import contextvars
from dotenv import load_dotenv
from pydantic import BaseModel
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import shared_states
import tools_for_llm


# ====== 1. Environment & Logging ======
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")
LOG_PATH = "logs/run_agent_async.log"

logging.basicConfig(
    filename=LOG_PATH,
    filemode="w",
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO
)


# ====== 2. Structured response schema ======
class GlueCodeResponse(BaseModel):
    """Structured output for BDD glue code generation.
    - `result`: must contain ONLY the Java method definition annotated with @Given/@When/@Then. No package/import/class declarations allowed.
    - `context`: include important relevant project context and suggest the injection points for the generated glue code.
    - `reason`: reasoning for the chosen implementation.
    """
    result: str   # Generated Java glue code (method only)
    context: str  # Related project context
    reason: str   # Reasoning behind the generation


# ====== 3. Initialize LLM and Agent ======
llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

tools = [
    tools_for_llm.get_relevant_gherkin_steps,
    tools_for_llm.search_gherkin_steps_from_query,
    tools_for_llm.get_step_definition,
    tools_for_llm.search_symbol_definition
]

agent = create_react_agent(
    model=llm,
    tools=tools,
    response_format=GlueCodeResponse
)


# ====== 4. Global concurrency control ======
SEM_LIMIT = 8  # Max concurrent tasks
semaphore = asyncio.Semaphore(SEM_LIMIT)


# ====== 5. Async worker for each step ======
async def process_step(step_item, step_definitions):
    """Generate glue code for one Gherkin step."""
    async with semaphore:
        step = step_item["step"]
        step_def_id = step_item["step_definition_id"]

        # Set shared ground truth info (per-task contextvar)
        gt = shared_states.ground_truth.get().copy()
        gt["step"] = step
        gt["step_definition_id"] = step_def_id

        # Match step definition by ID
        gt_item = next((d for d in step_definitions if d["step_definition_id"] == step_def_id), None)
        if gt_item:
            gt.update({
                "symbol": gt_item.get("symbol", ""),
                "file_path": gt_item.get("file_info", {}).get("path", ""),
                "start_line": gt_item.get("start_line", 0),
                "end_line": gt_item.get("end_line", 0),
                "code": gt_item.get("glue_code", "")
            })

        shared_states.ground_truth.set(gt)
        logging.debug(f"[DEBUG] ContextVar ID={id(shared_states.ground_truth.get())} for step={step[:50]}")

        # Build system + user messages
        system_message = SystemMessage(content="""
You are a BDD automation assistant. Your primary task is to **generate a new Java step definition (glue code)** for the given Gherkin step.

Use the available tools **only to gather context** from the current project:
- retrieving Gherkin steps within the same feature or scenario,
- checking existing glue codes that use the full step name you have received from previous retrieving attempts,
- or searching for related project symbols by keywords (class or method names), try to combine what you've already learned (e.g., classes/methods discovered from glue code). ALWAYS search the existing project context or helper function/class first. Do NOT build new class or implement business logic from scratch.
""")

        human_message = HumanMessage(content=f"Generate glue code for the step:\n{step}")

        # Run LLM agent
        response = await agent.ainvoke({"messages": [system_message, human_message]})
        structured = response.get("structured_response")

        # Format result
        result = {
            "step": step,
            "step_definition_id": step_def_id,
            "generated_code": structured.result if structured else "",
            "context": structured.context if structured else "",
            "reason": structured.reason if structured else "",
            "ground_truth_code": gt.get("code", "")
        }

        for m in response["messages"]:
            logging.info("\n" + m.pretty_repr())

        logging.info(f"[{step_def_id}] Finished step: {step[:80]}")
        return result


# ====== 6. Main async entry ======
async def main():
    """Main async entry point."""
    scenarios_path = os.path.join(shared_states.ProjectInfo.meta_data_path, "scenarios.json")
    step_defs_path = os.path.join(shared_states.ProjectInfo.meta_data_path, "step_definitions.json")

    # Load metadata
    with open(scenarios_path, "r", encoding="utf-8") as f:
        scenarios = json.load(f)
    with open(step_defs_path, "r", encoding="utf-8") as f:
        step_definitions = json.load(f)

    # Collect steps from all scenarios
    all_steps = []
    for s in scenarios:
        all_steps.extend(s.get("background", [])) if "background" in s else None
        all_steps.extend(s.get("scenario", [])) if "scenario" in s else None

    # Filter out invalid steps (no step_definition_id)
    valid_steps = [s for s in all_steps if s.get("step_definition_id", -1) != -1]

    # ====== Deduplicate by `step` ======
    seen_steps = set()
    unique_steps = []
    for s in valid_steps:
        step_text = s["step"].strip()
        if step_text not in seen_steps:
            seen_steps.add(step_text)
            unique_steps.append(s)

    valid_steps = unique_steps

    # # Limit step count for testing
    # LIMIT = 4
    # valid_steps = valid_steps[:LIMIT]

    logging.info(f"Loaded {len(valid_steps)} valid steps. Concurrency={SEM_LIMIT}")

  
    tasks = []
    for step_item in valid_steps:
        ctx = contextvars.copy_context() 
        task = asyncio.create_task(ctx.run(process_step, step_item, step_definitions))
        tasks.append(task)

    results = await asyncio.gather(*tasks, return_exceptions=True)
    final = []
    for res in results:
        if isinstance(res, Exception):
            logging.error(f"Task failed: {res}")
            final.append({"error": str(res)})
        else:
            final.append(res)

    with open("async_results.json", "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    logging.info("All valid steps processed. Results saved to async_results.json.")


# ====== 7. Run script ======
if __name__ == "__main__":
    asyncio.run(main())
