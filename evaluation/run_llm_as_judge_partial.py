import os
import json
import asyncio
import logging
from typing import Dict, Any, List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END


# ===============================
# Environment and logging
# ===============================
load_dotenv()

LOG_PATH = "logs/run_llm_partial_classifier.log"
logging.basicConfig(
    filename=LOG_PATH,
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")

ROOT_DIR = "output/java"
TARGET_JSON_NAME = "multi_agent_judged.json"

MAX_CONCURRENT_JUDGES = 20


# ===============================
# LLM setup
# ===============================
llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)


# ===============================
# Structured output
# ===============================
class PartialCategoryResponse(BaseModel):
    category: str = Field(
        ...,
        description="Either MISSING_ACTION, INVOCATION_ORDER_MISMATCH, PARAMETER_MISMATCH, CONDITION_MISMATCH, or OVER_IMPLEMENTATION."
    )


class LLMJudgeState(MessagesState):
    structured_response: PartialCategoryResponse | None


judge_llm = llm.with_structured_output(PartialCategoryResponse)


# ===============================
# LangGraph node
# ===============================
async def judge_node(state: LLMJudgeState):
    result = await judge_llm.ainvoke(state["messages"])
    return {"structured_response": result}


graph = StateGraph(LLMJudgeState)
graph.add_node("judge_node", judge_node)
graph.add_edge(START, "judge_node")
graph.add_edge("judge_node", END)
graph = graph.compile()


# ===============================
# Prompt
# ===============================
SYSTEM_PROMPT = """
You are an expert Java developer with extensive experience in Behavior-Driven Development (BDD).

You are given a Java glue code implementation that has already been judged as a Partial Match,
meaning it captures the main intent of the Gherkin step but is not fully correct.

Your task is to identify the PRIMARY reason why it is a Partial Match.

Choose exactly ONE of the following labels:

MISSING_ACTION:
The generated glue code captures the main intent of the Gherkin step but omits one or more required actions necessary to fully realize the intended behavior.

INVOCATION_ORDER_MISMATCH:
The generated glue code invokes relevant operations in an incorrect or suboptimal order, leading to partial or unintended behavior despite using appropriate project APIs.

PARAMETER_MISMATCH:
The generated glue code uses appropriate project APIs but provides incorrect, incomplete, or imprecise parameters, resulting in partially correct behavior

CONDITION_MISMATCH:
The generated glue code performs the main action but exhibits mismatches in condition checks or branching logic.

OVER_IMPLEMENTATION:
The generated glue code introduces extra behaviors, assertions, API calls, or logic that are not
required by the Gherkin step or the reference implementation.

Rules:
- Focus on semantic behavior, not syntax.
- Select only the dominant reason.
- Output ONLY the label.
- Do NOT explain your decision.
""".strip()


def build_user_prompt(item: Dict[str, Any]) -> str:
    return f"""
Gherkin Step:
{item["step"]}

Ground Truth Glue Code:
{item["ground_truth_code"]}

Generated Glue Code:
{item["generated_code"]}

Previous Judge Rationale:
{item["llm_judge_rationale"]}
""".strip()


# ===============================
# Single item judge
# ===============================
async def judge_one_item(
    item: Dict[str, Any],
    semaphore: asyncio.Semaphore,
    index: int,
    total: int,
) -> Dict[str, Any]:
    async with semaphore:
        state = await graph.ainvoke(
            {
                "messages": [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=build_user_prompt(item)),
                ]
            }
        )

        result: PartialCategoryResponse = state["structured_response"]
        category = result.category.strip()

        logger.info(f"[{index + 1}/{total}] category={category}")

        return {
            **item,
            "partial_category": category,
        }


# ===============================
# Project-level processing
# ===============================
async def judge_one_project(project_dir: str, json_name: str):
    json_path = os.path.join(project_dir, json_name)
    if not os.path.exists(json_path):
        return

    logger.info(f"Processing project: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    partial_items = [
        item for item in data
        if 2.0 <= item.get("llm_judge_score", 0.0) < 4.0
    ]

    if not partial_items:
        logger.info("No Partial Match items found")
        return

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_JUDGES)

    tasks = [
        judge_one_item(item, semaphore, idx, len(partial_items))
        for idx, item in enumerate(partial_items)
    ]

    results: List[Dict[str, Any]] = []
    for coro in asyncio.as_completed(tasks):
        try:
            res = await coro
            results.append(res)
        except Exception as e:
            logger.error(f"Failed item: {e}")

    out_path = json_path.replace("_judged.json", "_partial_classified.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved partial classification to {out_path}")


# ===============================
# Dataset runner
# ===============================
async def run_all_projects():
    project_names = sorted(os.listdir(ROOT_DIR))

    for name in project_names:
        project_dir = os.path.join(ROOT_DIR, name)
        if not os.path.isdir(project_dir):
            continue

        await judge_one_project(project_dir, TARGET_JSON_NAME)


if __name__ == "__main__":
    asyncio.run(run_all_projects())
