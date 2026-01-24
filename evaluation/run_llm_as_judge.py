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


# 环境和日志
load_dotenv()

LOG_PATH = "logs/run_llm_as_judge.log"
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
TARGET_JSON_NAME = "wo_rag_ablation.json"

# 每个 project 内最多并行多少条 judge
MAX_CONCURRENT_JUDGES = 20


llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)


# structured output
class JudgeResponse(BaseModel):
    correctness: float = Field(..., description="Correctness score from 1.0 to 5.0")
    rationale: str = Field(..., description="Explanation for the score")


class LLMJudgeState(MessagesState):
    structured_response: JudgeResponse | None


judge_llm = llm.with_structured_output(JudgeResponse)


# LangGraph node
async def judge_node(state: LLMJudgeState):
    result = await judge_llm.ainvoke(state["messages"])
    return {"structured_response": result}


# 构建 LangGraph
graph = StateGraph(LLMJudgeState)
graph.add_node("judge_node", judge_node)
graph.add_edge(START, "judge_node")
graph.add_edge("judge_node", END)
graph = graph.compile()


# prompt
SYSTEM_PROMPT = """
You are an expert Java developer with extensive experience in Behavior-Driven Development (BDD)
and Cucumber-style glue code.

Your task is to evaluate whether a generated glue code implementation correctly realizes
the intended behavior of a given Gherkin step.

Use the following unified evaluation scheme:

Exact Match (score in [4.0, 5.0]):
- Correctly implements the Gherkin step semantics
- Uses appropriate project APIs
- Has no missing or incorrect behavior

Partial Match (score in [2.0, 4.0)):
- Captures the main intent of the step
- May miss or add secondary actions, edge cases, or require minor fixes
- Would likely pass after small manual edits

Mismatch (score in [1.0, 2.0)):
- Fails to implement the intended behavior
- Uses incorrect APIs or irrelevant logic
- Would not satisfy the step even after minor edits

Assign a semantic correctness score between 1.0 and 5.0.
Floating point values are allowed.
Focus on semantic correctness and practical usability rather than syntactic similarity.
Be conservative when assigning high scores.
"""


def build_user_prompt(item: Dict[str, Any]) -> str:
    return f"""
Gherkin Step:
{item["step"]}

Ground Truth Glue Code:
{item["ground_truth_code"]}

Generated Glue Code:
{item["generated_code"]}
""".strip()


# 带 semaphore 的单条 judge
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

        result: JudgeResponse = state["structured_response"]

        logger.info(f"    [{index + 1}/{total}] score={result.correctness}")

        return {
            **item,
            "llm_judge_score": result.correctness,
            "llm_judge_rationale": result.rationale,
        }


# project 级别评估，item 并行
async def judge_one_project(project_dir: str, json_name: str):
    json_path = os.path.join(project_dir, json_name)
    if not os.path.exists(json_path):
        return

    logger.info(f"Evaluating project: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_JUDGES)

    tasks = [
        judge_one_item(item, semaphore, idx, len(data))
        for idx, item in enumerate(data)
    ]

    results: List[Dict[str, Any]] = []
    for coro in asyncio.as_completed(tasks):
        try:
            res = await coro
            results.append(res)
        except Exception as e:
            logger.error(f"    Failed item: {e}")

    out_path = json_path.replace(".json", "_judged.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved judged results to {out_path}")


# 数据集级别 runner，project 顺序
async def run_all_projects():
    project_names = sorted(os.listdir(ROOT_DIR))

    for name in project_names:
        project_dir = os.path.join(ROOT_DIR, name)
        if not os.path.isdir(project_dir):
            continue

        await judge_one_project(project_dir, TARGET_JSON_NAME)


if __name__ == "__main__":
    asyncio.run(run_all_projects())
