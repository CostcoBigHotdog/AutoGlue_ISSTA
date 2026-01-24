import logging
import os
import random
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, END
from langchain.tools import ToolRuntime
from langchain_core.messages import HumanMessage
from langsmith import traceable
from typing import List

from shared_states import BDDRuntimeContext
from multi_agents.agents import DeveloperResponse   # using the same structured response


# ====== 环境配置 ======
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")

llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)


# ====== LangGraph 状态 ======
class RandomFewShotState(MessagesState):
    structured_response: str


# ====== 单节点：Random Few-shot 生成 ======
async def run_random_fewshot_baseline(
    state: RandomFewShotState,
    runtime: ToolRuntime[BDDRuntimeContext],
):
    gt = runtime.context
    step_text = gt.step
    step_def_id = gt.step_definition_id

    # ====== 加载数据路径（完全复用 shared_states） ======
    meta_path = runtime.context.project_info.meta_data_path
    scenarios_path = os.path.join(meta_path, "scenarios.csv")
    step_defs_path = os.path.join(meta_path, "step_definitions.csv")

    if not os.path.exists(scenarios_path) or not os.path.exists(step_defs_path):
        raise FileNotFoundError(
            f"Dataset not found: {scenarios_path} or {step_defs_path}"
        )

    scenarios_df = pd.read_csv(scenarios_path)
    step_definitions_df = pd.read_csv(step_defs_path)

    # ====== 随机抽取 few-shot（排除 ground truth id） ======
    candidate_df = scenarios_df[
        (scenarios_df["step_definition_id"] != step_def_id) &
        (scenarios_df["step_definition_id"] != -1)
    ]

    if len(candidate_df) == 0:
        sampled_rows = []
    else:
        sample_size = min(3, len(candidate_df))
        sampled_rows = candidate_df.sample(
            n=sample_size,
            random_state=random.randint(0, 10_000),
        ).to_dict(orient="records")

    # ====== few-shot 组装 ======
    few_shots = []
    for row in sampled_rows:
        sid = int(row["step_definition_id"])
        matched_def = step_definitions_df[
            step_definitions_df["step_definition_id"] == sid
        ]

        if matched_def.empty:
            continue

        code = matched_def.iloc[0].get("glue_code", "")
        few_shots.append(
            f"Step: {row['step']}\n"
            f"Code:\n{code}\n"
        )

    examples_text = "\n\n".join(few_shots) if few_shots else "(no examples found)"

    prompt = f"""You are a Java developer writing step definitions for Behavior-Driven Development (BDD).

Here are some example pairs of steps and their corresponding step definitions:
{examples_text}

Now generate the step definition code for this step:
{step_text}

Only output the Java step definition code (annotation + method), nothing else.
"""

    logging.info(f"[Random Few-shot Baseline] Prompt:\n{prompt}")

    # ====== 调用 LLM ======
    response = await llm.ainvoke([HumanMessage(content=prompt)])

    structured = DeveloperResponse(
        result=response.content,
        explanation="Generated using random few-shot baseline."
    )

    return {
        "messages": [response],
        "structured_response": structured,
    }


# ====== 构建 LangGraph ======
workflow = StateGraph(RandomFewShotState)
workflow.add_node("random_fewshot_generator", run_random_fewshot_baseline)
workflow.set_entry_point("random_fewshot_generator")
workflow.add_edge("random_fewshot_generator", END)
random_fewshot_helper = workflow.compile()


# ====== 调用入口 ======
async def invoke_langgraph(gt: BDDRuntimeContext, step_text: str):
    """Invoke the random few-shot baseline LangGraph to generate glue code."""
    response = await random_fewshot_helper.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content=f"Generate glue code for step:\n{step_text}\n"
                )
            ]
        },
        context=gt,
    )

    logging.info(
        f"[Random Few-shot Baseline] Response keys: {list(response.keys())}"
    )

    if "messages" in response:
        logging.info(
            "\n".join(m.pretty_repr() for m in response["messages"])
        )

    structured_response = response.get("structured_response", None)
    return structured_response
