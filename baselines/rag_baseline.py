import logging
import os
import pandas as pd
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langchain.tools import tool, ToolRuntime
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


# ====== BM25 工具函数 ======
def build_bm25(df: pd.DataFrame):
    corpus = df["step"].astype(str).tolist()
    tokenized_corpus = [s.split() for s in corpus]
    return BM25Okapi(tokenized_corpus), corpus


def retrieve_similar_steps(
    bm25,
    corpus: List[str],
    query: str,
    exclude_id: int,
    df: pd.DataFrame,
    top_k: int = 3,
):
    query_tokens = query.split()
    scores = bm25.get_scores(query_tokens)
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    results = []
    for idx in ranked_indices:
        step_id = int(df.iloc[idx]["step_definition_id"])
        if step_id == exclude_id:
            continue
        if step_id == -1:
            continue
        results.append(df.iloc[idx])
        if len(results) >= top_k:
            break
    return results


# ====== LangGraph 状态 ======
class BM25State(MessagesState):
    structured_response: str


# ====== 单节点：BM25 Few-shot 生成 ======
async def run_bm25_baseline(state: BM25State, runtime: ToolRuntime[BDDRuntimeContext]):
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

    # ====== BM25 检索 ======
    bm25, corpus = build_bm25(scenarios_df)
    similar_rows = retrieve_similar_steps(
        bm25, corpus, step_text, step_def_id, scenarios_df, top_k=3
    )

    # ====== few-shot 组装 ======
    few_shots = []
    for row in similar_rows:
        sid = int(row["step_definition_id"])
        matched_def = step_definitions_df[
            step_definitions_df["step_definition_id"] == sid
        ]
        if not matched_def.empty:
            code = matched_def.iloc[0].get("glue_code", "")
            few_shots.append(f"Step: {row['step']}\nCode:\n{code}\n")

    examples_text = "\n\n".join(few_shots) if few_shots else "(no examples found)"
    prompt = f"""You are a Java developer writing step definitions for Behavior-Driven Development (BDD).

Here are some example pairs of steps and their corresponding step definitions:
{examples_text}

Now generate the step definition code for this step:
{step_text}

Only output the Java step definition code (annotation + method), nothing else."""

    logging.info(f"[BM25 Baseline] Prompt:\n{prompt}")

    # ====== 调用 LLM ======
    response = await llm.ainvoke([HumanMessage(content=prompt)])

    structured = DeveloperResponse(
        result=response.content,
        explanation="Generated using BM25 few-shot retrieval baseline."
    )

    return {
        "messages": [response],
        "structured_response": structured
    }


# ====== 构建 LangGraph ======
workflow = StateGraph(BM25State)
workflow.add_node("bm25_generator", run_bm25_baseline)
workflow.set_entry_point("bm25_generator")
workflow.add_edge("bm25_generator", END)
bm25_helper = workflow.compile()


# ====== 调用入口 ======
@traceable
async def invoke_langgraph(gt: BDDRuntimeContext, step_text: str):
    """Invoke the BM25 baseline LangGraph to generate glue code."""
    response = await bm25_helper.ainvoke(
        {"messages": [HumanMessage(content=f"Generate glue code for step:\n{step_text}\n")]},
        context=gt,
    )

    logging.info(f"[BM25 Baseline] Response keys: {list(response.keys())}")
    if "messages" in response:
        logging.info("\n".join(m.pretty_repr() for m in response["messages"]))

    structured_response = response.get("structured_response", None)
    return structured_response
