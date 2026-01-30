import logging
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, END
from langchain.tools import ToolRuntime
from langchain_core.messages import HumanMessage
from typing import List

from shared_states import BDDRuntimeContext
from multi_agents.agents import DeveloperResponse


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
class PlainPromptState(MessagesState):
    structured_response: str


# ====== 单节点：纯 Prompt 生成 ======
async def run_plain_prompt_baseline(
    state: PlainPromptState,
    runtime: ToolRuntime[BDDRuntimeContext],
):
    gt = runtime.context
    step_text = gt.step

    prompt = f"""You are a Java developer writing step definitions for Behavior-Driven Development (BDD).

Generate the Java step definition code for the following Gherkin step:

{step_text}

Only output the Java step definition code (annotation and method). Do not include explanations or extra text.
"""

    logging.info(f"[Plain Prompt Baseline] Prompt:\n{prompt}")

    response = await llm.ainvoke(
        [HumanMessage(content=prompt)]
    )

    structured = DeveloperResponse(
        result=response.content,
        explanation="Generated using plain prompt baseline."
    )

    return {
        "messages": [response],
        "structured_response": structured,
    }


# ====== 构建 LangGraph ======
workflow = StateGraph(PlainPromptState)
workflow.add_node("plain_prompt_generator", run_plain_prompt_baseline)
workflow.set_entry_point("plain_prompt_generator")
workflow.add_edge("plain_prompt_generator", END)

plain_prompt_helper = workflow.compile()


# ====== 调用入口 ======
async def invoke_langgraph(gt: BDDRuntimeContext, step_text: str):
    """Invoke the plain prompt baseline LangGraph to generate glue code."""
    response = await plain_prompt_helper.ainvoke(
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
        f"[Plain Prompt Baseline] Response keys: {list(response.keys())}"
    )

    if "messages" in response:
        logging.info(
            "\n".join(m.pretty_repr() for m in response["messages"])
        )

    return response.get("structured_response", None)