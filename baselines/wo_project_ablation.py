import logging
import os
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import pandas as pd
import asyncio

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool, ToolRuntime
from langgraph.graph import StateGraph, MessagesState, START, END
from langsmith import traceable
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware

from multi_agents import agent_tools
from shared_states import BDDRuntimeContext


# ====== environment & logging settings ======
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")


llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)


# ====== State definitions ======
class BDDState(MessagesState):
    structured_response: str

# ====== Behavior Interpreter agent ======
behavior_interpreter_agent = create_agent(
    model=llm,
    tools=[
        agent_tools.view_feature_file,
        agent_tools.view_step_definition_for_gherkin_step
    ],
    middleware=[
        ToolCallLimitMiddleware(run_limit=8, exit_behavior='continue'),
    ],
    context_schema=BDDRuntimeContext,
    system_prompt="""
You are a Behavior Interpreter that supports the Behavior-Driven Development (BDD) process. Your role is to help developers understand the behavior expressed in a given Gherkin step, along with the context of its scenario and feature, so that they can write the correct step definition code.

You have access to the following tools to assist you:
- view_feature_file: View the corresponding feature file to understand the goal of the target step and its surrounding context.
- view_step_definition_for_gherkin_step: View the step definition corresponding to a specific Gherkin step. You can use it to inspect the implementation details of steps you are interested in to better understand the behavior of the surrounding scenario or feature. Do not use it in the current target step because it has not been written yet.

Do not generate step definition code yourself. Answer the following questions shortly and clearly:
What is the role of this step in the BDD test?
What is the intended behavior of this step?
"""
)
async def run_behavior_interpreter(state: BDDState, runtime: ToolRuntime[BDDRuntimeContext]):
    response = await behavior_interpreter_agent.ainvoke({"messages": state["messages"]}, context=runtime.context)
    logging.info(
        "Message within behavior_interpreter\n" +
        "\n".join(m.pretty_repr() for m in response["messages"])
    )
    last_message = response["messages"][-1]
    return {"messages": [last_message]}




# ====== bdd_retriever  ======
bdd_retriever = create_agent(
    model=llm,
    tools=[
        agent_tools.semantic_search_gherkin_steps,
        agent_tools.semantic_search_step_definitions
    ],
    middleware=[
        ToolCallLimitMiddleware(run_limit=1, exit_behavior='continue'),
    ],
    context_schema=BDDRuntimeContext,
    system_prompt="""
You are a BDD retriever that retrieves Behavior-driven Development (BDD) context to help generate glue code from a Gherkin step.
You have access to the following tools to assist you:
- semantic_search_gherkin_steps: Search for similar Gherkin steps in the project to find reusable implementations.
- semantic_search_step_definitions: Search for relevant step definitions in the project to find reusable implementations.

Return the selected Gherkin steps and step definitions as few-shot examples that are most useful for guiding step definition generation.

Guidelines:
- Do not be exhaustive, only return the most relevant results that can help generate the step definition code. Do not return information that is not directly relevant.
- Directly relevant information may include other steps that operate on the same objects, or use similar APIs. Try to find information that can be reused.
- Do not generate step definition code yourself.
"""
)

@tool
async def call_bdd_retriever(request: str, runtime: ToolRuntime[BDDRuntimeContext]):
    """Call the BDD retriever to analyze other Gherkin steps and step definitions to help generate glue code from a Gherkin step."""
    logging.info(">>> calling BDD retriever")
    response = await bdd_retriever.ainvoke(
        {"messages": [HumanMessage(content=request)]},
        context = runtime.context
    )

    logging.info(
        "Message within bdd_retriever\n" +
        "\n".join(m.pretty_repr() for m in response["messages"])
    )

    return response["messages"][-1].text






# ====== developer agent  ======
class DeveloperResponse(BaseModel):
    result: str = Field(description="The generated Java step definition code")
    explanation: str = Field(description="The reasoning for the generation")

developer_agent = create_agent(
    model=llm,
    tools=[
        call_bdd_retriever,
    ],
    middleware=[
        ToolCallLimitMiddleware(tool_name="call_bdd_retriever",run_limit=1, exit_behavior='continue'),
    ],
    context_schema=BDDRuntimeContext,
    system_prompt="""
You are a developer working in Behavior-Driven Development (BDD). Your task is to write a Java step definition that implements a given Gherkin step.

You have access to the following agents to assist you:
- call_bdd_retriever: use this to find other similar Gherkin steps and reusable step definition implementations in the project.

Guidelines:
- Use call_bdd_retriever to find similar Gherkin steps and step definitions that can be use as few-shot examples.
- Output only the step definition code: the step annotation (e.g., @Given, @When, @Then) plus the method signature and method body. Do NOT include imports, package or class declarations, comments, or any extra text.
- Produce a short reason for your choices in the structured response.
""",
    response_format=DeveloperResponse,
)
async def run_developer(state: BDDState, runtime: ToolRuntime[BDDRuntimeContext]):
    response = await developer_agent.ainvoke({"messages": state["messages"]}, context=runtime.context)
    logging.info(
        "Message within developer\n" +
        "\n".join(m.pretty_repr() for m in response["messages"])
    )

    last_message = response["messages"][-1]
    structured = response["structured_response"]
    
    return {
        "messages": [last_message],
        "structured_response": structured
    }




# --------- Construct Graph ----------
workflow = StateGraph(BDDState)
workflow.add_node("behavior_interpreter", run_behavior_interpreter)
workflow.add_node("developer", run_developer)

workflow.set_entry_point("behavior_interpreter")
workflow.add_edge("behavior_interpreter", "developer")
workflow.add_edge("developer", END)

bdd_helper = workflow.compile()


@traceable
async def invoke_langgraph(runtime: BDDRuntimeContext, step_text: str):
    response = await bdd_helper.ainvoke(
        {"messages": [HumanMessage(content=f"Generate glue code for the step:\n{step_text}\n")]},
        context=runtime
    )

    logging.info(f"Full response keys: {list(response.keys())}")
    logging.info("\n" + "\n".join(m.pretty_repr() for m in response["messages"]))

    structured_response = response.get("structured_response", None)
    return structured_response