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

from multi_agents import agent_tools
from shared_states import GroundTruthType


# ====== environment & logging settings ======
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")


llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)





# ====== Behavior Interpreter agent ======
class BDDState(MessagesState):
    structured_response: str

behavior_interpreter_agent = create_agent(
    model=llm,
    tools=[
        agent_tools.view_feature_file,
        agent_tools.view_step_definition_for_gherkin_step
    ],
    context_schema=GroundTruthType,
    system_prompt="""
You are a Behavior Interpreter that supports the Behavior-Driven Development (BDD) process. Your role is to help developers understand the behavior expressed in a given Gherkin step, along with the context of its scenario and feature, so that they can write the correct step definition code.

You have access to the following tools to assist you:
- view_feature_file: View the corresponding feature file to understand the goal of the target step and its surrounding context.
- view_step_definition_for_gherkin_step: View the step definition corresponding to a specific Gherkin step. You can use it to inspect the implementation details of steps you are interested in to better understand the behavior of the surrounding scenario or feature. Do not use it in the current target step because it has not been written yet.

Do not generate step definition code yourself. Instead, focus on providing clear explanations of the behavior and context to guide the developer in their implementation. Just answer the following questions shortly and clearly:
What is the role of this step with the BDD test.
What is the intended behavior expressed by this step?
"""
)
async def run_behavior_interpreter(state: BDDState, runtime: ToolRuntime[GroundTruthType]):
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
    context_schema=GroundTruthType,
    system_prompt="""
You are a BDD retriever that analyzes Behavior-driven Development (BDD) context to help generate glue code from a Gherkin step.
You have access to the following tools to assist you:
- semantic_search_gherkin_steps: Search for similar Gherkin steps in the project to find reusable behavior implementations.
- semantic_search_step_definitions: Search for relevant step definitions in the project to find reusable code snippets.

Return the relevant information to help generate the step definition code.
Do not generate step definition code yourself.
"""
)

@tool
async def call_bdd_retriever(request: str, runtime: ToolRuntime[GroundTruthType]):
    """Call the BDD retriever to analyze BDD context to help generate glue code from a Gherkin step."""
    logging.info(">>> calling BDD retriever")
    response = await bdd_retriever.ainvoke(
        {"messages": [HumanMessage(content=request)]},
        context = runtime.context
    )

    logging.info(
        "Message within bdd_agent\n" +
        "\n".join(m.pretty_repr() for m in response["messages"])
    )

    return response["messages"][-1].text




# ====== project_retriever  ======
project_retriever = create_agent(
    model=llm,
    tools=[
        agent_tools.get_project_structure,
        agent_tools.read_file_symbol_tree,
        agent_tools.search_symbol_by_keyword
    ],
    context_schema=GroundTruthType,
    system_prompt="""
You are a project code retriever that explores the project codebase to collect context for Behavior-driven development step definition code generation.

You have access to the following tools to assist you:
- get_project_structure: Get an overview of the project structure to understand its organization.
- read_file_symbol_tree: Read the symbol tree of a specific file to identify relevant classes and
- search_symbol_by_keyword: Search for symbols in the project by keyword to find relevant code snippets.

Return the relevant information to help generate the step definition code.
Do not generate step definition code yourself.
"""
)

@tool
async def call_project_retriever(request: str, runtime: ToolRuntime[GroundTruthType] ):
    """Call the project retriever to explore project codebase and collect context for code generation."""
    logging.info(">>> calling Project retriever")
    response = await project_retriever.ainvoke(
        {"messages": [HumanMessage(content=request)]},
        {"recursion_limit": 100},
        context = runtime.context
    )

    logging.info(
        "Message within project_agent\n" +
        "\n".join(m.pretty_repr() for m in response["messages"])
    )

    return response["messages"][-1].text




# ====== developer agent  ======
class DeveloperResponse(BaseModel):
    result: str = Field(description="The generated Java step definition code")
    reason: str = Field(description="The reasoning for the generation")

developer_agent = create_agent(
    model=llm,
    tools=[
        call_bdd_retriever,
        call_project_retriever,
    ],
    context_schema=GroundTruthType,
    system_prompt="""
You are the developer using Behavior-driven Development (BDD). You are going to write a Java step definition from a given Gherkin step. 

You can use the following tools to help you:
- call_bdd_retriever: Retrieves reusable code snippets from other steps and step definitions within the same project.
- call_project_retriever: Explores the project codebase to collect APIs relevant to the target functionality.

Make full use of the information provided by the tools above to generate Java step definition code that matches the Gherkin step. 
Try not to be exhausted. Only use the tools when necessary.
Choose the **simplest** APIs and implementations.
""",
    response_format=DeveloperResponse,
)
async def run_developer(state: BDDState, runtime: ToolRuntime[GroundTruthType]):
    response = await developer_agent.ainvoke({"messages": state["messages"]}, {"recursion_limit": 100}, context=runtime.context)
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
async def invoke_langgraph(gt: GroundTruthType, step_text: str):
    response = await bdd_helper.ainvoke(
        {"messages": [HumanMessage(content=f"Generate glue code for the step:\n{step_text}\n")]},
        context=gt
    )

    logging.info(f"Full response keys: {list(response.keys())}")
    logging.info("\n" + "\n".join(m.pretty_repr() for m in response["messages"]))

    structured_response = response.get("structured_response", None)
    return structured_response