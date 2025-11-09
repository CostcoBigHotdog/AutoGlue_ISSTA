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



# ====== bdd_agent  ======
bdd_agent = create_agent(
    model=llm,
    tools=[
        agent_tools.get_gherkin_steps_in_same_scenarios_and_features,
        agent_tools.semantic_search_gherkin_steps,
        agent_tools.look_up_glue_code_for_a_given_gherkin_step,
        agent_tools.semantic_search_step_definitions
    ],
    context_schema=GroundTruthType,
    system_prompt="""You are a *BDD Context Analyzer and Collector*.

You have access to tools that allow you to:
- get all Gherkin steps within the same Scenario and Feature. You can use this to understand the overall business logic of the Scenario and the role of the target step.
- perform semantic search to find relevant Gherkin steps across the entire project.
- look up the glue code implementation for a specific Gherkin step.
- perform semantic search to find relevant step definitions implementations across the entire project.

After gathering sufficient context, return the relevant step definitions and steps to the caller agent.
"""
)

@tool
async def call_bdd_agent(request: str, runtime: ToolRuntime[GroundTruthType]):
    """Call the BDD agent to analyze BDD context to help generate glue code from a Gherkin step."""
    logging.info(">>> calling BDD agent")
    response = await bdd_agent.ainvoke(
        {"messages": [HumanMessage(content=request)]},
        context = runtime.context
    )

    logging.info(
        "Message within bdd_agent\n" +
        "\n".join(m.pretty_repr() for m in response["messages"])
    )

    return response["messages"][-1].text



# ====== project_agent  ======
project_agent = create_agent(
    model=llm,
    tools=[
        agent_tools.get_project_structure,
        agent_tools.read_file_symbol_tree,
        agent_tools.search_symbol_by_name
    ],
    context_schema=GroundTruthType,
    system_prompt="""You are a Project agent.
Your can explore the project's codebase and collect project codes that may assist another agent.

You have access to tools that allow you to:
- get all the Java files name in the project
- inspect a file's symbol tree (classes, methods, fields) and retrieve source code of a specific symbol
- search for symbols by name across the entire project and get their definitions.

Your should find the most concise api that can fulfill the requirements. Then return the relevant code snippets to the caller agent. Try to check multiple files to find the best implementation.
"""
)

@tool
async def call_project_agent(request: str, runtime: ToolRuntime[GroundTruthType] ):
    """Call the project agent to explore project codebase and collect context for code generation."""
    logging.info(">>> calling Project agent")
    response = await project_agent.ainvoke(
        {"messages": [HumanMessage(content=request)]},
        {"recursion_limit": 100},
        context = runtime.context
    )

    logging.info(
        "Message within project_agent\n" +
        "\n".join(m.pretty_repr() for m in response["messages"])
    )

    return response["messages"][-1].text




# ====== main_agent  ======
class GlueCodeResponse(BaseModel):
    result: str = Field(description="The generated Java glue code")
    context: str = Field(description="The relevant project context")
    reason: str = Field(description="The reasoning behind the generation")

supervisor_agent = create_agent(
    model=llm,
    tools=[
        call_bdd_agent,
        call_project_agent
    ],
    context_schema=GroundTruthType,
    system_prompt="""You are the *Supervisor Agent* orchestrating BDD step definition generation.

Goal:
Generate the correct Java step definition for the given Gherkin step in a Java project.
The final output must be a complete, compilable Java method.

You coordinate two sub-agents:

1. BDD agent
   - Understands the target step, and the overall business logic of the Scenario and Feature.
   - Retrieves strongly relevant reference Gherkin steps and step definitions.

2. Project agent: 
   - Searches codebase for utilities/classes/methods that can fulfill the task
   - Finds reusable implementation, not name-based similarities

Your behavior:
- Always call `bdd_agent` first to build a clear task understanding.
- After sufficient context is gathered, produce the final step definition.
""",
    response_format=GlueCodeResponse,
)
