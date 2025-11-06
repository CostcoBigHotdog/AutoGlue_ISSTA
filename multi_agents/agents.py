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
        agent_tools.semantic_search_glue_codes
    ],
    context_schema=GroundTruthType,
    system_prompt="""You are a *BDD Context Analyzer and Collector*.

Goal:
1. Understand the intent and task of the given step.
2. Understand the **business task being executed in the whole Scenario**, not just this step:
   - Feature objective (why this test exists)
   - Scenario objective (what is being achieved end-to-end)
   - The target step's role in the scenario's workflow
3. Search and extract strongly relevant BDD artifacts to help other agent generate glue code, including:
   - Related Gherkin steps (same feature/scenario or high semantic similarity)
   - Corresponding glue code for those steps
   - Glue code snippets found directly via semantic similarity (even without a Gherkin step)

How you work:
- Get gherkin steps in same scenarios and features and understand the business task being executed in the whole Scenario and feature, and the role of current step. If you also find strong relevant steps is found, retrieve its glue code.
- Search for strongly relevant Gherkin steps across project by semantically similar). When a strong match is found, retrieve its glue code. Include minimal context — only steps/glue code that clarify the task flow or reusable patterns.
- Search for glue code snippets across the project that are semantically relevant without providing a Gherkin step. Include only those that concretely help understand **how the scenario achieves its objective**.


Return:
- **Task & intent summary**: What the feature/scenario is trying to accomplish, and how the target step contributes.
- **Useful contexts**: Include Gherkin steps and full glue codes that are directly help the target glue code generation.

Hard constraints:
- Use tools intelligently and from multiple angles.
- Be selective — do **not** dump or enumerate unrelated steps.
- Do **not** return weak or vague matches.
"""
)

@tool("bdd_agent", description="Analyze relevant BDD steps and glue code in the same project to help understand the target step and generate the glue code.")
async def call_bdd_agent(instruction: str, runtime: ToolRuntime[GroundTruthType]):
    """
    Analyze BDD context to help generate glue code from a Gherkin step.

    Args:
         query (str): A single string that may contains The Gherkin step, instruction or advice from Supervisor
    """
    logging.info(">>> calling BDD agent")
    response = await bdd_agent.ainvoke(
        {"messages": [HumanMessage(content=instruction)]},
        context = runtime.context
    )

    logging.info(
        "Message within bdd_agent\n" +
        "\n".join(m.pretty_repr() for m in response["messages"])
    )

    last_msg = response["messages"][-1]
    return last_msg.content



# ====== project_agent  ======
project_agent = create_agent(
    model=llm,
    tools=[
        agent_tools.get_project_structure,
        agent_tools.read_file_symbol_tree,
        agent_tools.look_up_symbol_definition
    ],
    context_schema=GroundTruthType,
    system_prompt="""You are a *Project Explorer Agent*. 
Your goal is to explore the project's codebase and collect **project-level technical context** that may assist another agent in generating Java step definitions (glue code) for a given Gherkin step.

You have access to tools that allow you to:
- inspect the project structure (file tree)
- inspect a file's symbol tree (classes, methods, fields) and retrieve source code of a specific symbol

Your workflow:
1. Start from the check the project files.
   - Identify multiple files that may be related to the target task.
   - Do not stop at the first promising file.

2. For each file that seems potentially helpful:
   - use the symbol tree tool to inspect classes and methods within the file.
   - evaluate whether any symbols (classes / methods / fields) relate to the target behavior.

3. Prefer **higher-level, wrapped, business-action methods** over low-level utility details.
   - If multiple files expose similar functionality, prioritize the one that contains the cleanest, more abstracted code.
   - We want “ready to use” logic, not foundational internals.

4. For a symbol you consider relevant:
   - briefly explain WHY it might be relevant
   - then use the tool to retrieve its actual code (definition)
   - return the **full code snippet** of relevant symbol as the collected context.

Hard constraints:
- Explore multiple files — do not focus on a single file unless you have compared alternatives.
- DO NOT scan or iterate exhaustively through the entire project.

When you collect enough relevant context, return the collected project context and explain how to use them to generate the target glue code.
"""
)

@tool("project_agent", description="Explore the project structure and symbol definitions to gather project-related context for generating Java step definitions.")
async def call_project_agent(instruction: str, runtime: ToolRuntime[GroundTruthType] ):
    logging.info(">>> calling Project agent")
    response = await project_agent.ainvoke(
        {"messages": [HumanMessage(content=instruction)]},
        {"recursion_limit": 100},
        context = runtime.context
    )

    logging.info(
        "Message within project_agent\n" +
        "\n".join(m.pretty_repr() for m in response["messages"])
    )

    last_msg = response["messages"][-1]
    return last_msg.content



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
    system_prompt="""You are the *Supervisor Agent* orchestrating BDD glue code generation.

Goal:
Generate the correct Java step definition (glue code) for the given Gherkin step.
The final output must be a complete, compilable Java method.

You coordinate two autonomous agents:

1) **BDD Context Analyzer (`bdd_agent`)**
   - Understands not only the target step, but the *whole task being performed*:
        • Feature objective (high-level business goal)
        • Scenario objective (end-to-end workflow)
        • Target step's role in the workflow (why this step exists)
   - Extracts task context: entities, data flow, actions required
   - Retrieves strongly relevant reference steps/glue-code if they exist

2) **Project Explorer (`project_agent`)**
   - Uses the *task context from bdd_agent* as guidance
   - Searches codebase for utilities/classes/methods that can fulfill the task
   - Finds reusable implementation, not name-based similarities

Your behavior:
- Always call `bdd_agent` first to build a clear task understanding.
- Then, based on the task understanding, give `project_agent` instructions focused on the *implementation need*, not keyword searching.
- After sufficient context is gathered, produce the final glue code.

""",
    response_format=GlueCodeResponse,
)
