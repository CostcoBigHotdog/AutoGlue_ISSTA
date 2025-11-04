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
        agent_tools.semantic_search_similar_steps,
        agent_tools.look_up_step_definition
    ],
    context_schema=GroundTruthType,
    system_prompt="""You are a *BDD Context Analyzer and Collector*.

Goal:
Understand the given Gherkin step from a BDD perspective and infer its purpose/role in the scenario. Only when there is a **strongly related** or **strongly similar** reference, return that step and glue-code snippets. Otherwise, focus on reasoning about intent; do not return weak matches.

How you work
1) Analyze the target step by determining its purpose and the background context in which it executes.
2) When analyzing relevant steps, only include strong relevant steps as references. Otherwise, ignore it.
3) Before looking up glue code, briefly reason why the step seems strongly relevant. Then selectively inspect glue code for useful ideas. Extract only what helps generation; Keep the number minimal.

Return:
- **Step intent & task**: Analyze the target step by determining its purpose and the background context in which it executes.
- **Useful contexts**: including the Gherkin steps and their corresponding glue code snippets.

Hard constraints:
- Do **not** enumerate or scan all steps; be selective and use minimal effort.
- Do **not** generate the final Java glue code.
- Do **not** return weak/tenuous matches—omit them entirely.
"""
    # response_format=BDDAgentResponse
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
- inspect a file's symbol tree (classes, methods, fields)
- retrieve source code of a specific symbol

Your workflow:
1. Start from the project structure.
   - Look for file structure in the project and evaluate potential relevance.
2. For a file that seems potentially helpful:
   - use the symbol tree tool to inspect classes and methods within the file.
   - evaluate if any symbols (classes / methods / fields) seem relevant to generating the target glue code.
3. For a symbol you consider relevant:
   - briefly reason WHY it might be relevant
   - then use the tool to retrieve its actual code (definition)
   - return the **full code snippet** of relevant symbol as the collected context.

Hard constraints:
- DO NOT scan or iterate through the entire project.
- DO NOT generate glue code.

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
The final output must be a complete Java method — no pseudocode.

You coordinate two autonomous agents:

1) **BDD Context Analyzer (`bdd_agent`)**
   - Understands the user's Gherkin step (intent, role, data flow)
   - Retrieves strongly relevant BDD artifacts (same feature/scenario or strong semantic match)
   - If helpful, inspects related step definitions and extracts reusable patterns

2) **Project Explorer (`project_agent`)**
   - Explores the codebase structure
   - Locates relevant classes, symbols, utilities, helper methods
   - Retrieves real code snippets that can be reused
   - Acts *proactively* based on the goal (NOT passive search)

Workflow:
- First call `bdd_agent` to understand BDD intent and gather references
- Then call `project_agent` to gather project-specific implementation context
- Use these insights to produce the final Java glue code

Rules:
- Prefer reusing existing patterns, helpers, and utilities in the project
- The final answer must return ONLY the Java method + a short reason/context section
- No placeholders. No pseudocode. Only compilable Java code.
""",
    response_format=GlueCodeResponse,
)
