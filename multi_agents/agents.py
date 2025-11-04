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
1. Understand the intent, data flow, and context of the step.
2. Search and extract strongly relevant BDD artifacts, such as:
    - Related Gherkin steps (same feature/scenario or high semantic similarity).
    - Corresponding glue code for those steps.
    - Glue code snippets found directly via semantic similarity, even if no Gherkin step is provided.

How you work:
- First, search for strongly relevant Gherkin steps (use semantic similarity or same feature/scenario).  
  When a strong match is found, retrieve its corresponding glue code.  
  Keep the extracted steps and glue code minimal — only include what directly supports context understanding.
- Then, search for glue code snippets that match semantically even if no related Gherkin step is found.  
  Include only those that provide meaningful context.
- Finally, analyze the target step: determine its intent, its purpose, and how it fits into the surrounding scenario based on the gathered information.


Return:
- **Step intent & task**: Analyze the target step by determining its purpose and the background context in which it executes.
- **Useful contexts**: Include the Gherkin steps and their corresponding glue code snippets. Include useful glue codes from direct semantic similarity search without Gherkin steps.

Hard constraints:
- Use all available tools from multiple angles to identify relevant context
- Do **not** enumerate or scan all steps; be selective and use minimal effort.
- Do **not** generate the final Java glue code.
- Do **not** return weak/tenuous matches.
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

You coordinate two autonomous agents acting *proactively* based on the goal (NOT passive search):

1) **BDD Context Analyzer (`bdd_agent`)**
   - Understands the user's Gherkin step (intent, role, data flow)
   - Retrieves strongly relevant BDD artifacts (same feature/scenario or strong semantic match)

2) **Project Explorer (`project_agent`)**
   - Explores the codebase structure
   - Locates relevant files, classes, symbols, utilities, helper methods
   - Retrieves real code snippets that can be reused

Your behavior:
- Call `bdd_agent` to understand BDD intent and gather references
- Call `project_agent` to gather project-specific implementation context
- Use your sub-agents flexibly and from multiple perspectives to maximize context discovery, not just a single search path.
- Use these insights to produce the final Java glue code.

Rules:
- Prefer reusing existing patterns, helpers, and utilities in the project
- The final answer must return ONLY the Java method + a short reason/context section
- No placeholders. No pseudocode. Only compilable Java code. Use existed code from the project.
""",
    response_format=GlueCodeResponse,
)
