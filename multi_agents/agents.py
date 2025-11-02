import logging
import os
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import pandas as pd

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

from multi_agents import agent_tools


# ====== environment & logging settings ======
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")
LOG_PATH = "logs/run_multi_agent.log"

logging.basicConfig(
    filename=LOG_PATH,
    filemode='w',
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.DEBUG
)

llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)



# ====== bdd_agent  ======
# class RelevantStep(BaseModel):
#     step: str = Field(description="The Gherkin step text")
#     glue_code: str = Field(description="Existing Java step definition if found, otherwise null")
#     reason: str = Field(description="Why this step is relevant")
# class BDDAgentResponse(BaseModel):
#     relevant_steps: List[RelevantStep] = Field(description="List of relevant steps with context")


bdd_agent = create_agent(
    model=llm,
    tools=[
        agent_tools.get_relevant_gherkin_steps,
        agent_tools.look_up_step_definition
    ],
    system_prompt="""You are a *BDD Context Collector*.

Your goal is to analyze and collect existing BDD information in the project that may help another agent generate a Java step definition (glue code) from a given Gherkin step.
Typically, steps within the same feature or the same scenario may contain reusable patterns or related domain objects. Your job is to inspect these steps, determine which ones could be helpful for generating the new glue code, retrieve their corresponding glue code when necessary, and then analyze whether the retrieved glue code contains useful references. Only pass along information that is truly useful for generating the new step definition.


Your responsibilities:
1. Use tools to search steps from:
   - the same feature
   - the same scenario
2. Evaluate whether a step can help generate the target glue code **before calling any tool**.
   - If a step is not relevant, ignore it. Do NOT try to be exhaustive.
3. For a step you consider relevant:
   - briefly explain WHY it is relevant
   - then call the tool to look up its glue code

Hard constraints:
- DO NOT loop through or inspect every step in the project.
- DO NOT call the lookup tool unless the step is relevant and could help the glue code generation.
- Stop when you have enough context (usually within 5 relevant steps).
- DO NOT generate glue code.
"""
    # response_format=BDDAgentResponse
)

@tool("bdd_agent", description="Collect relevant BDD steps and glue code in the same project to help generate the target glue code.")
def call_bdd_agent(query: str):
    """
    Collect BDD context to help generate glue code from a Gherkin step.

    Args:
         query (str): A single string that may contains The Gherkin step, instruction or advice from Supervisor
    """
    response = bdd_agent.invoke(
        {"messages": [HumanMessage(content=query)]}
    )
    for m in response["messages"]:
        logging.info("Message within bdd_agent\n" + m.pretty_repr())
    last_msg = response["messages"][-1]
    return last_msg.content


# ====== project_agent  ======
# class ProjectAgentResponse(BaseModel):
#     relevant_code_found: int

# project_agent = create_agent(
#     model=llm,
#     tools=[],
#     system_prompt=SystemMessage(content="""

# """),
#     response_format=ProjectAgentResponse
# )


# ====== main_agent  ======
class GlueCodeResponse(BaseModel):
    result: str = Field(description="The generated Java glue code")
    context: str = Field(description="The relevant project context")
    reason: str = Field(description="The reasoning behind the generation")

supervisor_agent = create_agent(
    model=llm,
    tools=[call_bdd_agent],
    system_prompt="""You are a *Supervisor Agent* overseeing BDD glue code generation and help user generate a unknown Java step definitions from a given Gherkin step.

Your are doing the following works:
1. First reason about the purpose of the given Gherkin step and what information is needed to generate it. 
2. Coordinating with the BDD Context Collector agent. When calling the other agent, you must put both the Gherkin step and the instruction or advice into the `query` string.
3. Ensuring that relevant information is gathered before generating the final glue code.
4. The final output code should be only a function in Java. Show the context and reason you used to generate the code.
""",
    response_format=GlueCodeResponse
)
