import logging
import os
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI

import shared_states
import tools_for_llm


load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")
LOG_PATH = "logs/run_agent.log"


# set up log file
logging.basicConfig(
    filename=LOG_PATH,
    filemode='w',
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.DEBUG
)

# initialize LLM
llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

# define structured response model
class GlueCodeResponse(BaseModel):
    result: str 
    context: str
    reason: str


# build react-agent with tools
tools = [tools_for_llm.get_relevant_gherkin_steps, 
         tools_for_llm.search_gherkin_steps_from_query, 
         tools_for_llm.get_step_definition, 
         tools_for_llm.search_symbol_definition
         ]
pre_built_agent = create_react_agent(
    model=llm,
    tools=tools,
    response_format=GlueCodeResponse
)


# initialize input messages
system_message = SystemMessage(content="""
You are a BDD automation assistant. Your main task is to **generate a new Java step definition (glue code)** for the given Gherkin step.

Use the available tools **only to gather context** from the current project 
(e.g., retrieving similar Gherkin steps, existing glue codes, or related symbol definitions). 
Do NOT simply return an existing implementation.
""")
input_message = HumanMessage(content="Generate the glue code for the step 'When set custom columns for S_ResourceType:\n| S_ResourceType_ID.Identifier | OPT.TimeSlotStart | OPT.TimeSlotEnd | OPT.ChargeableQty |\n| resourceType | 12:25 | 15:00 | 10 |'.")


# Invoke
input_message = [system_message, input_message]
response = pre_built_agent.invoke({"messages": input_message})
for m in response["messages"]:
    logging.info("\n" + m.pretty_repr())


structured = response.get("structured_response")
if structured:
    logging.info(f"Structured Response:")
    logging.info(f"Result:\n{structured.result}")
    logging.info(f"Context:\n{structured.context}")
    logging.info(f"Reason:\n{structured.reason}")
else:
    logging.warning("No structured response returned.")

logging.shutdown()
