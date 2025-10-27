import logging
import os

from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI

import shared_states
from utils import tools_for_llm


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
    model="openai/gpt-5-mini",
    api_key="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",
    base_url="https://openrouter.ai/api/v1"
)


# build react-agent with tools
tools = [tools_for_llm.get_relevant_gherkin_steps, 
         tools_for_llm.search_gherkin_steps_from_query, 
         tools_for_llm.get_step_definition, 
         tools_for_llm.search_symbol_definition
         ]
pre_built_agent = create_react_agent(llm, tools=tools)


# initialize input messages
system_message = SystemMessage(content="You are a BDD assistant helping generate step definitions from given Gherkin steps. Use tools to explore code context. Return the relevant code snippets as context.")
input_message = HumanMessage(content="Generate the glue code for the step 'When set custom columns for S_ResourceType:\n| S_ResourceType_ID.Identifier | OPT.TimeSlotStart | OPT.TimeSlotEnd | OPT.ChargeableQty |\n| resourceType | 12:25 | 15:00 | 10 |'.")


# Invoke
messages = [system_message, input_message]
messages = pre_built_agent.invoke({"messages": messages})
for m in messages["messages"]:
    logging.info("\n" + m.pretty_repr())

logging.shutdown()
