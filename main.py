from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool ,wiki_tool , save_tool


load_dotenv()

######## define output schema ##########

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]



llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
parser = PydanticOutputParser(pydantic_object=ResearchResponse)          #take llm response and parse it into the ResearchResponse schema (python object)

########### simple test ############
# response = llm.invoke("Hello, how are you?")
# print(response)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a research assistant that will help generate a research report on a given topic.
        Answer the user query and use necessary tools to gather information. then output ONLY one JSON object and NOTHING ELSE.
Do NOT print the schema or any explanatory text. Do NOT use markdown fences.
        Wrap the output in the following format and provide no other text:
        {format_instructions}
        """,
    ),
    ("placeholder", "{chat_history}"),
    ("human", "{query}"),
    ("placeholder", "{agent_scratchpad}"), 
]).partial(format_instructions=parser.get_format_instructions())

#define the agent

tools = [search_tool, wiki_tool, save_tool ]
agent = create_tool_calling_agent(
    llm = llm,
    prompt = prompt,
    tools = tools
)
    
# define agent executor. verbose -> it shows thinking steps

agent_executor = AgentExecutor(agent = agent, tools =tools, verbose= True)
query = input( "how can i help you?")
row_response = agent_executor.invoke({"query": query})

#print(row_response)
structured_response = parser.parse(row_response["output"])
print(structured_response)