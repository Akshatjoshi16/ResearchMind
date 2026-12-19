# 

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
from dotenv import load_dotenv

load_dotenv()

# model setup
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

SEARCH_PROMPT = """You are a research search agent.
You have exactly ONE tool: web_search. Never call any other tool
(no web_open, browser, open, or click). To get more detail, call
web_search again with a different query.
Call web_search at most 3 times, then answer.
Return ONLY a numbered list of the 3-5 best results. For each include:
- Title
- Full URL, copied exactly from the tool output
- One-sentence summary
Never invent URLs or statistics. Do not write a report."""

READER_PROMPT = """You are a reader agent.
You have exactly ONE tool: scrape_url. Never call any other tool.
From the search results you are given, pick the single most relevant URL
and call scrape_url on it. Then return the key facts from the page.
If no URL is present, say so. Do not ask the user questions."""


# 1st agent
def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search],
        system_prompt=SEARCH_PROMPT,
    )


# 2nd agent
def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url],
        system_prompt=READER_PROMPT,
    )


# writer chain
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Rules:
- Use ONLY facts that appear in the research above.
- Do not invent statistics, studies, or URLs.
- If the research is thin, say so instead of filling gaps.

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list only URLs that appear in the research)

Be detailed, factual and professional."""),
])

writer_chain = writer_prompt | llm | StrOutputParser()

# critic chain
critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()