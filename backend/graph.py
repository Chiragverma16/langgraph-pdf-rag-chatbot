"""LangGraph workflow: chat node <-> tool node, with SQLite-backed memory."""
from __future__ import annotations

import os
import sqlite3
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from backend.config import DATA_DIR, DB_PATH
from backend.llm import get_llm
from backend.tools import tools

SYSTEM_PROMPT = (
    "You are a helpful assistant. For questions about the uploaded PDF, call the "
    "`rag_tool`. You can also use the web search, stock price, and calculator "
    "tools when helpful. If the rag_tool reports that no document is available, "
    "ask the user to upload a PDF."
)

llm_with_tools = get_llm().bind_tools(tools)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState, config=None):
    """LLM node that may answer directly or request a tool call."""
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}


# Checkpointer (persistent conversation memory)
os.makedirs(DATA_DIR, exist_ok=True)
conn = sqlite3.connect(database=DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# Graph
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)
