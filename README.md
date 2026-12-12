# 🔎 ResearchAgent

A hands-on project that builds an AI research agent step by step: from a plain tool-calling loop on Groq, to a two-agent Researcher → Writer pipeline, to the same agent rebuilt as a LangGraph graph, with a Streamlit chat UI on top.

The agent searches the web, does arithmetic, checks the current date, remembers earlier questions, and is told to state only facts it got from its tools, with source links.

## ✨ Features

- **Tool-calling agent** (`groq_agent.py`): web search, calculator and current time, with a fallback chain across Groq models when one is busy or out of quota
- **Memory**: past questions are saved to `memory.json` and reloaded on the next run
- **Multi-agent pipeline** (`multi_agent.py`): a Manager sends the topic to a **Researcher** (web search only, at most 3 searches, enforced in code) and passes its notes to a **Writer** (no tools) that produces a Markdown report saved to `report.md`
- **LangGraph version** (`Langgraph_agent.py`): the same loop as a `StateGraph` with an agent node, a `ToolNode`, conditional edges, an in-memory checkpointer and message trimming
- **RAG experiments** (`rag_agent.py`, `agentic_rag.py`)
- **Streamlit chat app** (`app.py`): chat UI that shows which tools the agent used for each answer, plus a "Clear memory" button

## 🧠 How the multi-agent pipeline works

```
Topic ──▶ Manager ──▶ Researcher (web_search ×3, get_current_time) ──▶ notes
                  └──▶ Writer (no tools, notes only) ──▶ report.md
```

The prompts ask each agent to stay in its lane; the code enforces it, by giving each agent only its own tools and blocking extra searches.

## 🛠️ Tech stack

Python · Groq API · LangGraph · LangChain (`langchain-groq`) · Streamlit

## 🚀 Run it locally

```bash
git clone https://github.com/SayantanSheet/ResearchAgent.git
cd ResearchAgent
pip install groq langgraph langchain-groq streamlit python-dotenv
```

Create a `.env` file with your Groq key:

```
GROQ_API_KEY=your_key_here
```

Then run any of the versions:

```bash
streamlit run app.py          # chat UI
python multi_agent.py         # Researcher → Writer report
python Langgraph_agent.py     # LangGraph agent in the terminal
```

> Check the imports in `groq_agent.py` for the web-search package it uses, and install it too.

## 📁 Files

| File | What it is |
|---|---|
| `groq_agent.py` | Core agent loop, tools, model fallbacks and memory |
| `multi_agent.py` | Manager + Researcher + Writer pipeline |
| `Langgraph_agent.py` | The agent rebuilt as a LangGraph graph |
| `app.py` | Streamlit chat UI |
| `rag_agent.py`, `agentic_rag.py` | Retrieval-augmented generation experiments |
| `docs/` | Notes and documentation |

---

Made by [Sayantan Sheet](https://github.com/SayantanSheet)
