# Clinical Agentic AI Workflow

**Repo name on GitHub:** `clinical-agentic-ai`
**Context:** Machine Learning Engineer @ Kaiser Permanente (Feb 2024 – Present)

> Case study of production work. This repo describes the system design and results — it contains no employer code or data.

> ▶ **Includes a runnable demo on synthetic data:** see [Run the demo](#run-the-demo) below.

## What it is
Autonomous agent workflows for clinical reasoning tasks, built with LangGraph and AWS Bedrock. A custom Model Context Protocol (MCP) server connects the agents to internal healthcare APIs, so multi-step data retrieval happens through tools instead of one-off prompts.

## What I built
- Agent workflows in LangGraph orchestrating multi-step clinical data retrieval
- Custom MCP server integrating internal healthcare APIs as agent tools
- Secure FastAPI / REST services connecting LLMs to internal databases and policy knowledge bases for dynamic RAG
- An agent evaluation framework benchmarking tool-call accuracy and context groundedness

## Results
- **35% reduction** in multi-step data retrieval latency
- **94% execution success rate** across clinical reasoning workflows
- **18% reduction** in hallucination errors

## Tech stack
Python · LangGraph · AWS Bedrock · MCP (Model Context Protocol) · LangChain · FastAPI · REST APIs

## Skills demonstrated
Agentic AI · Tool calling / function calling · Agent evaluation (tool-call accuracy, groundedness, hallucination reduction) · LLM systems design · Secure API integration

---

## Run the demo

[![tests](https://github.com/sai-kumar-mupparthi/clinical-agentic-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/sai-kumar-mupparthi/clinical-agentic-ai/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

> **About this demo.** The production system above is described as a case study and contains no employer code or data. This repo also includes a small, runnable demo that applies the same approach at laptop scale on **synthetic / sample data**. Its numbers come from that synthetic data and are not the production results.

```bash
pip install -r requirements-demo.txt
python agent_demo.py "Give me a summary of P003"
python agent_demo.py --eval
python agent_demo.py --tools
pytest -q
```

**Sample output**

```text
$ python agent_demo.py "Give me a summary of P003"
-> get_patient({'patient_id': 'P003'})
-> get_labs({'patient_id': 'P003'})
-> get_medications({'patient_id': 'P003'})
Synthetic Patient C, age 72, conditions: heart failure, atrial fibrillation
Latest labs: BNP 620 pg/mL (2026-10-20)
Active medications: warfarin 5 mg daily, furosemide 40 mg daily
$ python agent_demo.py --eval
tool_call_accuracy: 100%
groundedness: 100%
```

**What's inside `agent_demo.py`**

- A mock clinical API (synthetic patients, labs, medications, drug interactions)
- An MCP-style tool registry: every tool has a name, description and JSON input schema (`--tools` prints what an MCP client would see)
- An agent loop: plan -> call tools -> collect observations -> compose an answer strictly from those observations
- Safe failure: unknown patients and missing arguments come back as explicit errors, never invented data
- Agent evaluation: tool-call accuracy against expected tool sequences, and a groundedness check that every number in an answer appears in a tool result
- The planner is a deterministic router so results are reproducible; in production this node is an LLM in a LangGraph graph on AWS Bedrock
