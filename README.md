# Clinical Agentic AI Workflow

**Repo name on GitHub:** `clinical-agentic-ai`
**Context:** Machine Learning Engineer @ Kaiser Permanente (Feb 2024 – Present)

> Case study of production work. This repo describes the system design and results — it contains no employer code or data.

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
