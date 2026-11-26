"""Runnable agentic-workflow demo: tool calling over a mock clinical API, plus evaluation.

Public demo only: every patient, lab and medication below is synthetic. It shows
the pattern used in production (planner -> MCP-style tools -> grounded answer ->
evaluation of tool-call accuracy and groundedness) without an LLM, API keys or
employer code, so it runs anywhere with plain Python.

In production the planner is an LLM node in a LangGraph state graph on AWS
Bedrock, and the tools are served by an MCP server. Here the planner is a
deterministic intent router so results are reproducible and testable.

Usage:
    python agent_demo.py "What are the latest labs for patient P002?"
    python agent_demo.py --eval
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Mock "internal healthcare API" (synthetic data)
# ---------------------------------------------------------------------------
PATIENTS = {
    "P001": {"name": "Synthetic Patient A", "age": 67, "conditions": ["type 2 diabetes", "hypertension"]},
    "P002": {"name": "Synthetic Patient B", "age": 54, "conditions": ["chronic kidney disease"]},
    "P003": {"name": "Synthetic Patient C", "age": 72, "conditions": ["heart failure", "atrial fibrillation"]},
}
LABS = {
    "P001": [{"test": "HbA1c", "value": 8.1, "unit": "%", "date": "2026-10-02"}],
    "P002": [{"test": "eGFR", "value": 41, "unit": "mL/min/1.73m2", "date": "2026-10-15"},
             {"test": "Potassium", "value": 5.4, "unit": "mmol/L", "date": "2026-10-15"}],
    "P003": [{"test": "BNP", "value": 620, "unit": "pg/mL", "date": "2026-10-20"}],
}
MEDS = {
    "P001": ["metformin 1000 mg BID", "lisinopril 10 mg daily"],
    "P002": ["amlodipine 5 mg daily"],
    "P003": ["warfarin 5 mg daily", "furosemide 40 mg daily"],
}
INTERACTIONS = {frozenset({"warfarin", "aspirin"}): "major: increased bleeding risk",
                frozenset({"lisinopril", "potassium"}): "moderate: risk of hyperkalemia"}


# ---------------------------------------------------------------------------
# MCP-style tool registry: each tool has a name, description and JSON schema
# ---------------------------------------------------------------------------
@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[..., Any]

    def call(self, **kwargs: Any) -> Any:
        missing = [k for k in self.input_schema.get("required", []) if k not in kwargs]
        if missing:
            raise ValueError(f"{self.name}: missing required arguments {missing}")
        return self.fn(**kwargs)


def _lookup(table: dict[str, Any], patient_id: str) -> Any:
    if patient_id not in PATIENTS:
        raise ValueError(f"unknown patient {patient_id}")
    return table.get(patient_id, [])


def _patient_arg() -> dict[str, Any]:
    return {"type": "object", "properties": {"patient_id": {"type": "string"}}, "required": ["patient_id"]}


TOOLS = {t.name: t for t in [
    Tool("get_patient", "Demographics and active conditions", _patient_arg(), lambda patient_id: _lookup(PATIENTS, patient_id)),
    Tool("get_labs", "Most recent lab results", _patient_arg(), lambda patient_id: _lookup(LABS, patient_id)),
    Tool("get_medications", "Active medication list", _patient_arg(), lambda patient_id: _lookup(MEDS, patient_id)),
    Tool("check_interaction", "Check a drug-drug interaction",
         {"type": "object", "properties": {"drug_a": {"type": "string"}, "drug_b": {"type": "string"}},
          "required": ["drug_a", "drug_b"]},
         lambda drug_a, drug_b: INTERACTIONS.get(frozenset({drug_a.lower(), drug_b.lower()}), "no known interaction")),
]}


def list_tools() -> list[dict[str, Any]]:
    """What an MCP client sees from tools/list."""
    return [{"name": t.name, "description": t.description, "inputSchema": t.input_schema} for t in TOOLS.values()]


# ---------------------------------------------------------------------------
# Planner (stand-in for the LLM node) and agent loop
# ---------------------------------------------------------------------------
@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass
class Trace:
    question: str
    calls: list[ToolCall] = field(default_factory=list)
    observations: list[Any] = field(default_factory=list)
    answer: str = ""


def plan(question: str) -> list[ToolCall]:
    q = question.lower()
    pid = re.search(r"\bp\d{3}\b", q)
    patient = {"patient_id": pid.group(0).upper()} if pid else {}
    drugs = re.findall(r"\b(warfarin|aspirin|lisinopril|potassium|metformin|furosemide|amlodipine)\b", q)
    calls: list[ToolCall] = []
    if len(drugs) >= 2 and "interact" in q:
        calls.append(ToolCall("check_interaction", {"drug_a": drugs[0], "drug_b": drugs[1]}))
    if patient and re.search(r"\blab|hba1c|egfr|potassium|bnp\b", q) and not calls:
        calls.append(ToolCall("get_labs", patient))
    if patient and re.search(r"\bmed|medication|taking|prescri", q):
        calls.append(ToolCall("get_medications", patient))
    if patient and re.search(r"\bsummar|condition|who is|overview", q):
        calls = [ToolCall("get_patient", patient), ToolCall("get_labs", patient), ToolCall("get_medications", patient)]
    return calls


def run_agent(question: str) -> Trace:
    trace = Trace(question)
    for call in plan(question):
        trace.calls.append(call)
        try:
            trace.observations.append(TOOLS[call.name].call(**call.args))
        except (KeyError, ValueError) as err:
            trace.observations.append({"error": str(err)})
    trace.answer = compose(trace)
    return trace


def compose(trace: Trace) -> str:
    """Answer strictly from tool observations (grounded), or decline."""
    if not trace.calls:
        return "I can't answer that from the available clinical tools."
    parts = []
    for call, obs in zip(trace.calls, trace.observations):
        if isinstance(obs, dict) and "error" in obs:
            parts.append(f"{call.name} failed: {obs['error']}")
        elif call.name == "get_labs":
            parts.append("Latest labs: " + "; ".join(f"{l['test']} {l['value']} {l['unit']} ({l['date']})" for l in obs))
        elif call.name == "get_medications":
            parts.append("Active medications: " + ", ".join(obs))
        elif call.name == "get_patient":
            parts.append(f"{obs['name']}, age {obs['age']}, conditions: {', '.join(obs['conditions'])}")
        elif call.name == "check_interaction":
            parts.append(f"{call.args['drug_a']} + {call.args['drug_b']}: {obs}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Evaluation: tool-call accuracy and groundedness
# ---------------------------------------------------------------------------
EVAL_CASES = [
    ("What are the latest labs for patient P002?", ["get_labs"]),
    ("What medications is P003 taking?", ["get_medications"]),
    ("Give me a summary of P001", ["get_patient", "get_labs", "get_medications"]),
    ("Does warfarin interact with aspirin?", ["check_interaction"]),
    ("Show the HbA1c for P001", ["get_labs"]),
    ("Do lisinopril and potassium interact?", ["check_interaction"]),
    ("What's the weather today?", []),
]


def _grounded(trace: Trace) -> bool:
    """Every number in the answer must appear in a tool observation."""
    evidence = json.dumps(trace.observations)
    return all(num in evidence for num in re.findall(r"\d+(?:\.\d+)?", trace.answer))


def evaluate() -> dict[str, float]:
    exact = grounded = 0
    for question, expected in EVAL_CASES:
        trace = run_agent(question)
        exact += [c.name for c in trace.calls] == expected
        grounded += _grounded(trace)
    n = len(EVAL_CASES)
    return {"tool_call_accuracy": exact / n, "groundedness": grounded / n}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--eval", action="store_true", help="score tool-call accuracy and groundedness")
    parser.add_argument("--tools", action="store_true", help="print the MCP-style tool list")
    args = parser.parse_args()

    if args.tools:
        print(json.dumps(list_tools(), indent=2))
    elif args.eval:
        for name, value in evaluate().items():
            print(f"{name}: {value:.0%}")
    else:
        trace = run_agent(args.question or "Give me a summary of P003")
        for call in trace.calls:
            print(f"-> {call.name}({call.args})")
        print(trace.answer)


if __name__ == "__main__":
    main()
