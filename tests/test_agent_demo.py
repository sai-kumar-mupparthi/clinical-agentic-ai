import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_demo import TOOLS, evaluate, list_tools, run_agent  # noqa: E402


def test_eval_scores():
    scores = evaluate()
    assert scores["tool_call_accuracy"] == 1.0
    assert scores["groundedness"] == 1.0


def test_tools_have_schemas():
    for tool in list_tools():
        assert tool["inputSchema"]["type"] == "object"


def test_unknown_patient_is_reported_not_invented():
    trace = run_agent("What are the latest labs for patient P999?")
    assert trace.answer == "get_labs failed: unknown patient P999"


def test_missing_argument_raises():
    try:
        TOOLS["get_labs"].call()
    except ValueError as err:
        assert "patient_id" in str(err)
    else:
        raise AssertionError("expected ValueError")
