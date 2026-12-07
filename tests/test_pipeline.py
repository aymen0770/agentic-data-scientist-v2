"""Pipeline tests with a scripted LLM (no model, no Docker needed).

They run the REAL LangGraph state machine, execute the generated scripts in a subprocess,
validate the output contract and build the PDF report.
"""

from pathlib import Path

import pytest

import graph
import make_messy_data
from config import settings
from fake_llm import make_fake_ask
from llm import extract_code, extract_json

OBJECTIVE = "Predict customer churn"


@pytest.fixture()
def messy_csv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_messy_data.main(n=600)
    monkeypatch.setattr(settings, "sandbox_mode", "local")
    monkeypatch.setattr(settings, "runs_dir", str(tmp_path / "runs"))
    monkeypatch.setattr(settings, "max_retries", 2)
    return str(tmp_path / "data" / "messy_churn.csv")


def _run(csv_path):
    logs = []
    final = graph.run_agent(csv_path, OBJECTIVE, on_update=lambda n, u: logs.extend(u.get("logs", [])))
    return final, logs


def test_full_pipeline_with_self_correction(messy_csv, monkeypatch):
    monkeypatch.setattr(graph, "ask", make_fake_ask(break_first_clean=True))
    final, logs = _run(messy_csv)

    assert final["final_status"] == "success"
    assert final["target"] == "Churn" and final["task_type"] == "classification"
    assert any("FAILED" in line for line in logs), "the broken first script should fail"
    assert any("debugger" in line for line in logs), "the debug loop should have fixed it"

    out = Path(final["workdir"]) / "output"
    for name in ("clean.csv", "eda.json", "metrics.json", "best_model.joblib", "report.pdf"):
        assert (out / name).exists(), f"missing output/{name}"
    assert (out / "report.pdf").read_bytes().startswith(b"%PDF")
    assert list((out / "figures").glob("eda_*.png")) and list((out / "figures").glob("model_*.png"))


def test_agent_gives_up_gracefully(messy_csv, monkeypatch):
    monkeypatch.setattr(graph, "ask", make_fake_ask(always_broken=True))
    final, _ = _run(messy_csv)

    assert final["final_status"] == "failed"
    assert final["retries"] == settings.max_retries
    pdf = Path(final["report_path"])
    assert pdf.exists() and pdf.read_bytes().startswith(b"%PDF")  # a report is still produced


def test_extract_code():
    assert extract_code("text\n```python\nprint(1)\n```\nbye") == "print(1)\n"
    assert extract_code("```python\nprint(2)\n").strip() == "print(2)"  # truncated fence
    assert extract_code("print(3)").strip() == "print(3)"


def test_extract_json():
    assert extract_json('blah {"a": 1} blah') == {"a": 1}
    assert extract_json("no json here") is None
