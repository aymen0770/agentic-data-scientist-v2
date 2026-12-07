"""Offline demo - runs the WHOLE pipeline with NO LLM and NO Docker.

    pip install -r requirements.txt -r requirements-local.txt
    python demo_offline.py

The real LangGraph state machine, the script execution, the output-contract validation, the
self-correction loop and the PDF report generation are all exercised. The only difference to a real
run: instead of Qwen2.5-Coder, a *scripted stand-in* (tests/fake_llm.py) supplies the Python code.
The first cleaning script is deliberately broken so you can watch the debugger fix it.

The result therefore shows the pipeline and the report format, NOT the quality of LLM-written code.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tests"))

import graph  # noqa: E402
import make_messy_data  # noqa: E402
from config import settings  # noqa: E402
from fake_llm import make_fake_ask  # noqa: E402


def main():
    settings.sandbox_mode = "local"  # scripts run in a subprocess on this machine (trusted, scripted code)
    make_messy_data.main()

    graph.ask = make_fake_ask(break_first_clean=True)
    final = graph.run_agent(
        "data/messy_churn.csv",
        "Predict customer churn",
        on_update=lambda node, update: [print(line, flush=True) for line in update.get("logs", [])],
    )
    print(f"\nStatus : {final['final_status']}")
    print(f"Report : {final['report_path']}")
    print("NOTE   : code was supplied by a scripted stand-in, not by an LLM (offline demo).")


if __name__ == "__main__":
    main()
