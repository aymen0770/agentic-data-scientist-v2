"""LangGraph state machine of the Agentic Data Scientist.

    profile_data -> make_plan -> write_code -> execute_code --ok(clean)--> advance_stage -> write_code
                                                   |                                            (model stage)
                                                   |--fail & retries left--> debug_code -> execute_code
                                                   |--ok(model) / give up--> make_report -> END
"""

import csv
import json
import operator
import shutil
from datetime import datetime
from pathlib import Path
from typing import Annotated, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

import prompts
from config import settings
from llm import ask, extract_code, extract_json
from report import build_report
from sandbox import run_script


class AgentState(TypedDict, total=False):
    # inputs
    dataset_path: str
    objective: str
    workdir: str
    max_retries: int
    # dataset understanding
    csv_sep: str
    csv_enc: str
    read_hint: str
    columns: list
    profile: str
    # planning
    target: str
    task_type: str
    plan: str
    # code loop
    stage: str          # "clean" -> "model"
    code: str
    stdout: str
    stderr: str
    ok: bool
    retries: int
    # outputs
    final_status: str   # "success" | "failed"
    report_path: str
    logs: Annotated[list, operator.add]


# =========================================================================== helpers
def _detect_format(path: Path):
    """Detect encoding and delimiter of a messy CSV."""
    raw = Path(path).read_bytes()
    encoding, text = "latin-1", ""
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(enc)
            encoding = enc
            break
        except UnicodeDecodeError:
            continue
    try:
        sep = csv.Sniffer().sniff(text[:5000], delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    return encoding, sep


def _load_df(state: AgentState) -> pd.DataFrame:
    return pd.read_csv(
        Path(state["workdir"]) / "data.csv",
        sep=state["csv_sep"],
        encoding=state["csv_enc"],
        low_memory=False,
    )


def _build_profile(df: pd.DataFrame) -> str:
    lines = [
        f"Rows: {len(df)}, Columns: {df.shape[1]}",
        f"Exact duplicate rows: {int(df.duplicated().sum())}",
        "",
        "Columns (name | dtype | missing | unique | examples):",
    ]
    for col in list(df.columns)[:60]:
        examples = list(df[col].dropna().astype(str).unique()[:4])
        lines.append(
            f"- {col} | {df[col].dtype} | {int(df[col].isna().sum())} | "
            f"{df[col].nunique(dropna=True)} | {examples}"
        )
    if df.shape[1] > 60:
        lines.append(f"... ({df.shape[1] - 60} more columns not shown)")
    lines += ["", "First 5 rows:", df.head(5).to_string(max_colwidth=25)]
    return "\n".join(lines)


def _resolve_target(candidate: str, columns: list, objective: str) -> str:
    stripped = {str(c).strip().lower(): str(c).strip() for c in columns}
    if candidate and candidate.strip().lower() in stripped:
        return stripped[candidate.strip().lower()]
    obj = objective.lower()
    for key, original in stripped.items():  # a column name is mentioned in the objective
        if key and key in obj:
            return original
    return str(columns[-1]).strip()


def _sanity_task(df: pd.DataFrame, target: str, task: str) -> str:
    """Make sure the task type is coherent with the target column."""
    col = next((c for c in df.columns if str(c).strip() == target), None)
    if col is None:
        return task if task in ("classification", "regression") else "classification"
    numeric = pd.to_numeric(df[col], errors="coerce")
    is_numeric = numeric.notna().mean() > 0.9
    if not is_numeric:
        return "classification"
    if task not in ("classification", "regression"):
        return "regression" if numeric.nunique() > 20 else "classification"
    if task == "classification" and numeric.nunique() > 20:
        return "regression"
    return task


def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _requirements(state: AgentState) -> str:
    template = prompts.CLEAN_USER if state["stage"] == "clean" else prompts.MODEL_USER
    return prompts.fill(
        template,
        OBJECTIVE=state["objective"],
        TARGET=state["target"],
        TASK=state["task_type"],
        PLAN=state["plan"],
        PROFILE=state["profile"],
        READ_HINT=state["read_hint"],
    )


def _save_code(state: AgentState, code: str) -> None:
    workdir = Path(state["workdir"])
    (workdir / "script.py").write_text(code, encoding="utf-8")
    (workdir / f"script_{state['stage']}.py").write_text(code, encoding="utf-8")


def _validate(state: AgentState) -> str:
    """Check the outputs promised by the prompt contract. Returns '' if fine."""
    out = Path(state["workdir"]) / "output"
    if state["stage"] == "clean":
        for name in ("clean.csv", "eda.json"):
            if not (out / name).exists():
                return f"Validation failed: output/{name} was not created."
        try:
            json.loads((out / "eda.json").read_text(encoding="utf-8"))
            clean = pd.read_csv(out / "clean.csv")
        except Exception as exc:
            return f"Validation failed: could not read cleaned outputs ({exc})."
        if state["target"] not in [str(c).strip() for c in clean.columns]:
            return f"Validation failed: clean.csv must contain the target column '{state['target']}'."
        if len(clean) < 10:
            return "Validation failed: clean.csv has fewer than 10 rows (cleaning removed too much data)."
        return ""

    metrics_path = out / "metrics.json"
    if not metrics_path.exists():
        return "Validation failed: output/metrics.json was not created."
    metrics = _read_json(metrics_path)
    models = metrics.get("models")
    if not isinstance(models, list) or not models:
        return "Validation failed: metrics.json must contain a non-empty 'models' list."
    if not metrics.get("best_model"):
        return "Validation failed: metrics.json must contain 'best_model'."
    if not any(isinstance(m, dict) and m.get("test") for m in models):
        return "Validation failed: no model produced test metrics (all models failed)."
    return ""


# =========================================================================== nodes
def profile_node(state: AgentState):
    workdir = Path(state["workdir"])
    (workdir / "output" / "figures").mkdir(parents=True, exist_ok=True)
    shutil.copy(state["dataset_path"], workdir / "data.csv")

    enc, sep = _detect_format(workdir / "data.csv")
    df = pd.read_csv(workdir / "data.csv", sep=sep, encoding=enc, low_memory=False)
    hint = f'pd.read_csv("data.csv", sep={sep!r}, encoding={enc!r}, low_memory=False)'
    return {
        "csv_sep": sep,
        "csv_enc": enc,
        "read_hint": hint,
        "columns": [str(c) for c in df.columns],
        "profile": _build_profile(df),
        "stage": "clean",
        "logs": [f"[profile] {len(df)} rows x {df.shape[1]} columns (encoding={enc}, sep={sep!r})"],
    }


def plan_node(state: AgentState):
    answer = ask(
        prompts.PLANNER_SYSTEM,
        prompts.fill(prompts.PLANNER_USER, OBJECTIVE=state["objective"], PROFILE=state["profile"]),
    )
    data = extract_json(answer) or {}
    target = _resolve_target(str(data.get("target", "")), state["columns"], state["objective"])
    task = _sanity_task(_load_df(state), target, str(data.get("task_type", "")).lower())

    steps = data.get("plan")
    if not isinstance(steps, list) or not steps:
        steps = [
            "Exploratory data analysis",
            "Clean the data (placeholders, types, duplicates, missing values, outliers)",
            "Train several models with cross-validation",
            "Evaluate on a held-out test set and pick the best model",
            "Generate the PDF report",
        ]
    plan = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps))
    return {
        "target": target,
        "task_type": task,
        "plan": plan,
        "logs": [f"[plan] target='{target}', task={task}, {len(steps)} steps"],
    }


def write_code_node(state: AgentState):
    stage = state["stage"]
    code = extract_code(ask(prompts.CODER_SYSTEM, _requirements(state)))
    _save_code(state, code)
    return {
        "code": code,
        "retries": 0,
        "ok": False,
        "stderr": "",
        "logs": [f"[{stage}] script generated ({len(code.splitlines())} lines)"],
    }


def debug_node(state: AgentState):
    stage = state["stage"]
    error = (state.get("stderr") or "").strip() or "Unknown error"
    user = prompts.fill(
        prompts.DEBUG_USER,
        STAGE=stage,
        REQUIREMENTS=_requirements(state),
        CODE=state["code"],
        ERROR=error[-3500:],
    )
    code = extract_code(ask(prompts.CODER_SYSTEM, user))
    _save_code(state, code)
    attempt = state.get("retries", 0) + 1
    return {
        "code": code,
        "retries": attempt,
        "logs": [f"[{stage}] debugger produced a fix (attempt {attempt}/{state['max_retries']})"],
    }


def execute_node(state: AgentState):
    stage = state["stage"]
    workdir = Path(state["workdir"])
    out = workdir / "output"
    # remove stale deliverables so a previous attempt can never fake a success
    for name in ("clean.csv", "eda.json") if stage == "clean" else ("metrics.json",):
        (out / name).unlink(missing_ok=True)

    result = run_script(workdir)
    ok, stderr = result.ok, result.stderr
    if ok:
        problem = _validate(state)
        if problem:
            ok = False
            stderr = (stderr + "\n" if stderr else "") + problem

    if ok:
        log = f"[{stage}] execution succeeded in the sandbox"
    else:
        last = (stderr.strip().splitlines() or ["unknown error"])[-1][:200]
        log = f"[{stage}] execution FAILED: {last}"
    return {"ok": ok, "stdout": result.stdout, "stderr": stderr, "logs": [log]}


def advance_node(state: AgentState):
    return {
        "stage": "model",
        "retries": 0,
        "ok": False,
        "stderr": "",
        "logs": ["[clean] stage complete -> starting modeling stage"],
    }


def report_node(state: AgentState):
    workdir = Path(state["workdir"])
    out = workdir / "output"
    eda = _read_json(out / "eda.json")
    metrics = _read_json(out / "metrics.json")
    success = bool(state.get("ok")) and state.get("stage") == "model"

    narrative = ""
    if success:
        try:
            narrative = ask(
                prompts.REPORT_SYSTEM,
                prompts.fill(
                    prompts.REPORT_USER,
                    OBJECTIVE=state["objective"],
                    EDA=json.dumps(eda)[:3000],
                    METRICS=json.dumps(metrics)[:4000],
                ),
            )
        except Exception:
            narrative = ""

    codes = {}
    for stage_name in ("clean", "model"):
        path = workdir / f"script_{stage_name}.py"
        if path.exists():
            codes[stage_name] = path.read_text(encoding="utf-8")

    report_path = out / "report.pdf"
    build_report(
        path=report_path,
        objective=state["objective"],
        success=success,
        profile=state.get("profile", ""),
        plan=state.get("plan", ""),
        eda=eda,
        metrics=metrics,
        narrative=narrative,
        figures=sorted((out / "figures").glob("*.png")),
        codes=codes,
        error=state.get("stderr", ""),
        stage=state.get("stage", ""),
    )
    status = "success" if success else "failed"
    return {
        "report_path": str(report_path),
        "final_status": status,
        "logs": [f"[report] PDF written to {report_path} (status: {status})"],
    }


# =========================================================================== routing
def route_after_execute(state: AgentState) -> str:
    if state.get("ok"):
        return "advance_stage" if state["stage"] == "clean" else "make_report"
    if state.get("retries", 0) < state.get("max_retries", settings.max_retries):
        return "debug_code"
    return "make_report"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("profile_data", profile_node)
    graph.add_node("make_plan", plan_node)
    graph.add_node("write_code", write_code_node)
    graph.add_node("execute_code", execute_node)
    graph.add_node("debug_code", debug_node)
    graph.add_node("advance_stage", advance_node)
    graph.add_node("make_report", report_node)

    graph.add_edge(START, "profile_data")
    graph.add_edge("profile_data", "make_plan")
    graph.add_edge("make_plan", "write_code")
    graph.add_edge("write_code", "execute_code")
    graph.add_conditional_edges(
        "execute_code",
        route_after_execute,
        {
            "advance_stage": "advance_stage",
            "debug_code": "debug_code",
            "make_report": "make_report",
        },
    )
    graph.add_edge("advance_stage", "write_code")
    graph.add_edge("debug_code", "execute_code")
    graph.add_edge("make_report", END)
    return graph.compile()


def run_agent(dataset_path: str, objective: str, on_update=None) -> dict:
    """Run the whole agent. `on_update(node_name, update_dict)` is called after every node."""
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    workdir = (Path(settings.runs_dir) / run_id).resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    state: AgentState = {
        "dataset_path": str(dataset_path),
        "objective": objective,
        "workdir": str(workdir),
        "max_retries": settings.max_retries,
        "retries": 0,
        "ok": False,
        "logs": [],
    }
    final = dict(state)
    graph = build_graph()
    for update in graph.stream(state, config={"recursion_limit": 100}, stream_mode="updates"):
        for node, upd in update.items():
            if on_update:
                on_update(node, upd)
            for key, value in upd.items():
                if key != "logs":
                    final[key] = value
    return final
