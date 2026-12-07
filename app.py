"""Streamlit front-end:  streamlit run app.py"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from config import settings
from graph import run_agent
from sandbox import build_image, image_exists

st.set_page_config(page_title="Agentic Data Scientist", page_icon="🔬", layout="wide")
st.title("🔬 Agentic Data Scientist")
st.caption(
    "Upload a messy CSV and describe your goal. The agent plans, writes Python, runs it in a "
    "Docker sandbox, fixes its own errors, trains several models and writes a PDF report."
)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    backends = ["ollama", "openai_compat"]
    settings.llm_backend = st.selectbox(
        "LLM backend", backends, index=backends.index(settings.llm_backend)
    )
    settings.llm_model = st.text_input("Model", settings.llm_model)
    settings.llm_base_url = st.text_input("LLM base URL", settings.llm_base_url)
    settings.max_retries = st.slider("Max debug attempts per stage", 1, 8, settings.max_retries)

    modes = ["docker", "local"]
    settings.sandbox_mode = st.selectbox(
        "Code execution", modes, index=modes.index(settings.sandbox_mode)
    )
    if settings.sandbox_mode == "local":
        st.warning("Local mode runs generated code on your machine WITHOUT isolation.")
    else:
        if image_exists():
            st.success("Sandbox image ready")
        else:
            st.info("Sandbox image not built yet (it is built automatically on the first run).")
        if st.button("Build / refresh sandbox image"):
            with st.spinner("Building Docker image..."):
                ok, msg = build_image()
            st.success("Image built") if ok else st.error(msg)


# ------------------------------------------------------------------ results
def show_results(final: dict):
    status = final.get("final_status")
    if status == "success":
        st.success("Analysis completed successfully.")
    else:
        st.error("The agent could not finish all stages. Partial results are shown below.")
        if final.get("stderr"):
            with st.expander("Last error"):
                st.code(final["stderr"])

    workdir = Path(final["workdir"])
    out = workdir / "output"
    tab_res, tab_fig, tab_code, tab_plan = st.tabs(["📊 Results", "🖼️ Figures", "🧾 Code", "🗺️ Plan"])

    with tab_res:
        st.write(f"**Objective:** {final['objective']}")
        st.write(
            f"**Target:** `{final.get('target')}`  |  **Task:** {final.get('task_type')}"
        )
        metrics_file = out / "metrics.json"
        if metrics_file.exists():
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            rows = []
            for m in metrics.get("models", []):
                row = {"Model": m.get("name"), "CV mean": m.get("cv_mean"), "CV std": m.get("cv_std")}
                row.update(m.get("test") or {})
                rows.append(row)
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
            st.write(f"🏆 **Best model:** {metrics.get('best_model')}")
        report = final.get("report_path")
        if report and Path(report).exists():
            st.download_button(
                "⬇️ Download PDF report",
                data=Path(report).read_bytes(),
                file_name="report.pdf",
                mime="application/pdf",
            )
        clean = out / "clean.csv"
        if clean.exists():
            st.download_button(
                "⬇️ Download cleaned CSV",
                data=clean.read_bytes(),
                file_name="clean.csv",
                mime="text/csv",
            )

    with tab_fig:
        figures = sorted((out / "figures").glob("*.png"))
        if not figures:
            st.info("No figures were produced.")
        for i in range(0, len(figures), 2):
            cols = st.columns(2)
            for col, fig in zip(cols, figures[i : i + 2]):
                col.image(str(fig), caption=fig.stem.replace("_", " "))

    with tab_code:
        for stage in ("clean", "model"):
            script = workdir / f"script_{stage}.py"
            if script.exists():
                with st.expander(f"Generated code - {stage} stage"):
                    st.code(script.read_text(encoding="utf-8"), language="python")

    with tab_plan:
        st.text(final.get("plan", ""))


# ------------------------------------------------------------------ main
uploaded = st.file_uploader("CSV dataset", type=["csv"])
objective = st.text_input("Objective", placeholder="e.g. Predict customer churn")
run = st.button(
    "🚀 Run agent", type="primary", disabled=not (uploaded and objective.strip())
)

if run:
    upload_dir = Path(settings.runs_dir) / "_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    data_path = upload_dir / uploaded.name
    data_path.write_bytes(uploaded.getvalue())

    with st.status("Agent is working...", expanded=True) as status:

        def on_update(node, update):
            for line in update.get("logs", []):
                st.write(line)

        try:
            final = run_agent(str(data_path), objective.strip(), on_update)
        except Exception as exc:  # e.g. LLM server not running
            status.update(label="Agent crashed", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
            st.info(
                "Check that the LLM server is running (e.g. `ollama serve` and "
                f"`ollama pull {settings.llm_model}`) and that Docker is available."
            )
            st.stop()
        ok = final.get("final_status") == "success"
        status.update(label="Done" if ok else "Finished with errors", state="complete" if ok else "error")
    st.session_state["final"] = final

if "final" in st.session_state:
    show_results(st.session_state["final"])
