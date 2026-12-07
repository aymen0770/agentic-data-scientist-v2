"""Check that everything needed to run the agent is working:

    python check_setup.py            # run all checks
    python check_setup.py --build    # also build the Docker sandbox image if missing

Checks: Python version, LLM server + model, Docker, sandbox image, sandbox isolation
(no network) and a real code-generation round-trip through the LLM and the sandbox.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from config import settings
from llm import ask, extract_code
from sandbox import build_image, image_exists, run_script

results = []


def report(name: str, ok: bool, detail: str = ""):
    results.append(ok)
    print(f"{'✅' if ok else '❌'} {name}" + (f"  -  {detail}" if detail else ""))
    return ok


def http_json(url: str, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_python():
    ok = sys.version_info >= (3, 10)
    report("Python >= 3.10", ok, sys.version.split()[0])


def check_llm():
    try:
        if settings.llm_backend == "ollama":
            data = http_json(settings.llm_base_url.rstrip("/") + "/api/tags")
            names = [m.get("name", "") for m in data.get("models", [])]
            found = any(n == settings.llm_model or n.startswith(settings.llm_model + ":") for n in names)
            if not found:
                return report(
                    f"LLM model '{settings.llm_model}'",
                    False,
                    f"not installed. Run: ollama pull {settings.llm_model}  (installed: {names or 'none'})",
                )
            return report(f"LLM server (Ollama) + model '{settings.llm_model}'", True)
        data = http_json(
            settings.llm_base_url.rstrip("/") + "/models",
            {"Authorization": f"Bearer {settings.llm_api_key}"},
        )
        ids = [m.get("id", "") for m in data.get("data", [])]
        return report(f"LLM server (OpenAI-compatible) at {settings.llm_base_url}", True, f"{len(ids)} models listed")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return report("LLM server reachable", False, f"{exc}. Is it running?")


def check_docker(build: bool):
    if settings.sandbox_mode != "docker":
        return report("Docker sandbox", True, "skipped (SANDBOX_MODE=local, NOT isolated)")
    try:
        p = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True, text=True, timeout=20)
    except FileNotFoundError:
        return report("Docker installed", False, "docker not found in PATH")
    except subprocess.TimeoutExpired:
        return report("Docker daemon", False, "timed out")
    if p.returncode != 0:
        return report("Docker daemon running", False, "start Docker Desktop and retry")
    report("Docker daemon running", True, f"server {p.stdout.strip()}")

    if not image_exists():
        if not build:
            return report("Sandbox image", False, "missing. Run: python check_setup.py --build")
        print("   building the sandbox image (a few minutes)...")
        ok, msg = build_image()
        if not ok:
            return report("Sandbox image build", False, msg[-300:])
    return report(f"Sandbox image '{settings.sandbox_image}'", True)


ISOLATION_SCRIPT = '''
import socket, importlib
for lib in ("pandas", "numpy", "sklearn", "xgboost", "matplotlib", "seaborn", "scipy", "joblib"):
    importlib.import_module(lib)
open("libs_ok.txt", "w").write("ok")
try:
    socket.create_connection(("1.1.1.1", 53), timeout=3)
    open("network.txt", "w").write("OPEN")
except OSError:
    open("network.txt", "w").write("BLOCKED")
'''


def check_sandbox():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "script.py").write_text(ISOLATION_SCRIPT, encoding="utf-8")
        res = run_script(work)
        libs = (work / "libs_ok.txt").exists()
        report("Sandbox runs code with all required libraries", res.ok and libs, res.stderr.strip()[-200:] if not libs else "")
        if settings.sandbox_mode == "docker":
            net = (work / "network.txt").read_text() if (work / "network.txt").exists() else "?"
            report("Sandbox has NO network access", net == "BLOCKED", f"network: {net}")


def check_roundtrip():
    try:
        answer = ask(
            "You write Python code. Reply with one ```python block only.",
            "Write a script that prints the result of 21 * 2 and nothing else.",
        )
    except Exception as exc:  # noqa: BLE001
        return report("LLM generates code", False, f"{type(exc).__name__}: {exc}")
    code = extract_code(answer)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "script.py").write_text(code, encoding="utf-8")
        res = run_script(work)
    ok = res.ok and "42" in res.stdout
    report("LLM -> code -> sandbox round-trip", ok, "" if ok else (res.stderr.strip()[-200:] or res.stdout.strip()[-200:]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="build the sandbox image if missing")
    args = parser.parse_args()

    print(f"Backend: {settings.llm_backend} | model: {settings.llm_model} | sandbox: {settings.sandbox_mode}\n")
    check_python()
    llm_ok = check_llm()
    docker_ok = check_docker(args.build)
    if docker_ok:
        check_sandbox()
    if llm_ok and docker_ok:
        check_roundtrip()

    print()
    if all(results):
        print("All checks passed. You can run:  streamlit run app.py")
        sys.exit(0)
    print("Some checks failed. Fix the ❌ items above and run this script again.")
    sys.exit(1)


if __name__ == "__main__":
    main()
