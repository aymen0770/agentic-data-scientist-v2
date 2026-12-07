"""Global settings. Every value can be overridden with an environment variable
(or from the Streamlit sidebar / CLI flags, which mutate the `settings` object)."""

import os
from dataclasses import dataclass


@dataclass
class Settings:
    # --- LLM (open-source, Qwen2.5-Coder served locally) ---
    # "ollama"        -> local Ollama server (default)
    # "openai_compat" -> any OpenAI-compatible server (vLLM, llama.cpp, HF TGI...)
    llm_backend: str = os.getenv("LLM_BACKEND", "ollama")
    llm_model: str = os.getenv("LLM_MODEL", "qwen2.5-coder:7b")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:11434")
    llm_api_key: str = os.getenv("LLM_API_KEY", "not-needed")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    llm_num_ctx: int = int(os.getenv("LLM_NUM_CTX", "16384"))

    # --- Agent loop ---
    max_retries: int = int(os.getenv("MAX_RETRIES", "4"))  # debug attempts per stage

    # --- Sandbox ---
    # "docker" -> isolated container (recommended)
    # "local"  -> plain subprocess on the host (development only, NOT isolated)
    sandbox_mode: str = os.getenv("SANDBOX_MODE", "docker")
    sandbox_image: str = os.getenv("SANDBOX_IMAGE", "ads-sandbox:latest")
    sandbox_timeout: int = int(os.getenv("SANDBOX_TIMEOUT", "600"))  # seconds
    sandbox_memory: str = os.getenv("SANDBOX_MEMORY", "2g")
    sandbox_cpus: str = os.getenv("SANDBOX_CPUS", "2")

    # --- Output ---
    runs_dir: str = os.getenv("RUNS_DIR", "runs")


settings = Settings()
