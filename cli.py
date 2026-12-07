"""Command-line usage:

    python cli.py --data data/messy_churn.csv --objective "Predict customer churn"
"""

import argparse

from config import settings
from graph import run_agent


def main():
    parser = argparse.ArgumentParser(description="Agentic Data Scientist")
    parser.add_argument("--data", required=True, help="Path to the CSV file")
    parser.add_argument("--objective", required=True, help="Natural-language objective")
    parser.add_argument("--model", default=settings.llm_model)
    parser.add_argument("--backend", default=settings.llm_backend, choices=["ollama", "openai_compat"])
    parser.add_argument("--base-url", default=settings.llm_base_url)
    parser.add_argument("--sandbox", default=settings.sandbox_mode, choices=["docker", "local"])
    parser.add_argument("--max-retries", type=int, default=settings.max_retries)
    args = parser.parse_args()

    settings.llm_model = args.model
    settings.llm_backend = args.backend
    settings.llm_base_url = args.base_url
    settings.sandbox_mode = args.sandbox
    settings.max_retries = args.max_retries

    def on_update(node, update):
        for line in update.get("logs", []):
            print(line, flush=True)

    final = run_agent(args.data, args.objective, on_update)
    print("\nStatus :", final.get("final_status"))
    print("Report :", final.get("report_path"))


if __name__ == "__main__":
    main()
