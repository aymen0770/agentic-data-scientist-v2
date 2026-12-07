"""Thin wrapper around the open-source LLM (Qwen2.5-Coder) + output parsers."""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from config import settings


def get_llm():
    s = settings
    if s.llm_backend == "openai_compat":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=s.llm_model,
            base_url=s.llm_base_url,
            api_key=s.llm_api_key,
            temperature=s.llm_temperature,
        )

    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=s.llm_model,
        base_url=s.llm_base_url,
        temperature=s.llm_temperature,
        num_ctx=s.llm_num_ctx,
    )


def ask(system: str, user: str) -> str:
    """Single LLM call -> plain text."""
    llm = get_llm()
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    content = response.content
    return content if isinstance(content, str) else str(content)


_CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    """Return the Python code from an LLM answer (longest fenced block)."""
    blocks = _CODE_RE.findall(text)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    # Unterminated fence (truncated answer) or no fence at all
    if "```" in text:
        tail = text.split("```", 1)[1]
        tail = re.sub(r"^(python|py)?[ \t]*\n", "", tail)
        return tail.split("```")[0].strip() + "\n"
    return text.strip() + "\n"


def extract_json(text: str):
    """Parse the first JSON object found in the text, or return None."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
