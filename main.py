"""Gwen — 3-Workflow Production Pipeline."""

from __future__ import annotations

import os
import re
import time

from pathlib import Path

import httpx2
from llama_cpp import Llama
from openai import OpenAI
from dotenv import load_dotenv

# Call before using variables from .env
load_dotenv()

ROOT = Path(__file__).resolve().parent
INPUTS_DIR = ROOT / "inputs"
OUTPUTS_DIR = ROOT / "outputs"
REPORT_PATH = OUTPUTS_DIR / "generation_benchmark_report.md"

# Use os.environ["MY_VAR"] instead of os.getenv("")
GGUF_PATH = ROOT / os.environ["EMBEDDED_ENGINE_GGUF_PATH"]

N_CTX = int(os.environ["ENGINE_CTX"])
N_GPU_LAYERS = int(os.environ["ENGINE_GPU_LAYERS"])

SERVER_API = os.environ["EXTERNAL_SERVER_API_BASE"].strip()
SERVER_API_KEY = os.environ["EXTERNAL_SERVER_API_KEY"]
MODEL_ID = os.environ["EXTERNAL_SERVER_MODEL_ID"]
REASONING_EFFORT = os.environ["REQUEST_REASONING_EFFORT"]

def verify_runtime() -> tuple[str, object]:
    """Initialize local GGUF via llama.cpp or optional OpenAI-compatible endpoint."""
    if SERVER_API:
        # todo - get model alias from client, and check
        # if "qwen36-UD-IQ2_XXS" not in MODEL_ID and "qwen-2.5-coder-3b" not in MODEL_ID:
        #     raise RuntimeError(f"Unexpected model ID '{MODEL_ID}'. Expected one of default llama / strata models")
        # OpenAI client docs: https://www.perplexity.ai/session/eaf927dc-ea3e-4037-98c6-f088f92cb68c
        client = OpenAI(
            base_url=SERVER_API,
            api_key=SERVER_API_KEY,
            # timeout of connection in seconds
            # connection phases: can set connect, read, write, pool timeout separately
            # connect=server first conn; read=read from server;
            # write=write to server, pool=free conn from client pool
            # 4GB ~ 10 min=>7K tokens gen. So if we want chat reasoning_budget
            timeout=httpx2.Timeout(timeout=3600, connect=10.0),
            max_retries=0,
            # In client.chat.completions.create(..), the library lets you send
            #   undocumented params with 'extra_query', 'extra_body' and 'extra_headers'.
            #   Keys in 'extra_body' are merged into the top level of the JSON request body.
            #
            # resp = client.chat.completions.create(
            #     model="my-model",
            #     messages=[{"role": "user", "content": "Hi"}],
            #     extra_body={"reasoning_budget": 10000},
            # )
        )
        client.models.list()
        return "openai_client", client

    if not GGUF_PATH.exists() or GGUF_PATH.stat().st_size < 1024 * 1024:
        raise FileNotFoundError(
            f"Valid GGUF weights not found at {GGUF_PATH}. "
            "Run the 'uvx hf download' command in README.org."
        )
    # Embedded Llama can set only a limited collection of flags
    llm = Llama(
        model_path=str(GGUF_PATH),
        n_ctx=N_CTX,
        n_gpu_layers=N_GPU_LAYERS,
        offload_kqv=True, # default
        n_threads=6, # default None, maybe uses 12
        verbose=True)
    return "embedded_llama", llm


def strip_code_fences(text: str) -> str:
    """Return raw HTML when the model wraps output in markdown fences."""
    match = re.search(r"```(?:html)?\s*(<!DOCTYPE html.*?)```", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text.strip()


def create_req_wait_completion(runtime: tuple[str, object], prompt: str, src_text: str) -> tuple[str, int, float]:
    """Execute one dynamic model request and return (text, completion_tokens, seconds)."""
    mode, engine = runtime
    messages = [
        {
            "role": "system",
            "content": (
                "You are an autonomous senior frontend engineer. "
                "Return a complete, self-contained HTML file with real working JS and CSS."
            ),
        },
        # todo is SOURCE INPUT: a keyword known to models that code starts?
        {"role": "user", "content": f"{prompt}\n\nSOURCE INPUT:\n{src_text}"},
    ]
    start = time.perf_counter()
    if mode == "openai_client":
        openai_client = engine
        # todo Completions / ChatCompletion migrate to Request / Response https://developers.openai.com/api/docs/guides/migrate-to-responses?api-mode=responses
        # 'OpenAI.Chat.Completions.create('messages', model, flags) => <ChatCompletion>'.
        #   'create(..)' sends a chat request to model server, and waits for 'response'.
        # The 'response' from model server is returned by 'create(..)' as <ChatCompletion>.
        # ChatCompletion contains 'choices' array, choice 0 contains
        # 'message' from model. More precisely, model's generated answer message
        # is in ChatCompletion.choices[0].message.content.
        # Model may respond with multiple answers ordered by probability (hence choices).
        response = openai_client.chat.completions.create(  # type: ignore[attr-defined]
            model=MODEL_ID,
            messages=messages,
            # todo all requests send same values in extra_body. Make it per request
            extra_body={"reasoning_effort": REASONING_EFFORT, "reasoning_budget": 1000},
            temperature=0.2,
        )
        content = response.choices[0].message.content or ""
        tokens = getattr(response.usage, "completion_tokens", 0) or max(1, len(content) // 4)
    elif mode == "embedded_llama":
        embedded_llama = engine
        response = embedded_llama.create_chat_completion(messages=messages, temperature=0.2, max_tokens=4096)  # type: ignore[attr-defined]
        content = response["choices"][0]["message"]["content"] or ""
        tokens = response.get("usage", {}).get("completion_tokens", 0) or max(1, len(content) // 4)
    else:
        raise RuntimeError(f"Unexpected mode: Only 'openai_client' and 'embedded_llama' are allowed.")

    elapsed = time.perf_counter() - start
    return strip_code_fences(content), int(tokens), elapsed


def task_1_developer_dashboard(runtime: tuple[str, object]) -> dict:
    """Complete the starter developer analytics dashboard into a working HTML app."""
    src = INPUTS_DIR / "1_developer_dashboard_starter.html"
    if not src.exists():
        raise FileNotFoundError(f"Missing input artifact: {src}")
    prompt = (
        "Complete this starter developer analytics dashboard into a polished dark-mode "
        "single-file HTML app with working sidebar tabs, KPI cards, interactive SVG usage charts, "
        "date range toggles, recent deployments, searchable project table, and functional settings."
    )
    html, tokens, elapsed = create_req_wait_completion(runtime, prompt, src.read_text(encoding="utf-8"))
    out = OUTPUTS_DIR / "1_developer_dashboard.html"
    out.write_text(html, encoding="utf-8")
    return {"task": "Developer Dashboard", "deliverable": out.name, "tokens": tokens, "time": elapsed}


def task_2_screenshot_to_code(runtime: tuple[str, object]) -> dict:
    """Recreate the reference SaaS layout as a responsive HTML page."""
    src = INPUTS_DIR / "2_screenshot_to_code_reference.svg"
    if not src.exists():
        raise FileNotFoundError(f"Missing input artifact: {src}")
    prompt = (
        "Recreate the attached landing-page design as a working responsive single-file HTML page "
        "using semantic elements, CSS variables, and a toggle to compare the original reference."
    )
    html, tokens, elapsed = create_req_wait_completion(runtime, prompt, src.read_text(encoding="utf-8"))
    out = OUTPUTS_DIR / "2_screenshot_to_code.html"
    out.write_text(html, encoding="utf-8")
    return {"task": "Screenshot-to-Code", "deliverable": out.name, "tokens": tokens, "time": elapsed}


def task_3_finance_dashboard(runtime: tuple[str, object]) -> dict:
    """Build a personal finance dashboard with Keep/Revert/Cancel simulator from 271 CSV rows."""
    src = INPUTS_DIR / "3_finance_transactions_271.csv"
    if not src.exists():
        raise FileNotFoundError(f"Missing input artifact: {src}")
    prompt = (
        "Build a self-contained personal finance dashboard HTML app from this 271-row CSV. "
        "Validate rows, handle refunds separately, flag unusual expenses, detect recurring "
        "subscriptions with a live Keep/Revert/Cancel simulator, search/filter, and CSV export."
    )
    html, tokens, elapsed = create_req_wait_completion(runtime, prompt, src.read_text(encoding="utf-8"))
    out = OUTPUTS_DIR / "3_finance_dashboard.html"
    out.write_text(html, encoding="utf-8")
    return {"task": "271-Row Finance Dashboard", "deliverable": out.name, "tokens": tokens, "time": elapsed}


def update_benchmark_report(results: list[dict]) -> None:
    """Write modality-matched throughput metrics dynamically to outputs/generation_benchmark_report.md."""
    lines = [
        "# Benchmark Report - Qwen",
        "",
        "| Task | Deliverable | Tokens Generated | Time (sec) | Speed (tok/s) | Model Memory Footprint |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for r in results:
        speed = r["tokens"] / r["time"] if r["time"] > 0 else 0.0
        lines.append(
            f"| {r['task']} | `{r['deliverable']}` | {r['tokens']:,} | {r['time']:.2f} | "
            f"{speed:.1f} | GGUF Q4_K_M (VRAM + RAM Offload) |"
        )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


TASKS = [
    task_1_developer_dashboard,
    task_2_screenshot_to_code,
    task_3_finance_dashboard,
]


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    runtime = verify_runtime()
    results = [task_fn(runtime) for task_fn in TASKS]
    update_benchmark_report(results)
    print(f"Completed {len(results)} workflows. Report saved to {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
