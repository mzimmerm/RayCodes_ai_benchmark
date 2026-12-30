import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Use os.environ["MY_VAR"] instead of os.getenv("")
REASON = os.environ["REQUEST_REASONING_EFFORT"]
print(REASON)

ROOT = Path(__file__).resolve().parent
INPUTS_DIR = ROOT / "inputs"
OUTPUTS_DIR = ROOT / "outputs"
REPORT_PATH = OUTPUTS_DIR / "generation_benchmark_report.md"

GGUF_PATH = ROOT / os.environ["EMBEDDED_ENGINE_GGUF_PATH"]

print("path", GGUF_PATH)