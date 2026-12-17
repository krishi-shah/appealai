"""Kaggle job: teacher rewrites with gpt-oss-20b (Apache 2.0) served by llama.cpp on the free T4 GPUs.

Inputs: the private dataset <user>/appealai-writer-prompts (pairs.jsonl, and rewrites.jsonl from an
earlier run if resuming). Output: /kaggle/working/rewrites.jsonl, one line per example, with the verified
training conversation for each letter that passed. Pushed with training/kaggle.py; settings are below.
"""

import hashlib
import json
import shutil
import subprocess
import time
import urllib.request
from collections import Counter
from pathlib import Path

LIMIT = 500  # examples to attempt in this run (pairs.jsonl order)
REASONING = "medium"  # gpt-oss reasoning effort: low, medium or high
WORKERS = 4  # parallel requests; each llama.cpp slot gets CTX_PER_SLOT tokens
CTX_PER_SLOT = 16384
APPEALAI_COMMIT = "COMMIT"  # filled in by training/kaggle.py
LLAMA_CPP_TAG = "v1.2.0"
MODEL_REPO = "ggml-org/gpt-oss-20b-GGUF"
MODEL_REVISION = "41e8a94d15d62070b36cf4553a0250717ecf46b8"
MODEL_FILE = "gpt-oss-20b-MXFP4.gguf"
MODEL_SHA256 = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"

INPUT = next(Path("/kaggle/input").rglob("pairs.jsonl")).parent
OUT = Path("/kaggle/working/rewrites.jsonl")
LLAMA = Path("/tmp/llama.cpp")


def sh(cmd: str) -> None:
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


started = time.time()
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")

# 1. Code: only the light modules are used (pydantic and httpx are already installed on Kaggle).
sh(
    "pip install -q --no-deps --ignore-requires-python "
    f"git+https://github.com/krishi-shah/appealai@{APPEALAI_COMMIT}"
)

# 2. llama.cpp server built for the T4 (compute capability 7.5).
sh(f"git clone -q --depth 1 --branch {LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp {LLAMA}")
# Kaggle's CUDA image has no libcuda for the linker: build against the toolkit's stub library, and if that
# still fails, without virtual memory management (the only part that needs the driver library).
configure = (
    f"cmake -S {LLAMA} -B {LLAMA}/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 "
    "-DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs"
)
try:
    sh(configure + " > /tmp/configure.log 2>&1 || (tail -30 /tmp/configure.log; false)")
except subprocess.CalledProcessError:
    sh(f"rm -rf {LLAMA}/build")
    sh(configure + " -DGGML_CUDA_NO_VMM=ON > /tmp/configure.log 2>&1 || (tail -30 /tmp/configure.log; false)")
sh(
    f"cmake --build {LLAMA}/build --target llama-server -j 4 > /tmp/build.log 2>&1 || (tail -50 /tmp/build.log; false)"
)
print(f"built in {time.time() - started:.0f} s", flush=True)

# 3. Teacher weights, pinned by revision and checked by hash.
from huggingface_hub import hf_hub_download  # noqa: E402

model = Path(hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REVISION, local_dir="/tmp/models"))
assert sha256(model) == MODEL_SHA256, "teacher weights do not match the pinned hash"

# 4. Serve on both GPUs.
server_log = open("/kaggle/working/llama-server.log", "w")  # noqa: SIM115 (open while the server runs)
server = subprocess.Popen(
    [
        f"{LLAMA}/build/bin/llama-server",
        "-m",
        str(model),
        "-ngl",
        "99",
        "-c",
        str(CTX_PER_SLOT * WORKERS),
        "--parallel",
        str(WORKERS),
        "--jinja",
        "--chat-template-kwargs",
        json.dumps({"reasoning_effort": REASONING}),
        "--cache-ram",
        "0",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
    ],
    stdout=server_log,
    stderr=subprocess.STDOUT,
)
for _ in range(180):
    try:
        if urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5).status == 200:
            break
    except OSError:
        pass
    if server.poll() is not None:
        raise SystemExit("llama-server exited; see llama-server.log")
    time.sleep(5)
print(f"server ready after {time.time() - started:.0f} s", flush=True)

# 5. Resume from an earlier run's output if the dataset carries one, then rewrite.
if (INPUT / "rewrites.jsonl").exists():
    shutil.copy(INPUT / "rewrites.jsonl", OUT)
from appealai.agent.llm import OpenAICompatibleClient  # noqa: E402
from appealai.synth.generate import run  # noqa: E402

teacher = OpenAICompatibleClient(
    "http://127.0.0.1:8080/v1", "gpt-oss-20b", temperature=0.3, max_tokens=6000, timeout=1800
)
gen_started = time.time()
run(INPUT / "pairs.jsonl", OUT, teacher, limit=LIMIT, workers=WORKERS)
server.terminate()

rows = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines()]
codes = Counter(c for r in rows if not r["passed"] for c in r["problems"])
summary = {
    "attempted": len(rows),
    "kept": sum(r["passed"] for r in rows),
    "problems": dict(codes.most_common()),
    "generation_minutes": round((time.time() - gen_started) / 60, 1),
    "total_minutes": round((time.time() - started) / 60, 1),
}
Path("/kaggle/working/summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1), flush=True)
