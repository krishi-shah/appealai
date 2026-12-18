"""Kaggle job: supervised fine tuning of Qwen2.5 1.5B Instruct on the verified teacher letters.

Input: rewrites.jsonl in the private dataset <user>/appealai-writer-prompts (output of teacher_kaggle.py).
Each kept row holds the exact serving prompt (system and user turns) and the verified letter as the
assistant turn. LoRA on every linear layer, loss on the letter only, fp16 (the T4 has no bf16). The merged
model is exported to GGUF Q4_K_M, the same quantization the base model is served with.
Output in /kaggle/working: appealai-sft-1.5b-q4_k_m.gguf, the LoRA adapter, summary.json.
"""

import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

EPOCHS = 2
LEARNING_RATE = 2e-4
LORA_RANK = 16
MAX_LENGTH = 8192  # the served context; longer examples are dropped, never truncated
HOLDOUT = 0.05  # share of examples kept out of training for the loss curve
BASE = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
LLAMA_CPP_TAG = "v1.2.0"
PINS = "trl==1.20.0 peft==0.22.0 transformers==5.27.1 accelerate==1.16.0"
GGUF = Path("/kaggle/working/appealai-sft-1.5b-q4_k_m.gguf")

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one T4 is enough for 1.5B; avoids DataParallel
started = time.time()


def sh(cmd: str) -> None:
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"pip install -q {PINS}")

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

rows_path = next(Path("/kaggle/input").rglob("rewrites.jsonl"))
rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
convos = [r["messages"] for r in rows if r["passed"]]

tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION)
examples, dropped = [], 0
for m in convos:
    n = len(tok.apply_chat_template(m, tokenize=True))
    if n > MAX_LENGTH:
        dropped += 1
        continue
    examples.append({"prompt": m[:2], "completion": m[2:]})
random.Random(0).shuffle(examples)
n_hold = max(1, round(len(examples) * HOLDOUT))
train, held = Dataset.from_list(examples[n_hold:]), Dataset.from_list(examples[:n_hold])
print(
    f"{len(train)} train, {len(held)} held out, {dropped} dropped as longer than {MAX_LENGTH} tokens",
    flush=True,
)

model = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REVISION, dtype=torch.float16)
trainer = SFTTrainer(
    model=model,
    processing_class=tok,
    train_dataset=train,
    eval_dataset=held,
    peft_config=LoraConfig(
        r=LORA_RANK,
        lora_alpha=2 * LORA_RANK,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    ),
    args=SFTConfig(
        output_dir="/tmp/sft",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # transformers 5: a value below 1 is a share of the steps
        fp16=True,
        gradient_checkpointing=True,
        max_length=MAX_LENGTH,
        completion_only_loss=True,
        eval_strategy="epoch",
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=0,
    ),
)
trainer.train()
log = trainer.state.log_history
trainer.model.save_pretrained("/kaggle/working/lora-adapter")
merged = trainer.model.merge_and_unload()
merged.save_pretrained("/tmp/merged")
tok.save_pretrained("/tmp/merged")
del trainer, merged, model
torch.cuda.empty_cache()

# Export: HF -> GGUF f16 -> Q4_K_M, with llama.cpp's own converter and a CPU build of llama-quantize.
sh(f"git clone -q --depth 1 --branch {LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp /tmp/llama.cpp")
sh("pip install -q /tmp/llama.cpp/gguf-py")
sh("python /tmp/llama.cpp/convert_hf_to_gguf.py /tmp/merged --outtype f16 --outfile /tmp/sft-f16.gguf")
sh(
    "cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF > /dev/null"
)
sh("cmake --build /tmp/llama.cpp/build --target llama-quantize -j 4 > /dev/null")
sh(f"/tmp/llama.cpp/build/bin/llama-quantize /tmp/sft-f16.gguf {GGUF} Q4_K_M > /dev/null")

digest = hashlib.sha256(GGUF.read_bytes()).hexdigest()
summary = {
    "train_examples": len(train),
    "held_out": len(held),
    "dropped_too_long": dropped,
    "epochs": EPOCHS,
    "eval_loss": [e["eval_loss"] for e in log if "eval_loss" in e],
    "final_train_loss": next((e["loss"] for e in reversed(log) if "loss" in e), None),
    "gguf": GGUF.name,
    "gguf_sha256": digest,
    "gguf_bytes": GGUF.stat().st_size,
    "minutes": round((time.time() - started) / 60, 1),
}
Path("/kaggle/working/summary.json").write_text(json.dumps(summary, indent=1))
Path("/kaggle/working/log_history.json").write_text(json.dumps(log, indent=1))
print(json.dumps(summary, indent=1), flush=True)
