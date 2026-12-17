"""Keep the writer's prompt inside the model's context.

The model server runs an 8,192 token context and the writer may answer with up to 3,072 tokens,
so the prompt gets the rest. Characters per token measured 4.04 on the demo prompts with the
Qwen2.5 tokenizer; 3.5 leaves room for text that tokenizes worse.
"""

from __future__ import annotations

import re

CONTEXT_TOKENS = 8192
OUTPUT_TOKENS = 3072  # the largest letter the schema allows fits (tests/test_letter_schema.py)
CHARS_PER_TOKEN = 3.5
PROMPT_CHARS = int((CONTEXT_TOKENS - OUTPUT_TOKENS) * CHARS_PER_TOKEN)
MAX_ITEM_CHARS = 1500
# "[E12] (criterion NCD_220.6_C3) " and the newline around each evidence line
ITEM_OVERHEAD = 40

_SENTENCE_END = re.compile(r"[.!?][\"')\]]?(?=\s)")


def trim(text: str, max_chars: int = MAX_ITEM_CHARS) -> str:
    """A prefix of text no longer than max_chars, ending at a sentence end when one is near.

    A prefix keeps every quote taken from it an exact substring of the source text.
    """
    if len(text) <= max_chars:
        return text
    head = text[: max_chars + 1]
    ends = [m.end() for m in _SENTENCE_END.finditer(head) if m.end() <= max_chars]
    if ends and ends[-1] >= max_chars // 2:
        return text[: ends[-1]]
    cut = head.rfind(" ", 0, max_chars + 1)
    return text[:cut].rstrip() if cut > 0 else text[:max_chars]


class Budget:
    """Characters left for the prompt."""

    def __init__(self, used: int, total: int = PROMPT_CHARS) -> None:
        self.left = total - used

    def take(self, text: str) -> bool:
        cost = len(text) + ITEM_OVERHEAD
        if cost > self.left:
            return False
        self.left -= cost
        return True
