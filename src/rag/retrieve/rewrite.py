"""One rewrite of a question into the words a legal provision would use.

The rewrite is used as search text only. It never reaches the reranker or the answer prompt, so
those still see the question as it was asked. The question is sent to the Antigravity CLI, a cloud
model.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..generate.agy import AgyClient

PROMPT = Path(__file__).resolve().parent / "rewrite_prompt.txt"
MAX_CHARS = 400
NORMAL_STEPS = ("user_input", "agent_response")


def prompt_text(question: str) -> str:
    return PROMPT.read_text(encoding="utf-8").strip().replace("{question}", question)


def parse_reply(text: str) -> str | None:
    """The rewrite if the reply is one plain line within the cap, else None."""
    s = (text or "").strip()
    if len(s) > 1 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1].strip()
    if not 3 <= len(s) <= MAX_CHARS or len(s.splitlines()) != 1 or not s.isprintable():
        return None
    if s.startswith(("{", "[", "#", "```", "- ", "* ")) or "```" in s or "**" in s:
        return None
    return s


def used_tools(stdout: str) -> bool:
    """True if the reply stream holds a step other than the question and the answer."""
    for line in stdout.splitlines():
        try:
            step = json.loads(line).get("step_update")
        except (json.JSONDecodeError, AttributeError):
            continue
        if step and step.get("step_type") not in NORMAL_STEPS:
            return True
    return False


def rewrite_question(question: str, client: AgyClient) -> str:
    """The rewrite of ``question``, or the question itself if the reply is unusable."""
    hit = client.run(prompt_text(question))
    record = client.cache_dir / f"{hit.key}.json"
    if record.exists() and used_tools(json.loads(record.read_text(encoding="utf-8")).get("stdout", "")):
        return question
    return parse_reply(hit.text) or question
