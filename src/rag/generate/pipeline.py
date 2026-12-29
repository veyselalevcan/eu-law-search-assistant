"""Question -> context -> agy answer -> citation check (-> optional judge) -> rendered output."""

from __future__ import annotations

from .agy import AgyClient
from .citations import apply_judge, build_judge_prompt, check_answer, parse_json_reply
from .context import DocIndex
from .prompt import INSTRUCTIONS, build_prompt, label_sources
from .render import citation_list, to_markdown


def answer(question: str, ctx_rows: list[dict], client: AgyClient, docs: DocIndex, judge: bool = False,
           instructions: str = INSTRUCTIONS) -> dict:
    sources = label_sources(ctx_rows)
    prompt = build_prompt(question, sources, instructions)
    res = client.run(prompt)
    text = (res.text or "").strip()
    check = check_answer(text, sources)
    judge_info = None
    if judge and not check.refused:
        jp = build_judge_prompt(check, sources)
        if jp is not None:
            jprompt, idx = jp
            jr = client.run(jprompt)
            data = jr.data if jr.data and "verdicts" in jr.data else parse_json_reply(jr.text)
            judge_info = {"applied": apply_judge(check, idx, data), "seconds": jr.seconds, "cached": jr.cached,
                          "key": jr.key}
    cites = citation_list(text, sources, docs)
    return {
        "question": question,
        "answer": text,
        "refused": check.refused,
        "citations": cites,
        "check": check.to_dict(),
        "judge": judge_info,
        "markdown": to_markdown(question, text, cites, check),
        "agy": {"seconds": res.seconds, "cached": res.cached, "key": res.key, "usage": res.meta.get("usage"),
                "num_turns": res.meta.get("num_turns")},
        "sources": [{"label": s.label, "chunk_id": s.chunk_id, "doc_id": s.doc_id, "page_start": s.page_start,
                     "private": s.private} for s in sources],
        "prompt_chars": len(prompt),
    }
