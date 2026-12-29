"""Headless Antigravity CLI (``agy``) client with a disk cache.

``agy`` is an agent with tools, so every call is locked down:

* ``cwd`` is a dedicated directory that must be empty before and after the call (it is not a
  trusted workspace, so the agent has nothing to read and its file tools need approval);
* stdin is closed (``DEVNULL``), so no permission prompt can ever be answered: any tool request is
  denied. ``--dangerously-skip-permissions`` is never passed;
* ``--sandbox`` (terminal restrictions) and ``--disable-slash-commands`` are always passed;
* all context goes into the prompt.

``agy --help`` has no flag that disables tools outright; the four measures above are the closest.

Cache: one JSON file per call under ``cache_dir``, key = sha256 of (model, prompt, schema). A
cached response is never re-requested. Only successful responses are cached.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

def _default_exe() -> Path:
    """AGY_EXE if set, else ``agy`` on PATH, else its usual Windows install folder."""
    found = os.environ.get("AGY_EXE") or shutil.which("agy")
    if found:
        return Path(found)
    return Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "agy" / "bin" / "agy.exe"


DEFAULT_EXE = _default_exe()
QUOTA_PAT = re.compile(r"quota|rate.?limit|resource.?exhausted|\b429\b|too many requests|usage limit", re.I)


class AgyError(RuntimeError):
    pass


class QuotaError(AgyError):
    """agy reported a quota or rate limit: callers must stop, not retry."""


@dataclass
class AgyResult:
    data: dict | None  # parsed structured output (None if the model returned no JSON)
    text: str  # raw model text
    seconds: float  # live latency (stored, so cached runs still report it)
    cached: bool
    key: str
    meta: dict = field(default_factory=dict)


def cache_key(model: str | None, prompt: str, schema: dict | None) -> str:
    blob = json.dumps({"model": model or "default", "prompt": prompt, "schema": schema}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _extract_json(text: str) -> dict | None:
    """Parse a JSON object from model text: whole text, a ```json fence, or the outermost {...}."""
    text = text.strip()
    cands = [text]
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        cands.append(m.group(1))
    i, j = text.find("{"), text.rfind("}")
    if 0 <= i < j:
        cands.append(text[i : j + 1])
    for c in cands:
        try:
            v = json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(v, dict):
            return v
    return None


def parse_output(stdout: str) -> tuple[str, dict | None, dict]:
    """Turn ``agy --output-format json`` stdout into (model text, structured data, meta).

    The envelope format is not documented, so this accepts several shapes: an envelope object
    with the answer under ``structured_output`` / ``result`` / ``response`` / ``text`` /
    ``content``, the structured object itself, or NDJSON whose last object is the result."""
    stdout = stdout.strip()
    objs: list = []
    try:
        objs = [json.loads(stdout)]
    except json.JSONDecodeError:
        for line in stdout.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    objs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    if not objs:
        return stdout, _extract_json(stdout), {}
    results = [o for o in objs if isinstance(o, dict) and o.get("event") == "result"]
    env = results[-1] if results else objs[-1]
    if not isinstance(env, dict):
        return stdout, None, {}
    if env.get("event") == "result" and isinstance(env.get("result"), dict):
        env = env["result"]  # stream-json: {"event": "result", "result": {status, response, ...}}
    meta = {k: v for k, v in env.items() if k in ("model", "usage", "duration_seconds", "status", "is_error",
                                                   "conversation_id", "num_turns")}
    for k in ("structured_output", "structuredOutput"):
        v = env.get(k)
        if isinstance(v, dict):
            # observed quirk: when the prompt itself asks for JSON, agy may wrap the model's JSON
            # text inside one string field of the schema object; unwrap it
            if len(v) == 1:
                inner = next(iter(v.values()))
                if isinstance(inner, str) and inner.strip().startswith("{"):
                    v = _extract_json(inner) or v
            return json.dumps(v, ensure_ascii=False), v, meta
    for k in ("result", "response", "text", "content", "message"):
        v = env.get(k)
        if isinstance(v, str):
            return v, _extract_json(v), meta
        if isinstance(v, dict):
            return json.dumps(v, ensure_ascii=False), v, meta
    return stdout, env, meta


class AgyClient:
    def __init__(self, cache_dir: Path, cwd: Path, model: str | None = None, exe: Path | str = DEFAULT_EXE,
                 timeout: float = 180.0, max_calls: int | None = None, runner=None):
        self.cache_dir, self.cwd, self.model = Path(cache_dir), Path(cwd), model
        self.exe, self.timeout, self.max_calls = str(exe), timeout, max_calls
        self.runner = runner or subprocess.run  # injectable for tests
        self.calls = 0  # live calls made by this client
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # cache --------------------------------------------------------------------------------
    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def cached(self, prompt: str, schema: dict | None = None) -> AgyResult | None:
        key = cache_key(self.model, prompt, schema)
        p = self._path(key)
        if not p.exists():
            return None
        r = json.loads(p.read_text(encoding="utf-8"))
        return AgyResult(r["data"], r["text"], r["seconds"], True, key, r.get("meta", {}))

    # call ---------------------------------------------------------------------------------
    def _check_cwd(self, when: str) -> None:
        self.cwd.mkdir(parents=True, exist_ok=True)
        left = list(self.cwd.iterdir())
        if left:
            raise AgyError(f"agy cwd {self.cwd} is not empty {when} the call: {[p.name for p in left][:5]}")

    def command(self, prompt: str, schema: dict | None) -> list[str]:
        # The prompt is NOT put on the command line: Windows refused to start agy (WinError 5) when the
        # command line held some corpus text (security terms). It goes over stdin as one stream-json
        # message instead; see stdin_message(). ``prompt`` is kept in the signature for the cache key.
        cmd = [self.exe, "--input-format", "stream-json", "--output-format", "stream-json",
               "--print-timeout", f"{int(self.timeout)}s", "--sandbox", "--disable-slash-commands"]
        if self.model:
            cmd += ["--model", self.model]
        if schema is not None:
            cmd += ["--json-schema", json.dumps(schema, separators=(",", ":"))]
        return cmd + ["-p="]  # empty -p last: print mode, prompt read from stdin

    @staticmethod
    def stdin_message(prompt: str) -> str:
        return json.dumps({"event": "user", "message": {"content": prompt}}, ensure_ascii=False) + "\n"

    def run(self, prompt: str, schema: dict | None = None) -> AgyResult:
        hit = self.cached(prompt, schema)
        if hit is not None:
            return hit
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise AgyError(f"call budget of {self.max_calls} live agy calls reached")
        key = cache_key(self.model, prompt, schema)
        self._check_cwd("before")
        self.calls += 1
        t0 = time.perf_counter()
        try:
            proc = self.runner(self.command(prompt, schema), cwd=str(self.cwd), input=self.stdin_message(prompt),
                               capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=self.timeout + 30)
        except FileNotFoundError as e:
            raise AgyError("the Antigravity command line tool (agy) was not found; "
                           "install it or set AGY_EXE to its path") from e
        except subprocess.TimeoutExpired as e:
            raise AgyError(f"agy timed out after {self.timeout + 30:.0f}s") from e
        dt = time.perf_counter() - t0
        out, err = proc.stdout or "", proc.stderr or ""
        self._check_cwd("after")
        if proc.returncode != 0 or not out.strip():
            msg = (err or out)[-800:]
            if QUOTA_PAT.search(msg):
                raise QuotaError(f"agy quota/rate limit: {msg}")
            raise AgyError(f"agy exit {proc.returncode}: {msg}")
        text, data, meta = parse_output(out)
        failed = meta.get("is_error") or meta.get("status") not in (None, "SUCCESS")
        if failed and QUOTA_PAT.search(text + out):
            raise QuotaError(f"agy quota/rate limit: {out[-800:]}")
        if failed:
            raise AgyError(f"agy status {meta.get('status')}: {out[-800:]}")
        rec = {"model": self.model or "default", "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest(), "schema": schema,
               "text": text, "data": data, "seconds": round(dt, 3), "meta": meta, "stdout": out[-20000:],
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self._path(key).write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        return AgyResult(data, text, dt, False, key, meta)
