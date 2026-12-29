"""Download official public sources listed in sources.yaml into data/sources/<id>/.

Usage (from the repository root):
    uv run python scripts/fetch_sources.py              # all sources
    uv run python scripts/fetch_sources.py --only nist-csf-2 eu-gdpr
    uv run python scripts/fetch_sources.py --force      # re-fetch even if present

Each item gets a meta.json: url, final_url, fetched_at (UTC), sha256, content_type,
bytes, status (+ pdf page count/title, or a page list for web crawls).
Polite by design: generic User-Agent, robots.txt honoured, >= 2 s between requests
(or the site's Crawl-delay if larger). Bot challenges (e.g. AWS WAF) are recorded as
failures, never bypassed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sources"
USER_AGENT = "rag-corpus-fetcher/0.1 (research corpus builder; python-requests)"
MIN_DELAY = 2.0
TIMEOUT = 120


class Fetcher:
    def __init__(self) -> None:
        self.s = requests.Session()
        self.s.headers["User-Agent"] = USER_AGENT
        self.robots: dict[str, RobotFileParser | None] = {}
        self.delay: dict[str, float] = {}
        self.last: dict[str, float] = {}

    def _robots(self, host_url: str) -> RobotFileParser | None:
        p = urlparse(host_url)
        host = f"{p.scheme}://{p.netloc}"
        if host in self.robots:
            return self.robots[host]
        rp: RobotFileParser | None = None
        self._wait(host)
        try:
            r = self.s.get(host + "/robots.txt", timeout=TIMEOUT)
            if r.status_code == 200 and "text/plain" in r.headers.get("content-type", ""):
                rp = RobotFileParser()
                rp.parse(r.text.splitlines())
        except requests.RequestException:
            rp = None
        self.robots[host] = rp
        cd = rp.crawl_delay(USER_AGENT) if rp else None
        self.delay[host] = max(MIN_DELAY, float(cd or 0))
        return rp

    def _wait(self, host: str) -> None:
        d = self.delay.get(host, MIN_DELAY)
        elapsed = time.monotonic() - self.last.get(host, 0.0)
        if elapsed < d:
            time.sleep(d - elapsed)
        self.last[host] = time.monotonic()

    def get(self, url: str) -> requests.Response:
        rp = self._robots(url)
        if rp is not None and not rp.can_fetch(USER_AGENT, url):
            raise PermissionError(f"robots.txt disallows {url}")
        p = urlparse(url)
        self._wait(f"{p.scheme}://{p.netloc}")
        return self.s.get(url, timeout=TIMEOUT)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check_response(r: requests.Response) -> str | None:
    """Return an error string if the response is not usable content."""
    if r.headers.get("x-amzn-waf-action"):
        return f"bot challenge ({r.status_code}, x-amzn-waf-action={r.headers['x-amzn-waf-action']})"
    if r.status_code != 200:
        return f"HTTP {r.status_code}"
    if not r.content:
        return "empty body"
    return None


def pdf_info(path: Path) -> dict:
    import pymupdf

    with pymupdf.open(path) as doc:
        title = (doc.metadata or {}).get("title") or ""
        first = ""
        for line in doc[0].get_text().splitlines():
            if line.strip():
                first = line.strip()
                break
        return {"pages": doc.page_count, "pdf_title": title, "first_line": first,
                "first_page_head": " ".join(doc[0].get_text().split())[:300]}


def extract_text(html: str, url: str) -> str:
    import trafilatura

    return trafilatura.extract(html, url=url, include_tables=True, favor_recall=True) or ""


def write_meta(d: Path, meta: dict) -> None:
    (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def base_meta(src: dict) -> dict:
    return {k: src.get(k) for k in ("id", "title", "url", "kind", "jurisdiction", "publisher")}


# ---------- single documents (PDF, with HTML fallback) ----------

def fetch_document(f: Fetcher, src: dict, d: Path) -> dict:
    meta = base_meta(src)
    attempts = []
    for url in src.get("candidates") or [src["url"]]:
        try:
            r = f.get(url)
        except Exception as e:  # noqa: BLE001
            attempts.append({"url": url, "error": str(e)})
            continue
        err = check_response(r)
        if err:
            attempts.append({"url": url, "error": err})
            continue
        ctype = r.headers.get("content-type", "")
        is_pdf = r.content[:5] == b"%PDF-"
        out = d / ("document.pdf" if is_pdf else "document.html")
        out.write_bytes(r.content)
        meta.update(fetched_url=url, final_url=r.url, fetched_at=now(), sha256=sha256(r.content),
                    content_type=ctype, bytes=len(r.content), file=out.name)
        if is_pdf:
            try:
                meta.update(pdf_info(out))
                meta["status"] = "ok"
            except Exception as e:  # noqa: BLE001
                meta["status"] = f"failed: pdf does not open ({e})"
        else:
            txt = extract_text(r.text, r.url)
            (d / "document.txt").write_text(txt, encoding="utf-8")
            meta["text_chars"] = len(txt)
            meta["status"] = "ok" if txt else "failed: no text extracted"
            if txt:
                for a in attempts:
                    print(f"       note: {a['url']} was refused ({a['error'][:80]}). "
                          "Used the web page version, so page numbers will be missing.", flush=True)
        if url != src["url"] or r.url != url:
            meta["moved_or_alternate"] = True
        meta["attempts"] = attempts
        return meta
    meta.update(fetched_at=now(), status="failed", attempts=attempts)
    return meta


# ---------- web crawls ----------

def slug(url: str) -> str:
    p = urlparse(url).path.strip("/") or "index"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", p)


def save_pages(f: Fetcher, src: dict, d: Path, urls: list[str]) -> dict:
    pages_dir = d / "pages"
    pages_dir.mkdir(exist_ok=True)
    pages, total = [], 0
    for url in urls[: src.get("max_pages", 120)]:
        rec = {"url": url}
        try:
            r = f.get(url)
            err = check_response(r)
            if err:
                rec["status"] = f"failed: {err}"
            else:
                name = slug(url)
                (pages_dir / f"{name}.html").write_bytes(r.content)
                txt = extract_text(r.text, r.url)
                (pages_dir / f"{name}.txt").write_text(txt, encoding="utf-8")
                rec.update(final_url=r.url, fetched_at=now(), sha256=sha256(r.content),
                           content_type=r.headers.get("content-type", ""), bytes=len(r.content),
                           file=f"pages/{name}.html", text_chars=len(txt),
                           status="ok" if txt else "failed: no text extracted")
                total += len(r.content)
        except Exception as e:  # noqa: BLE001
            rec["status"] = f"failed: {e}"
        pages.append(rec)
        print(f"    {rec['status'][:40]:<40} {url}", flush=True)
    ok = sum(1 for p in pages if p["status"] == "ok")
    meta = base_meta(src)
    meta.update(final_url=src["url"], fetched_at=now(), bytes=total, content_type="text/html",
                pages_ok=ok, pages_total=len(pages), pages=pages,
                sha256=sha256("".join(p.get("sha256", "") for p in pages).encode()),
                status="ok" if ok == len(pages) and ok else ("partial" if ok else "failed"))
    return meta


def crawl_attack_ics(f: Fetcher, src: dict, d: Path) -> dict:
    r = f.get(src["url"])
    html = r.text
    tactics = sorted(set(re.findall(r'href="(/tactics/TA\d+)/?"', html)))
    techs = sorted(set(re.findall(r'href="(/techniques/T\d+(?:/\d+)?)/?"', html)))
    urls = [src["url"]] + [urljoin(src["url"], p + "/") for p in tactics + techs]
    return save_pages(f, src, d, urls)


def crawl_owasp_llm(f: Fetcher, src: dict, d: Path) -> dict:
    html = f.get(src["url"]).text
    risks = []
    for u in re.findall(r'https://genai\.owasp\.org/llmrisk/[^"\'#?\s]+', html):
        u = u if u.endswith("/") else u + "/"
        if u.count("/") == 5 and u not in risks:  # drop sub-pages such as /slide10/
            risks.append(u)
    risks.sort(key=lambda u: int(re.search(r"llm(\d{2})", u).group(1)))
    return save_pages(f, src, d, [src["url"]] + risks)


def crawl_atlas_data(f: Fetcher, src: dict, d: Path) -> dict:
    r = f.get(src["url"])
    if err := check_response(r):
        raise RuntimeError(err)
    (d / "manifest.yaml").write_bytes(r.content)
    releases = yaml.safe_load(r.text)
    latest = releases[0]
    ver = max(latest["versions"], key=lambda v: [int(x) for x in v["format-version"].split(".")])
    data_url = urljoin(src["url"], ver["path"])
    r2 = f.get(data_url)
    if err := check_response(r2):
        raise RuntimeError(err)
    name = Path(urlparse(data_url).path).name
    (d / name).write_bytes(r2.content)
    data = yaml.safe_load(r2.text)
    counts: dict[str, int] = {}

    def walk(o):
        if isinstance(o, dict):
            t = o.get("object-type")
            if isinstance(t, str) and "id" in o:
                counts[t] = counts.get(t, 0) + 1
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(data)
    meta = base_meta(src)
    meta.update(final_url=r2.url, data_file=name, release=latest["release"],
                release_date=str(latest.get("release-date")), format_version=ver["format-version"],
                fetched_at=now(), sha256=sha256(r2.content),
                content_type=r2.headers.get("content-type", ""), bytes=len(r2.content) + len(r.content),
                object_counts=counts, status="ok")
    return meta


CRAWLERS = {"attack_ics": crawl_attack_ics, "owasp_llm": crawl_owasp_llm, "atlas_data": crawl_atlas_data}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "sources.yaml"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    sources = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))["sources"]
    f = Fetcher()
    summary = []
    for src in sources:
        if a.only and src["id"] not in a.only:
            continue
        d = DATA / src["id"]
        if src.get("manual") and any(d.glob("*.pdf")):  # a PDF you saved by hand
            pdf = sorted(d.glob("*.pdf"))[0]
            meta = base_meta(src)
            meta.update(status="ok", file=pdf.name, fetched_at=now(), fetch_method="saved by hand")
            write_meta(d, meta)
            print(f"[have] {src['id']} ({pdf.name})")
            summary.append((src["id"], "ok (saved by hand)", ""))
            continue
        if src.get("skip"):
            print(f"[skip] {src['id']}: {src['skip']}")
            summary.append((src["id"], "skipped", ""))
            continue
        if (d / "meta.json").exists() and not a.force:
            m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            if m.get("status") == "ok":
                print(f"[have] {src['id']}")
                summary.append((src["id"], "ok (cached)", m.get("pages") or m.get("pages_ok")))
                continue
        d.mkdir(parents=True, exist_ok=True)
        print(f"[get ] {src['id']}", flush=True)
        try:
            if src.get("crawl"):
                meta = CRAWLERS[src["crawl"]](f, src, d)
            else:
                meta = fetch_document(f, src, d)
        except Exception as e:  # noqa: BLE001
            meta = base_meta(src)
            meta.update(fetched_at=now(), status=f"failed: {e}")
        write_meta(d, meta)
        info = meta.get("pages") if isinstance(meta.get("pages"), int) else meta.get("pages_ok")
        print(f"       -> {meta['status']} {info or ''} {meta.get('first_line', '')[:80]}", flush=True)
        summary.append((src["id"], meta["status"], info))
    print("\nSUMMARY")
    for row in summary:
        print(f"  {row[0]:<28} {str(row[1])[:60]:<60} {row[2] or ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
