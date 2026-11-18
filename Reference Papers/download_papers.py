#!/usr/bin/env python3
"""Download Vid2Vibe reference PDFs listed in manifest.json."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "manifest.json"
MIN_BYTES = 50_000
UA = "Vid2Vibe-reference-fetch/1.0 (course project; +https://github.com)"


def is_pdf(data: bytes) -> bool:
    return data.startswith(b"%PDF")


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read()


def try_download(out: Path, urls: list[str]) -> tuple[bool, str]:
    for url in urls:
        if not url:
            continue
        try:
            data = fetch(url)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = f"{url}: {exc}"
            continue
        if len(data) < MIN_BYTES or not is_pdf(data):
            last = f"{url}: not a PDF or too small ({len(data)} bytes)"
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        return True, url
    return False, last if "last" in dir() else "no URL"


def main() -> int:
    spec = json.loads(MANIFEST.read_text(encoding="utf-8"))
    log_path = ROOT / "download_status.json"
    results: list[dict] = []
    failures = 0

    for section, items in spec.items():
        section_dir = ROOT / section
        for item in items:
            out = section_dir / item["file"]
            urls = [item["url"]] + item.get("alt_urls", [])
            if out.is_file() and out.stat().st_size >= MIN_BYTES and is_pdf(out.read_bytes()[:8]):
                results.append(
                    {"num": item["num"], "file": str(out.relative_to(ROOT)), "status": "skipped", "source": "existing"}
                )
                continue
            ok, detail = try_download(out, urls)
            if ok:
                results.append(
                    {"num": item["num"], "file": str(out.relative_to(ROOT)), "status": "ok", "source": detail}
                )
            else:
                failures += 1
                results.append(
                    {
                        "num": item["num"],
                        "file": str(out.relative_to(ROOT)),
                        "status": "failed",
                        "error": detail,
                        "user_link": item.get("user_link"),
                    }
                )

    log_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {log_path} ({failures} failed)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())