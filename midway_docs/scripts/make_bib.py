"""Build midway_docs/refs.bib from authoritative metadata only (no entry is typed by hand).

Sources, fetched at run time:
* DOI entries: BibTeX from https://doi.org content negotiation (Crossref/publisher metadata).
* arXiv-only entries: the arXiv API (export.arxiv.org); venue notes come from the authors'
  arXiv comment field and are stored in `note`.
* PMLR entries: the `citation_*` meta tags on the PMLR paper page.

Usage: python3 make_bib.py OUT.bib   (standard library only)
"""

from __future__ import annotations

import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

UA = {"User-Agent": "bib-check/0.1 (course bibliography script)"}

DOI = {
    "tian2025vidmuse": "10.1109/cvpr52734.2025.01750",
    "ji2026diffv2m": "10.1609/aaai.v40i26.39378",
    "di2021cmt": "10.1145/3474085.3475195",
    "kang2024video2music": "10.1016/j.eswa.2024.123640",
    "su2024v2meow": "10.1609/aaai.v38i5.28299",
    "li2024diffbgm": "10.1109/cvpr52733.2024.02582",
    "tong2026vem": "10.1609/aaai.v40i31.39799",
    "sun2025bsbgm": "10.1109/access.2025.3555297",
    "davis2018visual": "10.1145/3197517.3201371",
    "rombach2022ldm": "10.1109/cvpr52688.2022.01042",
    "evans2025sao": "10.1109/icassp49660.2025.10888461",
    "peebles2023dit": "10.1109/iccv51070.2023.00387",
    "copet2023musicgen": "10.52202/075280-2066",
    "soucek2024transnetv2": "10.1145/3664647.3685517",
    "teed2020raft": "10.1007/978-3-030-58536-5_24",
    "kilgour2019fad": "10.21437/interspeech.2019-2219",
    "hershey2017vggish": "10.1109/icassp.2017.7952132",
    "girdhar2023imagebind": "10.1109/cvpr52729.2023.01457",
    "rouard2023htdemucs": "10.1109/icassp49357.2023.10096956",
    "mcfee2015librosa": "10.25080/majora-7b98e3ed-003",
}
ARXIV = {
    "li2024muvi": "2410.12957",
    "li2024vidmusician": "2412.06296",
    "liu2025dyvim": "2504.07594",
    "song2021ddim": "2010.02502",
    "ho2022cfg": "2207.12598",
    "salimans2022progressive": "2202.00512",
}
PMLR = {
    "radford2021clip": "https://proceedings.mlr.press/v139/radford21a.html",
    "yu2023loris": "https://proceedings.mlr.press/v202/yu23e.html",
    "naeem2020density": "https://proceedings.mlr.press/v119/naeem20a.html",
}


def get(url: str, accept: str | None = None) -> str:
    headers = dict(UA)
    if accept:
        headers["Accept"] = accept
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as r:
                return r.read().decode("utf-8")
        except Exception:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def rekey(bib: str, key: str) -> str:
    bib = re.sub(r"^@(\w+)\{[^,]*,", lambda m: f"@{m.group(1)}{{{key},", bib.strip(), count=1)
    bib = re.sub(r",\s*url=\{http://dx\.doi\.org/[^}]*\}", "", bib)  # keep DOI, drop duplicate URL
    bib = bib.replace("’", "'")
    bib = re.sub(r"\btitle=\{(.*?)\}, ", lambda m: "title={{" + m.group(1) + "}}, ", bib, count=1)  # keep capitalization
    bib = re.sub(r",\s*series=\{[^}]*\}", "", bib)  # e.g. series={interspeech_2019}: not needed, breaks LaTeX
    # escape bare underscores outside DOI/URL fields
    bib = re.sub(r"(\b(?!DOI|url)\w+=\{)([^{}]*)\}", lambda m: m.group(1) + re.sub(r"(?<!\\)_", r"\\_", m.group(2)) + "}", bib)
    return bib


def from_doi(key: str, doi: str) -> str:
    bib = rekey(get(f"https://doi.org/{doi}", "application/x-bibtex; charset=utf-8"), key)
    if bib.startswith("@inbook") and "booktitle=" not in bib:
        # Crossref's BibTeX for book chapters omits the book title; take it from Crossref's own
        # container-title list (e.g. ["Lecture Notes in Computer Science", "Computer Vision - ECCV 2020"]).
        import json
        meta = json.loads(get(f"https://api.crossref.org/works/{doi}"))["message"]
        titles = meta.get("container-title") or []
        if titles:
            series = f", series={{{titles[0]}}}" if len(titles) > 1 else ""
            bib = bib.replace("@inbook{", "@incollection{", 1)
            bib = bib.replace(f"@incollection{{{key},", f"@incollection{{{key}, booktitle={{{titles[-1]}}}{series},", 1)
    elif bib.startswith("@inbook"):
        bib = bib.replace("@inbook{", "@incollection{", 1)  # plainnat prints booktitle only for @incollection
    return bib


def tex_escape(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def from_arxiv(entries: dict) -> dict:
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    xml = get("https://export.arxiv.org/api/query?id_list=" + ",".join(entries.values()) + "&max_results=50")
    by_id = {}
    for e in ET.fromstring(xml).findall("a:entry", ns):
        aid = e.find("a:id", ns).text.split("/abs/")[-1].split("v")[0]
        title = " ".join(e.find("a:title", ns).text.split())
        authors = " and ".join(a.find("a:name", ns).text for a in e.findall("a:author", ns))
        year = e.find("a:published", ns).text[:4]
        comment = e.find("x:comment", ns)
        note = " ".join(comment.text.split()) if comment is not None else ""
        by_id[aid] = (title, authors, year, note)
    out = {}
    for key, aid in entries.items():
        title, authors, year, note = by_id[aid]
        venue = ""
        m = re.search(r"(ICLR \d{4})", note)
        if m:
            venue = m.group(1)
        fields = [f"  title = {{{{{tex_escape(title)}}}}}", f"  author = {{{authors}}}", f"  year = {{{year}}}",
                  f"  eprint = {{{aid}}}", "  archivePrefix = {arXiv}",
                  f"  journal = {{arXiv preprint arXiv:{aid}}}"]
        if venue:
            fields.append(f"  note = {{{venue} (per the authors' arXiv comment)}}")
        out[key] = "@article{" + key + ",\n" + ",\n".join(fields) + "\n}"
    return out


def from_pmlr(key: str, url: str) -> str:
    html = get(url)

    def meta(name):
        return re.findall(rf'<meta name="{name}" content="([^"]*)"', html)

    title = meta("citation_title")[0]
    authors = " and ".join(meta("citation_author"))
    conf = meta("citation_conference_title")[0]
    date = meta("citation_publication_date")[0]
    vol = (meta("citation_volume") or [re.search(r"/v(\d+)/", url).group(1)])[0]  # PMLR volume from the URL
    fp, lp = meta("citation_firstpage")[0], meta("citation_lastpage")[0]
    return (f"@inproceedings{{{key},\n  title = {{{{{tex_escape(title)}}}}},\n  author = {{{authors}}},\n"
            f"  booktitle = {{Proceedings of the {conf}}},\n  series = {{Proceedings of Machine Learning Research}},\n"
            f"  volume = {{{vol}}},\n  pages = {{{fp}--{lp}}},\n  year = {{{date[:4]}}},\n  url = {{{url}}}\n}}")


def main() -> int:
    parts = ["% Generated by midway_docs/scripts/make_bib.py from doi.org, the arXiv API and PMLR pages.",
             "% Do not edit by hand; re-run the script instead."]
    for key, doi in DOI.items():
        parts.append(from_doi(key, doi))
        time.sleep(0.5)
    parts.extend(from_arxiv(ARXIV).values())
    for key, url in PMLR.items():
        parts.append(from_pmlr(key, url))
    with open(sys.argv[1], "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(parts) + "\n")
    print(f"wrote {len(parts) - 2} entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
