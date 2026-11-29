"""Re-checks every entry of custom.bib against a primary record on the web.

Run from this folder:  python verify_refs.py
It needs curl and an internet connection and takes a few minutes (requests are spaced out).

For each entry it fetches the record named in SOURCES, compares title, author list (number, order, family names),
year and venue details with the entry, and prints PASS or the fields that differ.
All fetched records, with abstracts where the site gives one, are saved to reference_records.json.

Records used
  acl        ACL Anthology BibTeX file                     aclanthology.org/<id>.bib
  jmlr       JMLR BibTeX file                              jmlr.org/papers/<id>.bib
  tmlr       TMLR BibTeX file                              jmlr.org/tmlr/papers/bib/<id>.bib
  crossref   DOI record                                    api.crossref.org/works/<doi>
  neurips    NeurIPS proceedings page                      proceedings.neurips.cc
  iclr       ICLR proceedings page (2024 and later)        proceedings.iclr.cc
  iclr2023   ICLR 2023 list of accepted papers             iclr.cc/static/virtual/data/iclr-2023-orals-posters.json
  iclr2020   ICLR 2020 list of accepted papers             iclr.cc/virtual_2020/papers.json
  iclr2019   ICLR 2019 poster schedule                     iclr.cc/Conferences/2019/Schedule?type=Poster
  arxiv      arXiv abstract page                           arxiv.org/abs/<id>
OpenReview is not used, because it asks for a browser verification when it is queried by a script.
"""
import html as htmllib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

NEURIPS = "https://proceedings.neurips.cc/paper_files/paper/"
SOURCES = {
    # key: [(kind, identifier)], plus ("abstract", arXiv id) when the abstract is read from arXiv
    "chung2024scaling": [("jmlr", "v25/23-0870"), ("abstract", "2210.11416")],
    "williams-etal-2018-broad": [("acl", "N18-1101")],
    "johnson-etal-2017-googles": [("acl", "Q17-1024")],
    "caswell-etal-2019-tagged": [("acl", "W19-5206")],
    "li-liang-2021-prefix": [("acl", "2021.acl-long.353")],
    "kirkpatrick2017overcoming": [("crossref", "10.1073/pnas.1611835114"), ("abstract", "1612.00796")],
    "mccloskey1989catastrophic": [("crossref", "10.1016/S0079-7421(08)60536-8")],
    "li2018learning": [("crossref", "10.1109/TPAMI.2017.2773081"), ("abstract", "1606.09282")],
    "wang2024comprehensive": [("crossref", "10.1109/TPAMI.2024.3367329"), ("abstract", "2302.00487")],
    "luo2025empirical": [("crossref", "10.1109/TASLPRO.2025.3606231"), ("abstract", "2308.08747")],
    "liu2026lookahead": [("crossref", "10.1145/3773966.3779370"), ("abstract", "2503.19041")],
    "biderman2024lora": [("tmlr", "aloEru2qCG"), ("abstract", "2405.09673")],
    "rolnick2019experience": [("neurips", NEURIPS + "2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html"), ("abstract", "1811.11682")],
    "lyu2024keeping": [("neurips", NEURIPS + "2024/hash/d6f034bb216b472fc7d32ec7aff20342-Abstract-Conference.html"), ("abstract", "2402.18540")],
    "kotha2024understanding": [("iclr", "2024"), ("abstract", "2309.10105")],
    "jain2024mechanistically": [("iclr", "2024"), ("abstract", "2311.12786")],
    "wang2024twostage": [("iclr", "2024"), ("abstract", "2211.00635")],
    "goyal2024think": [("iclr", "2024"), ("abstract", "2310.02226")],
    "qi2024finetuning": [("iclr", "2024"), ("abstract", "2310.03693")],
    "zheng2025spurious": [("iclr", "2025"), ("abstract", "2501.13453")],
    "kazdan2026no": [("iclr", "2026"), ("abstract", "2502.19537")],
    "tan2026inoculation": [("iclr", "2026"), ("abstract", "2510.04340")],
    "razdaibiedina2023progressive": [("iclr2023", ""), ("abstract", "2301.12314")],
    "sun2020lamol": [("iclr2020", ""), ("abstract", "1909.03329")],
    "saxton2019analysing": [("iclr2019", ""), ("abstract", "1904.01557")],
    "loshchilov2019decoupled": [("iclr2019", ""), ("abstract", "1711.05101")],
    "wang2026base": [("arxiv", "2610.06851")],
    "reynolds2025mitigating": [("arxiv", "2512.13706")],
    "kalajdzievski2024scaling": [("arxiv", "2401.05605")],
    "marek2026forgetting": [("arxiv", "2605.26097")],
    "guo2026llms": [("arxiv", "2601.19231")],
    "lee2026mark": [("arxiv", "2607.18639")],
    "zhao2026piggyback": [("arxiv", "2606.06667")],
}
_cache = {}


# ---------------------------------------------------------------- helpers
def fetch(url, tries=3, wait=15, extra=()):
    if url in _cache:
        return _cache[url]
    for k in range(tries):
        out = subprocess.run(["curl", "-sSL", "--max-time", "120", "-A", "Mozilla/5.0 reference-check", *extra, url], capture_output=True)
        text = out.stdout.decode("utf-8", errors="replace")
        if out.returncode == 0 and len(text) > 200 and "Rate exceeded" not in text[:300]:
            _cache[url] = text
            return text
        time.sleep(wait * (k + 1))
    return ""


def plain(s):
    """LaTeX and accents removed, lower case, letters and digits only."""
    s = htmllib.unescape(s or "")
    s = re.sub(r"\\[`'\"^~vcH=.]\s*\{?([A-Za-z])\}?", r"\1", s)          # accents such as \'e and \v{r}
    s = re.sub(r"\\[a-zA-Z]+\s*", "", s).replace("{", "").replace("}", "")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", s.lower())


def family(name):
    name = name.strip()
    if "," in name:
        return plain(name.split(",")[0])
    return plain(name.split()[-1])


def parse_bib(text):
    entries = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+),(.*?)\n\}", text, flags=re.S):
        kind, key, body = m.group(1).lower(), m.group(2), m.group(3)
        fields = {}
        for f in re.finditer(r"(\w+)\s*=\s*(\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}|\"(?:[^\"]|\n)*\"|\w+)", body):
            v = f.group(2).strip()
            if v[0] in "{\"":
                v = v[1:-1]
            fields[f.group(1).lower()] = re.sub(r"\s+", " ", v).strip()
        fields["_type"] = kind
        entries[key] = fields
    return entries


def bib_authors(fields):
    return [a.strip() for a in re.split(r"\s+and\s+", fields.get("author", "")) if a.strip()]


def meta(page, name):
    return [htmllib.unescape(v) for v in re.findall(r'<meta\s+name="%s"\s+content="([^"]*)"' % re.escape(name), page)]


def from_bib(url, shown_url):
    text = fetch(url)
    e = list(parse_bib(text).values())
    if not e:
        return None
    e = e[0]
    return {"title": e.get("title", ""), "authors": bib_authors(e), "year": e.get("year"), "pages": e.get("pages"),
            "venue": e.get("booktitle") or e.get("journal"), "volume": e.get("volume"), "number": e.get("number"),
            "abstract": e.get("abstract"), "url": shown_url, "bibtex": text.strip()}


def from_meta(url):
    page = fetch(url)
    if not page or not meta(page, "citation_title"):
        return None
    date = (meta(page, "citation_publication_date") + meta(page, "citation_date") + [""])[0]
    first, last = meta(page, "citation_firstpage"), meta(page, "citation_lastpage")
    abstract = meta(page, "citation_abstract")
    return {"title": meta(page, "citation_title")[0], "authors": meta(page, "citation_author"), "year": date[:4],
            "venue": (meta(page, "citation_journal_title") + meta(page, "citation_conference_title") + [""])[0],
            "volume": (meta(page, "citation_volume") + [None])[0],
            "pages": f"{first[0]}--{last[0]}" if first and last else None,
            "abstract": " ".join(abstract[0].split()) if abstract else None, "url": url}


# ---------------------------------------------------------------- one reader per kind of source
def read_crossref(doi):
    try:
        m = json.loads(fetch("https://api.crossref.org/works/" + doi))["message"]
    except Exception:
        return None
    year = ((m.get("published-print") or m.get("issued") or {}).get("date-parts") or [[None]])[0][0]
    return {"title": (m.get("title") or [""])[0],
            "authors": [(a.get("family", "") + ", " + a.get("given", "")).strip(", ") for a in m.get("author", [])],
            "year": str(year), "venue": (m.get("container-title") or [""])[0], "volume": m.get("volume"),
            "number": m.get("issue"), "pages": m.get("page"), "type": m.get("type"), "publisher": m.get("publisher"),
            "url": "https://doi.org/" + doi}


def read_iclr_proceedings(title, year):
    """Official ICLR proceedings (2024 onwards): search by title, then read the paper page and its BibTeX file."""
    page = fetch("https://proceedings.iclr.cc/papers/search?q=" + urllib.parse.quote(re.sub(r"[{}]", "", title)))
    for href, name in re.findall(r'href="(/paper_files/paper/\d{4}/hash/[^"]+)"[^>]*>([^<]*)</a>', page):
        if plain(name) == plain(title):
            url = "https://proceedings.iclr.cc" + href
            rec = from_meta(url)
            if rec:
                bib = fetch(url.replace("/hash/", "/file/").replace("-Abstract-Conference.html", "-Bibtex.bib"))
                rec["bibtex"] = bib.strip()
                rec["venue_year"] = re.search(r"/paper/(\d{4})/", href).group(1)
            return rec
    return None


def read_iclr2023(title):
    data = json.loads(fetch("https://iclr.cc/static/virtual/data/iclr-2023-orals-posters.json") or "{}")
    for r in data.get("results", []):
        if plain(r.get("name", "")) == plain(title):
            return {"title": r["name"], "authors": [a.get("fullname", "") for a in r.get("authors", [])], "year": "2023",
                    "venue": "ICLR 2023, " + str(r.get("decision")), "url": "https://iclr.cc" + str(r.get("virtualsite_url"))}
    return None


def read_iclr2020(title):
    data = json.loads(fetch("https://iclr.cc/virtual_2020/papers.json") or "[]")
    for r in data:
        c = r.get("content", {})
        if plain(c.get("title", "")) == plain(title):
            return {"title": c["title"], "authors": c.get("authors", []), "year": "2020", "venue": "ICLR 2020, accepted papers",
                    "forum": r.get("forum") or r.get("id"), "url": "https://iclr.cc/virtual_2020/poster_%s.html" % r.get("id")}
    return None


def read_iclr2019(title):
    url = "https://iclr.cc/Conferences/2019/Schedule?type=Poster"
    page = fetch(url)
    for m in re.finditer(r'<div class="maincardBody">(.*?)</div>(.*?)<div class="maincardFooter">(.*?)</div>', page, flags=re.S):
        if plain(m.group(1)) == plain(title):
            return {"title": htmllib.unescape(m.group(1)).strip(), "year": "2019", "venue": "ICLR 2019, poster schedule",
                    "authors": [htmllib.unescape(a).strip() for a in m.group(3).split("&middot;")], "url": url}
    return None


# ---------------------------------------------------------------- compare
def compare(bib, rec, kind, ident):
    issues = []
    if plain(bib.get("title", "")) != plain(rec.get("title", "")):
        issues.append(f"title differs: record has '{rec.get('title')}'")
    b, r = [family(a) for a in bib_authors(bib)], [family(a) for a in rec.get("authors", [])]
    if b != r:
        issues.append(f"authors differ: entry has {len(b)} {b}, record has {len(r)} {r}")
    year = rec.get("venue_year") or rec.get("year")
    if year and bib.get("year") != str(year):
        issues.append(f"year: entry {bib.get('year')}, record {year}")
    if kind == "iclr" and rec.get("venue_year") != ident:
        issues.append(f"ICLR year: expected {ident}, the proceedings list it under {rec.get('venue_year')}")
    for f in ("volume", "number", "pages"):
        if rec.get(f) and bib.get(f) and plain(bib[f].replace("--", "-")) != plain(str(rec[f]).replace("--", "-")):
            issues.append(f"{f}: entry {bib[f]}, record {rec[f]}")
    if kind in ("crossref", "jmlr", "acl", "tmlr", "neurips", "iclr") and rec.get("venue"):
        v = bib.get("journal") or bib.get("booktitle") or ""
        if plain(v) != plain(rec["venue"]):
            issues.append(f"venue: entry '{v}', record '{rec['venue']}'")
    if kind.startswith("iclr") and "learningrepresentations" not in plain(bib.get("booktitle", "")):
        issues.append("venue: the entry does not name ICLR")
    if kind == "arxiv" and not re.search(r"arXiv:%s\b" % re.escape(ident), bib.get("journal", "")):
        issues.append("the entry does not carry this arXiv number")
    return issues


def main():
    bib = parse_bib(open(os.path.join(HERE, "custom.bib"), encoding="utf-8").read())
    missing = sorted(set(bib) - set(SOURCES))
    if missing:
        print("entries without a source in this script:", missing)
    records, n_pass = {}, 0
    for key in bib:
        if key not in SOURCES:
            continue
        (kind, ident), rest = SOURCES[key][0], SOURCES[key][1:]
        title = bib[key].get("title", "")
        if kind == "acl":
            rec = from_bib(f"https://aclanthology.org/{ident}.bib", f"https://aclanthology.org/{ident}/")
        elif kind == "jmlr":
            rec = from_bib(f"https://jmlr.org/papers/{ident}.bib", f"https://jmlr.org/papers/{ident}.html")
        elif kind == "tmlr":
            rec = from_bib(f"https://jmlr.org/tmlr/papers/bib/{ident}.bib", f"https://jmlr.org/tmlr/papers/bib/{ident}.bib")
        elif kind == "crossref":
            rec = read_crossref(ident)
        elif kind == "neurips":
            rec = from_meta(ident)
        elif kind == "iclr":
            rec = read_iclr_proceedings(title, ident)
        elif kind == "iclr2023":
            rec = read_iclr2023(title)
        elif kind == "iclr2020":
            rec = read_iclr2020(title)
        elif kind == "iclr2019":
            rec = read_iclr2019(title)
        elif kind == "arxiv":
            rec = from_meta("https://arxiv.org/abs/" + ident)
        time.sleep(2)
        issues = ["record could not be fetched"] if not rec else compare(bib[key], rec, kind, ident)
        for _, arxiv_id in rest:                                          # abstract from arXiv, used for the claim check
            if rec is not None and not rec.get("abstract"):
                ax = from_meta("https://arxiv.org/abs/" + arxiv_id)
                time.sleep(3)
                if ax:
                    rec["abstract"], rec["abstract_from"], rec["arxiv_title"] = ax["abstract"], ax["url"], ax["title"]
        records[key] = {"source": kind, "issues": issues, "record": rec}
        n_pass += not issues
        print(f"{'PASS ' if not issues else 'CHECK'} {key:30s} {kind:9s} {(rec or {}).get('url', '')}")
        for i in issues:
            print("        -", i)
    json.dump(records, open(os.path.join(HERE, "reference_records.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\n{n_pass} of {len(records)} entries match their record in every compared field.")


if __name__ == "__main__":
    main()
