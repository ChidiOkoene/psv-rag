#!/usr/bin/env python3
"""Replace 5 off-topic EPMC keyword matches with authentic Economics and Politics/Policy arXiv papers."""
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HEADERS = {"User-Agent": "PSV-RAG-Prototype/0.1 (research prototype)"}

BAD_IDS = {
    "epmc_PMC8783472",  # zero-inflation scRNA-seq
    "epmc_PMC9500039",  # inflation of test accuracy OCT
    "epmc_PMC10904053", # lung inflation
    "epmc_PMC9830443",  # cellular mitophagy regulation
    "epmc_PMC8125386",  # plant responses salt stress regulation
}

def clean_text(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)).strip()

def search_arxiv(search_query: str, domain: str, limit: int, existing_titles: set, trust_score: float = 0.86):
    url = "http://export.arxiv.org/api/query"
    params = {"search_query": search_query, "start": 0, "max_results": limit * 4, "sortBy": "relevance", "sortOrder": "descending"}
    r = requests.get(url, params=params, headers=HEADERS, timeout=20)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for entry in root.findall("a:entry", ns):
        title = clean_text(entry.findtext("a:title", "", ns))
        abstract = clean_text(entry.findtext("a:summary", "", ns))
        aid = entry.findtext("a:id", "", ns).strip()
        published = entry.findtext("a:published", "2024", ns)
        year = int(published[:4]) if published[:4].isdigit() else 2024
        if not title or len(abstract) < 300 or title.lower()[:80] in existing_titles:
            continue
        existing_titles.add(title.lower()[:80])
        short_id = aid.split("/abs/")[-1].split("v")[0]
        out.append({
            "id": f"arxiv_{short_id}",
            "title": title,
            "domain": domain,
            "year": year,
            "source": "arXiv",
            "source_url": aid,
            "trust_score": trust_score,
            "abstract": abstract,
            "full_text": "",
            "has_full_text": False,
        })
        if len(out) >= limit:
            break
    time.sleep(0.4)
    return out

def main():
    papers = [json.loads(l) for l in (DATA_DIR / "papers.jsonl").read_text().splitlines() if l.strip()]
    kept = [p for p in papers if p["id"] not in BAD_IDS]
    existing_titles = {p["title"].lower()[:80] for p in kept}

    new_econ = search_arxiv('cat:econ.GN AND ("monetary policy" OR "minimum wage" OR "carbon tax" OR "inflation" OR "trade")', "economics", 3, existing_titles)
    new_pol = search_arxiv('(cat:cs.CY OR cat:econ.GN) AND ("public policy" OR "election" OR "climate policy" OR "antitrust" OR "data protection")', "politics_policy", 2, existing_titles)
    all_papers = kept + new_econ + new_pol

    by_dom = {}
    for p in all_papers:
        by_dom[p["domain"]] = by_dom.get(p["domain"], 0) + 1
    print(f"Total: {len(all_papers)}, by domain: {by_dom}")
    for p in new_econ + new_pol:
        print("  ADDED:", p["id"], "|", p["domain"], "|", p["year"], "|", p["title"])

    manifest = [
        {
            "id": p["id"],
            "title": p["title"],
            "domain": p["domain"],
            "year": p["year"],
            "source": p["source"],
            "source_url": p["source_url"],
            "trust_score": p["trust_score"],
            "has_full_text": p["has_full_text"],
            "char_count": len(p["abstract"]) + len(p["full_text"]),
        }
        for p in all_papers
    ]
    (DATA_DIR / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2))
    with (DATA_DIR / "papers.jsonl").open("w") as f:
        for p in all_papers:
            f.write(json.dumps(p) + "\n")

if __name__ == "__main__":
    main()
