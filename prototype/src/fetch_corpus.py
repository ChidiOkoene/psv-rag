#!/usr/bin/env python3
"""Fetch 50 openly available research papers across 6 domains from Europe PMC and arXiv."""
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "PSV-RAG-Prototype/0.1 (research prototype)"}

def clean_text(t: str) -> str:
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def fetch_epmc_fulltext(pmcid: str, max_chars: int = 8000) -> str:
    if not pmcid:
        return ""
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return ""
        root = ET.fromstring(r.text)
        parts = []
        for sec in root.findall(".//body//sec"):
            title_el = sec.find("title")
            sec_title = "".join(title_el.itertext()).strip() if title_el is not None else ""
            paras = ["".join(p.itertext()).strip() for p in sec.findall("p")]
            body = " ".join(p for p in paras if p)
            if body:
                parts.append(f"{sec_title}: {body}" if sec_title else body)
            if sum(len(x) for x in parts) >= max_chars:
                break
        text = clean_text("\n\n".join(parts))
        return text[:max_chars]
    except Exception:
        return ""

def search_epmc(query: str, domain: str, limit: int, trust_score: float = 0.90):
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {
        "query": f"{query} AND OPEN_ACCESS:Y AND HAS_ABSTRACT:Y AND FIRST_PDATE:[2021-01-01 TO 2026-12-31]",
        "format": "json",
        "resultType": "core",
        "pageSize": limit * 3,
        "sort": "CITED desc",
    }
    r = requests.get(url, params=params, headers=HEADERS, timeout=20)
    r.raise_for_status()
    results = r.json().get("resultList", {}).get("result", [])
    papers = []
    seen = set()
    for item in results:
        title = clean_text(item.get("title", ""))
        abstract = clean_text(item.get("abstractText", ""))
        if not title or len(abstract) < 300:
            continue
        key = title.lower()[:80]
        if key in seen:
            continue
        seen.add(key)
        pmcid = item.get("pmcid", "")
        year = int(item.get("pubYear", 2023))
        doi = item.get("doi", "")
        source_url = f"https://europepmc.org/article/PMC/{pmcid}" if pmcid else (f"https://doi.org/{doi}" if doi else "")
        if not source_url:
            continue
        full_text = fetch_epmc_fulltext(pmcid, max_chars=7000) if pmcid else ""
        papers.append({
            "id": f"epmc_{pmcid or item.get('id')}",
            "title": title,
            "domain": domain,
            "year": year,
            "source": "Europe PMC",
            "source_url": source_url,
            "trust_score": trust_score,
            "abstract": abstract,
            "full_text": full_text,
            "has_full_text": bool(full_text),
        })
        if len(papers) >= limit:
            break
        time.sleep(0.15)
    return papers

def search_arxiv(search_query: str, domain: str, limit: int, trust_score: float = 0.85):
    url = "http://export.arxiv.org/api/query"
    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": limit * 2,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    r = requests.get(url, params=params, headers=HEADERS, timeout=20)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    papers = []
    seen = set()
    for entry in root.findall("a:entry", ns):
        title = clean_text(entry.findtext("a:title", "", ns))
        abstract = clean_text(entry.findtext("a:summary", "", ns))
        aid = entry.findtext("a:id", "", ns).strip()
        published = entry.findtext("a:published", "2024", ns)
        year = int(published[:4]) if published[:4].isdigit() else 2024
        if not title or len(abstract) < 300:
            continue
        key = title.lower()[:80]
        if key in seen:
            continue
        seen.add(key)
        short_id = aid.split("/abs/")[-1].split("v")[0]
        papers.append({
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
        if len(papers) >= limit:
            break
    time.sleep(0.4)
    return papers

def main():
    all_papers = []
    # 1. Health & Medicine (9 papers from Europe PMC, including dosage/clinical trials)
    print("Fetching Health & Medicine...")
    all_papers.extend(search_epmc('(TITLE:"dosage" OR TITLE:"dose" OR TITLE:"clinical trial") AND (malaria OR diabetes OR hypertension OR vaccine)', "health_medicine", 9, 0.92))

    # 2. Agriculture & Veterinary (9 papers from Europe PMC, regional agronomy / livestock / fertilizer)
    print("Fetching Agriculture & Veterinary...")
    all_papers.extend(search_epmc('(TITLE:"maize" OR TITLE:"cassava" OR TITLE:"rice" OR TITLE:"fertilizer" OR TITLE:"livestock" OR TITLE:"veterinary") AND (yield OR dosage OR Nigeria OR Kenya OR Africa OR regional)', "agriculture_veterinary", 9, 0.90))

    # 3. Economics (8 papers: 4 arXiv econ + 4 Europe PMC economic policy)
    print("Fetching Economics...")
    all_papers.extend(search_arxiv("cat:econ.GN OR cat:econ.EM", "economics", 5, 0.85))
    all_papers.extend(search_epmc('(TITLE:"inflation" OR TITLE:"microfinance" OR TITLE:"carbon tax" OR TITLE:"minimum wage")', "economics", 3, 0.88))

    # 4. Politics & Policy (8 papers: Europe PMC public/climate/regulation policy + arXiv cs.CY)
    print("Fetching Politics & Policy...")
    all_papers.extend(search_epmc('(TITLE:"regulation" OR TITLE:"policy" OR TITLE:"governance") AND (climate OR AI OR public health OR food security)', "politics_policy", 5, 0.88))
    all_papers.extend(search_arxiv('cat:cs.CY AND (policy OR regulation OR governance)', "politics_policy", 3, 0.85))

    # 5. Science (8 papers: Europe PMC climate/biology + arXiv physics/q-bio)
    print("Fetching Science...")
    all_papers.extend(search_epmc('(TITLE:"climate change" OR TITLE:"CRISPR" OR TITLE:"biodiversity" OR TITLE:"battery")', "science", 4, 0.90))
    all_papers.extend(search_arxiv("cat:physics.ao-ph OR cat:q-bio.GN", "science", 4, 0.86))

    # 6. Technology (8 papers: arXiv cs.CL / cs.LG / cs.AI including RAG/LLM/systems)
    print("Fetching Technology...")
    all_papers.extend(search_arxiv('cat:cs.CL AND ("retrieval" OR "hallucination" OR "language model")', "technology", 5, 0.86))
    all_papers.extend(search_arxiv('cat:cs.LG AND ("quantization" OR "federated" OR "efficiency")', "technology", 3, 0.86))

    # Deduplicate by id/title
    dedup = []
    seen = set()
    for p in all_papers:
        k = p["title"].lower()[:80]
        if k not in seen:
            seen.add(k)
            dedup.append(p)

    print(f"Total fetched: {len(dedup)}")
    by_dom = {}
    for p in dedup:
        by_dom[p["domain"]] = by_dom.get(p["domain"], 0) + 1
    print("By domain:", by_dom)
    ft_count = sum(1 for p in dedup if p["has_full_text"])
    print(f"With full text: {ft_count}/{len(dedup)}")

    # Save manifest (lightweight, git-friendly)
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
        for p in dedup
    ]
    (DATA_DIR / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2))
    with (DATA_DIR / "papers.jsonl").open("w") as f:
        for p in dedup:
            f.write(json.dumps(p) + "\n")
    print("Saved corpus_manifest.json and papers.jsonl")

if __name__ == "__main__":
    main()
