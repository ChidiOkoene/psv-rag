#!/usr/bin/env python3
"""FastAPI web UI for PSV-RAG prototype: live pipeline trace + experiment results dashboard."""
import json
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))
from psv_engine import PSVRAGEngine

app = FastAPI(title="PSV-RAG Prototype UI")
app.mount("/charts", StaticFiles(directory=str(BASE / "charts")), name="charts")

_engine: Optional[PSVRAGEngine] = None


def get_engine() -> PSVRAGEngine:
    global _engine
    if _engine is None:
        _engine = PSVRAGEngine()
    return _engine


class RunRequest(BaseModel):
    query: str
    pipeline: str = "psv_hardened"
    domain: str = "general"
    requires_evidence: bool = True
    domain_gate_enabled: bool = False
    early_abort_enabled: bool = True
    simulated_retrieval_delay_s: float = 0.0


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(BASE / "ui" / "index.html")


@app.get("/api/summary")
def get_summary():
    return json.loads((BASE / "results" / "summary_metrics.json").read_text())


@app.get("/api/samples")
def get_samples():
    return json.loads((BASE / "results" / "sample_traces.json").read_text())


@app.get("/api/corpus")
def get_corpus():
    return json.loads((BASE / "data" / "corpus_manifest.json").read_text())


@app.post("/api/run")
def run_live(req: RunRequest):
    eng = get_engine()
    return eng.run_query(
        query=req.query,
        pipeline=req.pipeline,
        domain=req.domain,
        requires_evidence=req.requires_evidence,
        domain_gate_enabled=req.domain_gate_enabled,
        early_abort_enabled=req.early_abort_enabled,
        simulated_retrieval_delay_s=req.simulated_retrieval_delay_s,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8765)
