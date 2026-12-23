#!/usr/bin/env python3
"""
PSV-RAG Engine: Plain Sequential RAG, PSV-RAG Base, and PSV-RAG Hardened
(with Claim Ledger, Blind Evidence Extraction, NLI Comparator, Targeted Retrieval,
Re-checker, Operationalized Trustworthiness Scale, Domain Gate, and Full Component Trace).
"""
from __future__ import annotations

import concurrent.futures
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import torch
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)

# Limit intra-op threads so parallel threads don't thrash on 8-core CPU
torch.set_num_threads(6)

BASE_DIR = Path(__file__).resolve().parent.parent
QDRANT_PATH = BASE_DIR / "data" / "qdrant_db"
COLLECTION_NAME = "psv_rag_papers"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-xsmall"
DEFAULT_LOCAL_LLM = "Qwen/Qwen2.5-0.5B-Instruct"

HIGH_RISK_PATTERNS = [
    r"\bdosag", r"\bdose\b", r"\bdosing\b", r"\bmg\b", r"\bmg/kg\b",
    r"\bclinical trial\b", r"\bvaccine\b", r"\bplacebo\b", r"\bbooster\b",
    r"\befficacy\b", r"\beffectiveness\b", r"\bmetformin\b", r"\bveterinary\b",
    r"\bregulat", r"\bprotocol\b", r"\bpenalty\b", r"\bfine\b", r"\bexact\b",
    r"\bpercentage\b", r"\bhow many\b", r"\bwhat year", r"\bwhich region",
    r"\bwhere and in what", r"\binterval\b", r"\bmpr\b", r"\bsubsidiz",
    r"\btariff\b", r"\bspot price\b", r"\b2024\b", r"\b2025\b", r"\b2026\b",
]
TIME_SENSITIVE_PATTERNS = [
    r"\b2024\b", r"\b2025\b", r"\b2026\b", r"\bas of\b", r"\blatest\b",
    r"\bcurrent\b", r"\brecent\b", r"\bq[1-4]\b",
]


def split_claims(text: str, max_claims: int = 6) -> List[str]:
    """Split generated prose into atomic factual claim sentences."""
    if not text:
        return []
    cleaned = re.sub(r"\s+", " ", text.strip())
    # Remove bullet markers
    cleaned = re.sub(r"(?:^|\s)[-*•]\s+", " ", cleaned)
    raw_sents = re.split(r"(?<=[.!?])\s+", cleaned)
    claims = []
    for s in raw_sents:
        s = s.strip().strip("-• ")
        if len(s) < 20:
            continue
        # Skip pure meta-filler
        if re.match(r"^(based on|according to the provided|here is|in summary|note that)", s.lower()) and len(s) < 55:
            continue
        claims.append(s)
        if len(claims) >= max_claims:
            break
    if not claims and len(cleaned) >= 10:
        claims = [cleaned]
    return claims


def extract_numbers(text: str) -> List[str]:
    return re.findall(r"\b\d+(?:[.,]\d+)?%?(?:\s*[x×]\s*10\^?\d+)?\b", text)


def calibrate_retrieval_confidence(chunks: List[Dict[str, Any]]) -> Tuple[float, str, float, float]:
    """
    Calibrate BGE-small cosine similarity into [0, 1] confidence.
    Empirically anchored on the 50-paper corpus:
      in-corpus top1 cosine: 0.748 - 0.918
      out-of-corpus top1 cosine: 0.497 - 0.711
    Formula:
      raw = 0.75 * top1 + 0.25 * mean3
      conf = clip((raw - 0.62) / 0.26, 0, 1) * mean_trust
    Bands: high >= 0.65, medium >= 0.35, low < 0.35
    """
    if not chunks:
        return 0.0, "low", 0.0, 0.0
    scores = [c["score"] for c in chunks]
    top1 = float(scores[0])
    mean3 = float(np.mean(scores[:3]))
    mean_trust = float(np.mean([c.get("trust_score", 0.85) for c in chunks[:3]]))
    raw = 0.75 * top1 + 0.25 * mean3
    conf = float(np.clip((raw - 0.62) / 0.26, 0.0, 1.0) * mean_trust)
    band = "high" if conf >= 0.65 else ("medium" if conf >= 0.35 else "low")
    return round(conf, 4), band, round(top1, 4), round(mean3, 4)


def is_high_risk_query(query: str) -> Tuple[bool, List[str]]:
    q = query.lower()
    hits = [pat for pat in HIGH_RISK_PATTERNS if re.search(pat, q)]
    return (len(hits) > 0), hits[:4]


def is_time_sensitive_query(query: str) -> bool:
    q = query.lower()
    return any(re.search(pat, q) for pat in TIME_SENSITIVE_PATTERNS)


class EarlyAbortCriteria(StoppingCriteria):
    """Stops HuggingFace generation immediately if the abort_event is set."""
    def __init__(self, abort_event: threading.Event, min_tokens: int = 8):
        self.abort_event = abort_event
        self.min_tokens = min_tokens
        self.steps = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        self.steps += 1
        return self.steps >= self.min_tokens and self.abort_event.is_set()


class PluggableLLM:
    """
    Supports either an OpenAI-compatible HTTP endpoint (if PSV_LLM_API_KEY /
    OPENROUTER_API_KEY / OPENAI_API_KEY is set) or local Qwen2.5-0.5B-Instruct on CPU.
    """
    def __init__(self, model_name: str = DEFAULT_LOCAL_LLM):
        self.api_key = (
            os.getenv("PSV_LLM_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        )
        self.base_url = os.getenv("PSV_LLM_BASE_URL") or (
            "https://openrouter.ai/api/v1" if os.getenv("OPENROUTER_API_KEY") else "https://api.openai.com/v1"
        )
        self.api_model = os.getenv("PSV_LLM_MODEL") or "gpt-4o-mini"
        self.backend = "openai_compatible" if self.api_key else "local_transformers"
        self.model_name = self.api_model if self.api_key else model_name
        self._lock = threading.Lock()
        self.tokenizer = None
        self.model = None
        if self.backend == "local_transformers":
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
            self.model.eval()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 64,
        abort_event: Optional[threading.Event] = None,
    ) -> Tuple[str, int, bool]:
        """Returns (text, tokens_generated, aborted_early)."""
        if self.backend == "openai_compatible":
            resp = requests.post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.api_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "max_tokens": max_new_tokens,
                    "temperature": 0.0,
                },
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()
            toks = data.get("usage", {}).get("completion_tokens", len(text.split()))
            return text, int(toks), False

        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        in_len = inputs["input_ids"].shape[1]
        criteria = StoppingCriteriaList([EarlyAbortCriteria(abort_event)]) if abort_event is not None else None
        with self._lock, torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                stopping_criteria=criteria,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = out[0][in_len:]
        aborted = bool(abort_event is not None and abort_event.is_set() and len(gen_ids) < max_new_tokens)
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return text, int(len(gen_ids)), aborted


class NLIGrader:
    """Cheap claim-level entailment grader using cross-encoder/nli-deberta-v3-xsmall."""
    def __init__(self, model_name: str = NLI_MODEL_NAME):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        # id2label: {0: 'contradiction', 1: 'entailment', 2: 'neutral'}
        self._lock = threading.Lock()

    def score_pairs(self, premises: List[str], hypotheses: List[str]) -> List[Dict[str, float]]:
        if not premises:
            return []
        with self._lock, torch.no_grad():
            inp = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            )
            logits = self.model(**inp).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        out = []
        for p in probs:
            out.append({
                "contradiction": float(p[0]),
                "entailment": float(p[1]),
                "neutral": float(p[2]),
            })
        return out

    def best_sentence_nli(self, premise_texts: List[str], hypothesis: str, max_sents: int = 8) -> Dict[str, float]:
        """Split long premise texts into MNLI-length sentences and return best entailment & contradiction."""
        sents: List[str] = []
        for t in premise_texts:
            if not t:
                continue
            for s in re.split(r"(?<=[.!?])\s+", t.strip()):
                s = s.strip()
                if len(s) >= 20:
                    sents.append(s[:260])
        if not sents:
            return {"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0}
        h_toks = set(re.findall(r"[a-z0-9]{3,}", hypothesis.lower()))
        sents.sort(key=lambda s: len(h_toks & set(re.findall(r"[a-z0-9]{3,}", s.lower()))), reverse=True)
        chosen = sents[:max_sents]
        scores = self.score_pairs(chosen, [hypothesis] * len(chosen))
        best_ent = max(s["entailment"] for s in scores)
        best_con = max(s["contradiction"] for s in scores)
        return {"entailment": best_ent, "contradiction": best_con, "neutral": max(0.0, 1.0 - max(best_ent, best_con))}


@dataclass
class MonitoringState:
    total_runs: int = 0
    passes: int = 0
    reworks: int = 0
    aborts: int = 0
    abstains: int = 0
    domain_stats: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def record(self, domain: str, action: str, aborted: bool):
        self.total_runs += 1
        d = self.domain_stats.setdefault(domain, {"n": 0, "reworks": 0, "passes": 0})
        d["n"] += 1
        if action == "ship_draft":
            self.passes += 1
            d["passes"] += 1
        elif action in ("patch_draft", "write_from_ledger", "regenerate_grounded", "recheck_regenerated"):
            self.reworks += 1
            d["reworks"] += 1
        elif action == "abstain":
            self.abstains += 1
        if aborted:
            self.aborts += 1

    def predicted_rework(self, domain: str) -> float:
        d = self.domain_stats.get(domain)
        if not d or d["n"] < 2:
            return 0.35  # prior
        return round(d["reworks"] / d["n"], 3)

    def snapshot(self, domain: str) -> Dict[str, Any]:
        n = max(self.total_runs, 1)
        return {
            "total_runs": self.total_runs,
            "running_pass_rate": round(self.passes / n, 3),
            "running_rework_rate": round(self.reworks / n, 3),
            "running_abort_rate": round(self.aborts / n, 3),
            "running_abstain_rate": round(self.abstains / n, 3),
            "domain_rework_estimate": self.predicted_rework(domain),
        }


class PSVRAGEngine:
    def __init__(self, qdrant_path: Path = QDRANT_PATH):
        self.embedder = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
        self.qdrant = QdrantClient(path=str(qdrant_path))
        self.nli = NLIGrader(NLI_MODEL_NAME)
        self.llm = PluggableLLM(DEFAULT_LOCAL_LLM)
        self.monitoring = MonitoringState()
        self._embed_lock = threading.Lock()

    def close(self):
        self.qdrant.close()

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        simulated_delay_s: float = 0.0,
    ) -> Tuple[List[Dict[str, Any]], float, str, float, float, float]:
        t0 = time.perf_counter()
        if simulated_delay_s > 0:
            time.sleep(simulated_delay_s)
        with self._embed_lock:
            vec = self.embedder.encode([query], normalize_embeddings=True)[0].tolist()
        pts = self.qdrant.query_points(collection_name=COLLECTION_NAME, query=vec, limit=top_k).points
        chunks = []
        for p in pts:
            pl = dict(p.payload)
            pl["score"] = round(float(p.score), 4)
            chunks.append(pl)
        conf, band, top1, mean3 = calibrate_retrieval_confidence(chunks)
        dur = time.perf_counter() - t0
        return chunks, conf, band, top1, mean3, dur

    def extract_evidence_blind(self, query: str, chunks: List[Dict[str, Any]], max_claims: int = 6) -> List[Dict[str, Any]]:
        """
        Blind evidence extractor: pulls structured claim fields from retrieved chunks
        WITHOUT seeing the speculative draft (prevents grader anchoring).
        """
        q_tokens = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
        candidates = []
        for ch in chunks[:3]:
            # Strip title prefix when splitting
            body = ch["text"]
            sents = re.split(r"(?<=[.!?])\s+", body)
            for s in sents:
                s = s.strip()
                if len(s) < 35:
                    continue
                s_tokens = set(re.findall(r"[a-z0-9]{3,}", s.lower()))
                overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
                nums = extract_numbers(s)
                # Score salience by query overlap + presence of concrete figures + chunk score
                salience = overlap + (0.20 if nums else 0.0) + 0.35 * ch["score"]
                candidates.append({
                    "text": s[:280],
                    "paper_id": ch["paper_id"],
                    "title": ch["title"],
                    "year": ch["year"],
                    "source": ch["source"],
                    "trust_score": ch["trust_score"],
                    "chunk_score": ch["score"],
                    "numbers": nums[:5],
                    "salience": round(salience, 4),
                })
        # Deduplicate and keep top structured evidence claims
        candidates.sort(key=lambda x: x["salience"], reverse=True)
        out = []
        seen = set()
        for c in candidates:
            k = c["text"][:60].lower()
            if k in seen:
                continue
            seen.add(k)
            out.append(c)
            if len(out) >= max_claims:
                break
        return out

    def compare_and_build_ledger(
        self,
        draft_claims: List[str],
        evidence_claims: List[Dict[str, Any]],
        retrieval_conf: float,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], int, bool]:
        """
        Entailment-first comparator + claim ledger + omission detector + source conflict detector.
        Returns: (ledger_entries, omissions, comparator_pairs, ambiguous_count, source_conflict)
        """
        if not draft_claims:
            return [], evidence_claims[:2], [], 0, False
        if not evidence_claims or retrieval_conf < 0.20:
            ledger = [
                {
                    "claim": c,
                    "verdict": "unsupported",
                    "p_entail": 0.0,
                    "p_contra": 0.0,
                    "p_neutral": 1.0,
                    "evidence_text": "",
                    "paper_id": None,
                    "targeted_retrieved": False,
                }
                for c in draft_claims
            ]
            return ledger, [], [], 0, False

        # Batch NLI: every (evidence_claim, draft_claim) pair
        top_ev = evidence_claims[:4]
        premises, hypotheses, meta = [], [], []
        for ci, c in enumerate(draft_claims):
            for ei, ev in enumerate(top_ev):
                premises.append(ev["text"])
                hypotheses.append(c)
                meta.append((ci, ei))

        scores = self.nli.score_pairs(premises, hypotheses)

        # Group scores per draft claim
        per_claim: Dict[int, List[Tuple[int, Dict[str, float]]]] = {i: [] for i in range(len(draft_claims))}
        comp_pairs = []
        ambiguous_count = 0
        for (ci, ei), sc in zip(meta, scores):
            per_claim[ci].append((ei, sc))
            max_p = max(sc["entailment"], sc["contradiction"], sc["neutral"])
            if max_p < 0.65:
                ambiguous_count += 1
            comp_pairs.append({
                "claim_idx": ci,
                "evidence_idx": ei,
                "paper_id": top_ev[ei]["paper_id"],
                "entailment": round(sc["entailment"], 3),
                "contradiction": round(sc["contradiction"], 3),
                "neutral": round(sc["neutral"], 3),
            })

        ledger = []
        for ci, c in enumerate(draft_claims):
            pairs = per_claim[ci]
            best_ent_ei, best_ent = max(pairs, key=lambda x: x[1]["entailment"])
            best_con_ei, best_con = max(pairs, key=lambda x: x[1]["contradiction"])

            # Check numeric mismatch heuristic for stale/contradicted figures
            c_nums = set(extract_numbers(c))
            ev_nums = set(top_ev[best_ent_ei]["numbers"])
            num_conflict = bool(c_nums and ev_nums and len(c_nums & ev_nums) == 0)

            if best_con["contradiction"] >= 0.45 and best_con["contradiction"] > best_ent["entailment"]:
                verdict = "contradicted"
                chosen_ei = best_con_ei
                sc_chosen = best_con
            elif best_ent["entailment"] >= 0.55 and not num_conflict:
                verdict = "supported"
                chosen_ei = best_ent_ei
                sc_chosen = best_ent
            elif num_conflict and (best_ent["entailment"] >= 0.30 or best_con["contradiction"] >= 0.25):
                # Stale or wrong figure
                verdict = "stale" if any(re.match(r"^(19|20)\d{2}$", n) for n in c_nums) else "contradicted"
                chosen_ei = best_ent_ei
                sc_chosen = best_ent
            else:
                verdict = "unsupported"
                chosen_ei = best_ent_ei
                sc_chosen = best_ent

            ledger.append({
                "claim": c,
                "verdict": verdict,
                "p_entail": round(sc_chosen["entailment"], 3),
                "p_contra": round(sc_chosen["contradiction"], 3),
                "p_neutral": round(sc_chosen["neutral"], 3),
                "evidence_text": top_ev[chosen_ei]["text"],
                "paper_id": top_ev[chosen_ei]["paper_id"],
                "targeted_retrieved": False,
            })

        # Omission check: does top numeric/salient evidence claim get entailed by draft?
        draft_joined = " ".join(draft_claims)
        omissions = []
        om_prems = [draft_joined] * min(2, len(top_ev))
        om_hyps = [ev["text"] for ev in top_ev[:2]]
        om_scores = self.nli.score_pairs(om_prems, om_hyps)
        for ev, sc in zip(top_ev[:2], om_scores):
            ev_nums = set(ev["numbers"])
            draft_nums = set(extract_numbers(draft_joined))
            missing_key_num = bool(ev_nums and len(ev_nums & draft_nums) == 0)
            if sc["entailment"] < 0.45 and (missing_key_num or ev["salience"] >= 0.65):
                omissions.append({
                    "evidence_text": ev["text"],
                    "paper_id": ev["paper_id"],
                    "p_draft_entails_ev": round(sc["entailment"], 3),
                    "missing_numbers": list(ev_nums - draft_nums)[:4],
                })

        # Source conflict check between top 2 evidence claims from different papers
        source_conflict = False
        if len(top_ev) >= 2 and top_ev[0]["paper_id"] != top_ev[1]["paper_id"]:
            sc_pair = self.nli.score_pairs([top_ev[0]["text"]], [top_ev[1]["text"]])[0]
            if sc_pair["contradiction"] >= 0.65:
                source_conflict = True

        return ledger, omissions, comp_pairs[:16], ambiguous_count, source_conflict

    def targeted_retrieve_unsupported(
        self,
        ledger: List[Dict[str, Any]],
        max_budget: int = 2,
    ) -> Tuple[int, int, float]:
        """For unsupported claims, run targeted Qdrant retrieval within budget and re-grade."""
        t0 = time.perf_counter()
        queries_run = 0
        upgraded = 0
        for entry in ledger:
            if entry["verdict"] != "unsupported":
                continue
            if queries_run >= max_budget:
                break
            queries_run += 1
            chunks, conf, _, _, _, _ = self.retrieve(entry["claim"], top_k=2, simulated_delay_s=0.0)
            if not chunks or conf < 0.35:
                continue
            sc = self.nli.score_pairs([chunks[0]["text"][:350]], [entry["claim"]])[0]
            entry["targeted_retrieved"] = True
            if sc["entailment"] >= 0.55:
                entry["verdict"] = "supported"
                entry["p_entail"] = round(sc["entailment"], 3)
                entry["evidence_text"] = chunks[0]["text"][:260]
                entry["paper_id"] = chunks[0]["paper_id"]
                upgraded += 1
            elif sc["contradiction"] >= 0.45:
                entry["verdict"] = "contradicted"
                entry["p_contra"] = round(sc["contradiction"], 3)
                entry["evidence_text"] = chunks[0]["text"][:260]
                entry["paper_id"] = chunks[0]["paper_id"]
        return queries_run, upgraded, time.perf_counter() - t0

    def compute_trust_score(
        self,
        answer_text: str,
        evidence_claims: List[Dict[str, Any]],
        retrieval_conf: float,
        source_conflict: bool,
        action: str,
        recheck_passed: Optional[bool],
        chunks: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[float, str, Dict[str, Any]]:
        """
        Operationalized Trustworthiness Scale in [0, 1].
        Formula for shipped answers:
          Trust = clip(0.45*s_rate + 0.25*r_conf + 0.15*agree + 0.15*(1 - u_rate)
                       - 0.50*c_rate - 0.15*unsourced_pen + recheck_bonus, 0, 1)
        Bands:
          abstain: pipeline abstained (honest non-answer)
          high:    >= 0.72
          medium:  0.45 <= score < 0.72
          low:     < 0.45
        """
        if action == "abstain":
            return 0.0, "abstain", {
                "s_rate": 0.0,
                "c_rate": 0.0,
                "u_rate": 0.0,
                "r_conf": round(retrieval_conf, 3),
                "source_agreement": 1.0,
                "unsourced_penalty": 0.0,
                "recheck_bonus": 0.0,
                "abstained": True,
            }

        ans_claims = split_claims(answer_text, max_claims=5)
        if not ans_claims or (not evidence_claims and not chunks) or retrieval_conf < 0.20:
            s_rate, c_rate, u_rate = 0.0, 0.0, 1.0
        else:
            ev_texts = [c["text"] for c in (chunks or [])[:3]] + [e["text"] for e in evidence_claims[:4]]
            sup, con = 0, 0
            for c in ans_claims:
                sc = self.nli.best_sentence_nli(ev_texts, c, max_sents=8)
                if sc["contradiction"] >= 0.55 and sc["contradiction"] > sc["entailment"]:
                    con += 1
                elif sc["entailment"] >= 0.48:
                    sup += 1
            n = len(ans_claims)
            s_rate = sup / n
            c_rate = con / n
            u_rate = max(0.0, (n - sup - con) / n)

        agree = 0.5 if source_conflict else 1.0
        unsourced_pen = 1.0 if action == "ship_unsourced" else 0.0
        recheck_bonus = 0.05 if recheck_passed is True else 0.0

        raw_trust = (
            0.45 * s_rate
            + 0.25 * retrieval_conf
            + 0.15 * agree
            + 0.15 * (1.0 - u_rate)
            - 0.50 * c_rate
            - 0.15 * unsourced_pen
            + recheck_bonus
        )
        score = round(float(np.clip(raw_trust, 0.0, 1.0)), 4)
        band = "high" if score >= 0.72 else ("medium" if score >= 0.45 else "low")
        return score, band, {
            "s_rate": round(s_rate, 3),
            "c_rate": round(c_rate, 3),
            "u_rate": round(u_rate, 3),
            "r_conf": round(retrieval_conf, 3),
            "source_agreement": agree,
            "unsourced_penalty": unsourced_pen,
            "recheck_bonus": recheck_bonus,
            "abstained": False,
        }

    def evaluate_against_gold(
        self,
        answer_text: str,
        gold_evidence: str,
        action: str,
        gold_abstract: str = "",
    ) -> Dict[str, Any]:
        """Independent factual precision evaluation against gold evidence + gold paper abstract."""
        if not gold_evidence:
            return {
                "gold_applicable": False,
                "gold_precision": None,
                "gold_entailment": None,
                "gold_contradiction": None,
                "correct_abstention": (action == "abstain"),
            }
        if action == "abstain":
            return {
                "gold_applicable": True,
                "gold_precision": 0.0,
                "gold_entailment": 0.0,
                "gold_contradiction": 0.0,
                "correct_abstention": False,
            }
        claims = split_claims(answer_text, max_claims=5)
        if not claims:
            return {"gold_applicable": True, "gold_precision": 0.0, "gold_entailment": 0.0, "gold_contradiction": 0.0}
        prems = [gold_evidence] + ([gold_abstract] if gold_abstract else [])
        scores = []
        supported = 0
        contra = 0
        gold_nums = set(extract_numbers(gold_evidence + " " + (gold_abstract or "")))
        for c in claims:
            sc_all = self.nli.best_sentence_nli(prems, c, max_sents=8)
            sc_gold = self.nli.best_sentence_nli([gold_evidence], c, max_sents=4)
            best_ent = sc_all["entailment"]
            best_con = sc_gold["contradiction"]
            scores.append({"entailment": best_ent, "contradiction": best_con})
            c_nums = set(extract_numbers(c))
            wrong_num = bool(c_nums and gold_nums and len(c_nums & gold_nums) == 0)
            if (best_con >= 0.55 and best_con > best_ent) or (wrong_num and best_ent < 0.65):
                contra += 1
            elif best_ent >= 0.45:
                supported += 1
        prec = supported / len(claims)
        return {
            "gold_applicable": True,
            "gold_precision": round(float(prec), 4),
            "gold_entailment": round(float(np.mean([s["entailment"] for s in scores])), 4),
            "gold_contradiction": round(float(contra / len(claims)), 4),
            "claims_checked": len(claims),
        }

    def _gen_draft(self, query: str, abort_event: Optional[threading.Event] = None) -> Tuple[str, int, bool, float]:
        t0 = time.perf_counter()
        sys_p = "You are a concise scientific assistant. Answer the question directly in 2-3 factual sentences."
        text, toks, aborted = self.llm.generate(sys_p, query, max_new_tokens=60, abort_event=abort_event)
        return text, toks, aborted, time.perf_counter() - t0

    def _gen_grounded(self, query: str, chunks: List[Dict[str, Any]]) -> Tuple[str, int, float]:
        t0 = time.perf_counter()
        ctx = "\n\n".join(f"[{c['paper_id']} | {c['year']}] {c['text'][:420]}" for c in chunks[:3])
        sys_p = "Answer the question concisely in 2-3 factual sentences using ONLY the provided evidence. Preserve exact numbers, dates, dosages, and locations from the evidence."
        user_p = f"Evidence:\n{ctx}\n\nQuestion: {query}\nAnswer:"
        text, toks, _ = self.llm.generate(sys_p, user_p, max_new_tokens=64)
        return text, toks, time.perf_counter() - t0

    def _gen_patch(self, query: str, draft: str, ledger: List[Dict[str, Any]], omissions: List[Dict[str, Any]]) -> Tuple[str, int, float]:
        t0 = time.perf_counter()
        notes = []
        for e in ledger:
            if e["verdict"] != "supported":
                notes.append(f"- Flagged ({e['verdict']}): {e['claim']} | Evidence: {e['evidence_text'][:200]}")
        for o in omissions:
            notes.append(f"- Missing caveat: {o['evidence_text'][:200]}")
        sys_p = "Edit the draft to fix the flagged claims and include missing facts from the evidence. Keep it concise (2-3 sentences)."
        user_p = f"Question: {query}\nDraft: {draft}\nCorrections:\n" + "\n".join(notes[:4]) + "\nRevised answer:"
        text, toks, _ = self.llm.generate(sys_p, user_p, max_new_tokens=64)
        return text, toks, time.perf_counter() - t0

    def _gen_from_ledger(
        self,
        query: str,
        ledger: List[Dict[str, Any]],
        evidence_claims: List[Dict[str, Any]],
        source_conflict: bool,
    ) -> Tuple[str, int, float]:
        """Hardened Writer: composes final answer strictly from the verified ledger & evidence, NEVER seeing the draft."""
        t0 = time.perf_counter()
        facts = []
        for e in ledger:
            if e["verdict"] == "supported":
                facts.append(f"[VERIFIED] {e['claim']}")
        for ev in evidence_claims[:3]:
            facts.append(f"[EVIDENCE {ev['paper_id']}, {ev['year']}] {ev['text'][:240]}")
        conflict_note = " Note: retrieved sources show conflicting evidence; state the disagreement." if source_conflict else ""
        sys_p = (
            "Write a concise 2-3 sentence answer to the question using ONLY the verified facts and evidence below. "
            "Preserve exact numbers, dosages, dates, and places." + conflict_note
        )
        user_p = f"Question: {query}\nSettled facts:\n" + "\n".join(facts[:5]) + "\nFinal answer:"
        text, toks, _ = self.llm.generate(sys_p, user_p, max_new_tokens=64)
        return text, toks, time.perf_counter() - t0

    def run_query(
        self,
        query: str,
        pipeline: str = "psv_hardened",  # plain_rag | psv_base | psv_hardened
        domain: str = "general",
        requires_evidence: bool = True,
        domain_gate_enabled: bool = False,
        early_abort_enabled: bool = True,
        simulated_retrieval_delay_s: float = 0.0,
        load_factor: float = 0.25,
        gold_evidence: str = "",
        gold_abstract: str = "",
    ) -> Dict[str, Any]:
        """Run one query end-to-end and return a complete architectural trace + metrics."""
        t_start = time.perf_counter()
        ms = lambda: round((time.perf_counter() - t_start) * 1000.0, 1)

        trace: Dict[str, Any] = {
            "query": query,
            "pipeline": pipeline,
            "domain": domain,
            "simulated_retrieval_delay_s": simulated_retrieval_delay_s,
            "domain_gate_enabled": domain_gate_enabled,
            "components": {},
        }

        # 1. ROUTER
        r_start = ms()
        high_risk, risk_hits = is_high_risk_query(query)
        time_sens = is_time_sensitive_query(query)
        pred_rework = self.monitoring.predicted_rework(domain)
        if pipeline == "plain_rag":
            route_decision = "sequential_rag"
            route_reason = "Plain sequential RAG baseline: retrieve first, then generate grounded."
        elif load_factor >= 0.85:
            route_decision = "sequential_rag"
            route_reason = f"System under high load ({load_factor:.0%}): skipping speculation."
        elif pipeline == "psv_hardened" and domain_gate_enabled and high_risk:
            route_decision = "gate_grounded"
            route_reason = f"Domain gate triggered ({', '.join(risk_hits[:3])}): skipping speculative draft for grounded generation."
        else:
            route_decision = "speculate"
            route_reason = (
                f"Parallel speculative drafting enabled (spare compute {1-load_factor:.0%}, "
                f"predicted rework {pred_rework:.0%}, domain_gate={'ON' if domain_gate_enabled else 'OFF'})."
            )
        trace["components"]["router"] = {
            "status": "executed",
            "decision": route_decision,
            "reason": route_reason,
            "high_risk_detected": high_risk,
            "risk_triggers": risk_hits,
            "time_sensitive": time_sens,
            "predicted_rework": pred_rework,
            "load_factor": load_factor,
            "start_ms": r_start,
            "end_ms": ms(),
            "duration_ms": round(ms() - r_start, 1),
        }

        # =============== SEQUENTIAL / GATED PATH ===============
        if route_decision in ("sequential_rag", "gate_grounded"):
            trace["components"]["drafter"] = {"status": "skipped", "reason": route_reason, "duration_ms": 0.0}
            trace["components"]["claim_extractor"] = {"status": "skipped", "reason": "No speculative draft", "duration_ms": 0.0}

            ret_s = ms()
            chunks, r_conf, r_band, top1, mean3, r_dur = self.retrieve(query, top_k=4, simulated_delay_s=simulated_retrieval_delay_s)
            ret_e = ms()
            trace["components"]["retriever"] = {
                "status": "executed",
                "chunks": chunks,
                "raw_top1": top1,
                "raw_mean3": mean3,
                "confidence": r_conf,
                "confidence_band": r_band,
                "start_ms": ret_s,
                "end_ms": ret_e,
                "duration_ms": round(r_dur * 1000.0, 1),
            }

            ev_s = ms()
            ev_claims = self.extract_evidence_blind(query, chunks)
            trace["components"]["evidence_extractor"] = {
                "status": "executed" if pipeline == "psv_hardened" else "skipped",
                "evidence_claims": ev_claims,
                "start_ms": ev_s,
                "end_ms": ms(),
                "duration_ms": round(ms() - ev_s, 1),
            }
            trace["components"]["comparator"] = {"status": "skipped", "reason": "Direct grounded generation", "duration_ms": 0.0}
            trace["components"]["claim_ledger"] = {"status": "skipped", "reason": "Direct grounded generation", "duration_ms": 0.0}
            trace["components"]["targeted_retriever"] = {"status": "skipped", "reason": "Direct grounded generation", "duration_ms": 0.0}

            w_s = ms()
            if pipeline == "psv_hardened" and r_band == "low" and (requires_evidence or high_risk):
                action = "abstain"
                final_text = (
                    f"Abstaining: retrieved evidence confidence is low ({r_conf:.2f}) and does not verify the required "
                    f"specifics for this query. Closest corpus document: {chunks[0]['title']} ({chunks[0]['year']})."
                    if chunks else "Abstaining: no relevant evidence found in the corpus."
                )
                g_dur = 0.0
            else:
                action = "gate_grounded" if route_decision == "gate_grounded" else "sequential_grounded"
                final_text, _, g_dur = self._gen_grounded(query, chunks)
            w_e = ms()
            trace["components"]["writer"] = {
                "status": "executed",
                "mode": action,
                "answer_text": final_text,
                "start_ms": w_s,
                "end_ms": w_e,
                "duration_ms": round(g_dur * 1000.0, 1),
            }

            # Optional re-checker on gated hardened path
            recheck_passed = None
            if pipeline == "psv_hardened" and action != "abstain":
                rc_s = ms()
                ans_claims = split_claims(final_text, max_claims=5)
                ev_ctx = " ".join(e["text"] for e in ev_claims[:3])[:900]
                rc_scores = self.nli.score_pairs([ev_ctx] * len(ans_claims), ans_claims) if ans_claims and ev_ctx else []
                recheck_passed = not any(sc["contradiction"] >= 0.50 for sc in rc_scores)
                trace["components"]["rechecker"] = {
                    "status": "executed",
                    "passed": recheck_passed,
                    "regenerated_after_fail": False,
                    "sentences_checked": len(ans_claims),
                    "start_ms": rc_s,
                    "end_ms": ms(),
                    "duration_ms": round(ms() - rc_s, 1),
                }
            else:
                trace["components"]["rechecker"] = {"status": "skipped", "reason": "Not used in this mode", "duration_ms": 0.0}

            trust, trust_band, trust_comp = self.compute_trust_score(
                final_text, ev_claims, r_conf, False, action, recheck_passed, chunks=chunks
            )
            gold_eval = self.evaluate_against_gold(final_text, gold_evidence, action, gold_abstract=gold_abstract)
            self.monitoring.record(domain, action, aborted=False)
            trace["components"]["answer"] = {
                "status": "executed",
                "final_text": final_text,
                "routing_action": action,
                "trust_score": trust,
                "trust_band": trust_band,
                "trust_components": trust_comp,
            }
            trace["components"]["monitoring"] = self.monitoring.snapshot(domain)
            total_s = time.perf_counter() - t_start
            trace["timings"] = {
                "R_s": round(r_dur, 4),
                "G_s": round(g_dur, 4),
                "V_s": round(trace["components"]["rechecker"]["duration_ms"] / 1000.0, 4),
                "F_s": 0.0,
                "R2_s": 0.0,
                "total_s": round(total_s, 4),
            }
            trace["metrics"] = {
                "action": action,
                "aborted_early": False,
                "draft_passed": False,
                "reworked": False,
                "abstained": (action == "abstain"),
                "omission_count": 0,
                "draft_error_detected": False,
                "trust_score": trust,
                "trust_band": trust_band,
                **gold_eval,
            }
            return trace

        # =============== PARALLEL SPECULATIVE PATH (PSV-RAG Base & Hardened) ===============
        abort_event = threading.Event()
        draft_box: Dict[str, Any] = {}
        ret_box: Dict[str, Any] = {}

        def _run_drafter():
            s = ms()
            txt, toks, aborted, dur = self._gen_draft(query, abort_event=abort_event if early_abort_enabled else None)
            draft_box.update({"text": txt, "tokens": toks, "aborted": aborted, "dur": dur, "start_ms": s, "end_ms": ms()})

        def _run_retriever():
            s = ms()
            chunks, conf, band, top1, mean3, dur = self.retrieve(query, top_k=4, simulated_delay_s=simulated_retrieval_delay_s)
            e = ms()
            ret_box.update({
                "chunks": chunks, "conf": conf, "band": band, "top1": top1, "mean3": mean3,
                "dur": dur, "start_ms": s, "end_ms": e,
            })
            # Early abort policy: if high-confidence retrieval finishes while draft is still running
            # AND query is time-sensitive (or high-risk in hardened when gate is off), abort draft early!
            if early_abort_enabled and band == "high" and time_sens and "end_ms" not in draft_box:
                abort_event.set()

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_d = pool.submit(_run_drafter)
            f_r = pool.submit(_run_retriever)
            f_d.result()
            f_r.result()

        chunks = ret_box["chunks"]
        r_conf = ret_box["conf"]
        r_band = ret_box["band"]
        r_dur = ret_box["dur"]
        g_dur = draft_box["dur"]
        draft_text = draft_box["text"]
        aborted_early = bool(draft_box["aborted"])

        trace["components"]["drafter"] = {
            "status": "executed",
            "draft_text": draft_text,
            "tokens_generated": draft_box["tokens"],
            "aborted_early": aborted_early,
            "abort_reason": "High-confidence retrieval won race on time-sensitive query" if aborted_early else "",
            "start_ms": draft_box["start_ms"],
            "end_ms": draft_box["end_ms"],
            "duration_ms": round(g_dur * 1000.0, 1),
        }
        trace["components"]["retriever"] = {
            "status": "executed",
            "chunks": chunks,
            "raw_top1": ret_box["top1"],
            "raw_mean3": ret_box["mean3"],
            "confidence": r_conf,
            "confidence_band": r_band,
            "start_ms": ret_box["start_ms"],
            "end_ms": ret_box["end_ms"],
            "duration_ms": round(r_dur * 1000.0, 1),
        }

        # Handle early abort directly
        if aborted_early:
            ev_claims = self.extract_evidence_blind(query, chunks)
            trace["components"]["claim_extractor"] = {"status": "skipped", "reason": "Draft aborted early", "duration_ms": 0.0}
            trace["components"]["evidence_extractor"] = {"status": "executed", "evidence_claims": ev_claims, "duration_ms": 1.0}
            trace["components"]["comparator"] = {"status": "skipped", "reason": "Draft aborted early", "duration_ms": 0.0}
            trace["components"]["claim_ledger"] = {"status": "skipped", "reason": "Draft aborted early", "duration_ms": 0.0}
            trace["components"]["targeted_retriever"] = {"status": "skipped", "reason": "Draft aborted early", "duration_ms": 0.0}

            w_s = ms()
            final_text, _, f_dur = self._gen_grounded(query, chunks)
            action = "abort_regenerate"
            trace["components"]["writer"] = {
                "status": "executed", "mode": action, "answer_text": final_text,
                "start_ms": w_s, "end_ms": ms(), "duration_ms": round(f_dur * 1000.0, 1),
            }
            trace["components"]["rechecker"] = {"status": "skipped", "reason": "Direct grounded after early abort", "duration_ms": 0.0}
            trust, trust_band, trust_comp = self.compute_trust_score(final_text, ev_claims, r_conf, False, action, None, chunks=chunks)
            gold_eval = self.evaluate_against_gold(final_text, gold_evidence, action, gold_abstract=gold_abstract)
            self.monitoring.record(domain, action, aborted=True)
            trace["components"]["answer"] = {
                "status": "executed", "final_text": final_text, "routing_action": action,
                "trust_score": trust, "trust_band": trust_band, "trust_components": trust_comp,
            }
            trace["components"]["monitoring"] = self.monitoring.snapshot(domain)
            trace["timings"] = {
                "R_s": round(r_dur, 4), "G_s": round(g_dur, 4), "V_s": 0.0,
                "F_s": round(f_dur, 4), "R2_s": 0.0, "total_s": round(time.perf_counter() - t_start, 4),
            }
            trace["metrics"] = {
                "action": action, "aborted_early": True, "draft_passed": False, "reworked": True,
                "abstained": False, "omission_count": 0, "draft_error_detected": True,
                "trust_score": trust, "trust_band": trust_band, **gold_eval,
            }
            return trace

        # 2. CLAIM EXTRACTOR + BLIND EVIDENCE EXTRACTOR
        v_t0 = time.perf_counter()
        ce_s = ms()
        draft_claims = split_claims(draft_text, max_claims=5)
        trace["components"]["claim_extractor"] = {
            "status": "executed",
            "claims": draft_claims,
            "start_ms": ce_s,
            "end_ms": ms(),
            "duration_ms": round(ms() - ce_s, 1),
        }

        ee_s = ms()
        ev_claims = self.extract_evidence_blind(query, chunks)
        trace["components"]["evidence_extractor"] = {
            "status": "executed",
            "evidence_claims": ev_claims,
            "start_ms": ee_s,
            "end_ms": ms(),
            "duration_ms": round(ms() - ee_s, 1),
        }

        # 3. COMPARATOR + CLAIM LEDGER
        cmp_s = ms()
        ledger, omissions, comp_pairs, ambig_count, source_conflict = self.compare_and_build_ledger(
            draft_claims, ev_claims, r_conf
        )
        cmp_e = ms()
        trace["components"]["comparator"] = {
            "status": "executed",
            "pairs_scored": len(comp_pairs),
            "ambiguous_pairs": ambig_count,
            "source_conflict": source_conflict,
            "omissions": omissions,
            "sample_pairs": comp_pairs[:8],
            "start_ms": cmp_s,
            "end_ms": cmp_e,
            "duration_ms": round(cmp_e - cmp_s, 1),
        }

        # 4. TARGETED RETRIEVER (Hardened only, for unsupported claims when retrieval wasn't empty)
        r2_dur = 0.0
        if pipeline == "psv_hardened" and any(e["verdict"] == "unsupported" for e in ledger) and r_conf >= 0.30:
            tr_s = ms()
            tr_queries, tr_upgraded, r2_dur = self.targeted_retrieve_unsupported(ledger, max_budget=2)
            trace["components"]["targeted_retriever"] = {
                "status": "executed",
                "queries_run": tr_queries,
                "upgraded_claims": tr_upgraded,
                "start_ms": tr_s,
                "end_ms": ms(),
                "duration_ms": round(r2_dur * 1000.0, 1),
            }
        else:
            trace["components"]["targeted_retriever"] = {
                "status": "skipped",
                "reason": "Base pipeline or no eligible unsupported claims",
                "queries_run": 0,
                "upgraded_claims": 0,
                "duration_ms": 0.0,
            }

        verdict_counts = {
            "supported": sum(1 for e in ledger if e["verdict"] == "supported"),
            "contradicted": sum(1 for e in ledger if e["verdict"] == "contradicted"),
            "stale": sum(1 for e in ledger if e["verdict"] == "stale"),
            "unsupported": sum(1 for e in ledger if e["verdict"] == "unsupported"),
        }
        trace["components"]["claim_ledger"] = {
            "status": "executed",
            "entries": ledger,
            "verdict_counts": verdict_counts,
            "omission_count": len(omissions),
            "duration_ms": round((time.perf_counter() - v_t0) * 1000.0, 1),
        }
        v_dur = time.perf_counter() - v_t0

        # 5. ROUTING & WRITER
        w_s = ms()
        f_dur = 0.0
        n_claims = max(len(ledger), 1)
        has_contra = verdict_counts["contradicted"] > 0
        has_stale = verdict_counts["stale"] > 0
        has_unsup = verdict_counts["unsupported"] > 0
        has_omission = len(omissions) > 0
        draft_error_detected = has_contra or has_stale or has_unsup or has_omission

        if r_band == "low":
            if pipeline == "psv_hardened" and (requires_evidence or high_risk):
                action = "abstain"
                final_text = (
                    f"Abstaining: retrieved evidence confidence is low ({r_conf:.2f}) and could not verify this "
                    f"evidence-requiring query. Closest document: {chunks[0]['title']} ({chunks[0]['year']})."
                    if chunks else "Abstaining: no relevant evidence found."
                )
            else:
                action = "ship_unsourced"
                final_text = f"[Unsourced — low retrieval confidence {r_conf:.2f}] {draft_text}"
        elif not draft_error_detected:
            action = "ship_draft"
            final_text = draft_text
        elif pipeline == "psv_base":
            # Base routing: minor staleness/omission -> surgical patch; contradiction/majority unsupported -> regenerate
            if has_contra or (verdict_counts["unsupported"] > n_claims / 2):
                action = "regenerate_grounded"
                final_text, _, f_dur = self._gen_grounded(query, chunks)
            else:
                action = "patch_draft"
                final_text, _, f_dur = self._gen_patch(query, draft_text, ledger, omissions)
        else:
            # Hardened routing: write from the claim ledger (never edit the draft), or full regenerate if core premise fell
            if verdict_counts["supported"] == 0 and has_contra:
                action = "regenerate_grounded"
                final_text, _, f_dur = self._gen_grounded(query, chunks)
            else:
                action = "write_from_ledger"
                final_text, _, f_dur = self._gen_from_ledger(query, ledger, ev_claims, source_conflict)

        trace["components"]["writer"] = {
            "status": "executed",
            "mode": action,
            "answer_text": final_text,
            "start_ms": w_s,
            "end_ms": ms(),
            "duration_ms": round(f_dur * 1000.0, 1),
        }

        # 6. RE-CHECKER (Hardened only, when answer was rewritten/patched)
        recheck_passed = None
        v2_dur = 0.0
        if pipeline == "psv_hardened" and action in ("write_from_ledger", "regenerate_grounded"):
            rc_t0 = time.perf_counter()
            rc_s = ms()
            ans_claims = split_claims(final_text, max_claims=5)
            ev_ctx = " ".join(e["text"] for e in ev_claims[:3])[:900]
            rc_scores = self.nli.score_pairs([ev_ctx] * len(ans_claims), ans_claims) if ans_claims and ev_ctx else []
            recheck_passed = not any(sc["contradiction"] >= 0.50 for sc in rc_scores)
            regenerated_after_fail = False
            if not recheck_passed:
                final_text, _, extra_f = self._gen_grounded(query, chunks)
                f_dur += extra_f
                action = "recheck_regenerated"
                regenerated_after_fail = True
            v2_dur = time.perf_counter() - rc_t0
            trace["components"]["rechecker"] = {
                "status": "executed",
                "passed": recheck_passed,
                "regenerated_after_fail": regenerated_after_fail,
                "sentences_checked": len(ans_claims),
                "start_ms": rc_s,
                "end_ms": ms(),
                "duration_ms": round(v2_dur * 1000.0, 1),
            }
        else:
            trace["components"]["rechecker"] = {
                "status": "skipped",
                "reason": "Not needed for shipped/abstained/base answer",
                "duration_ms": 0.0,
            }

        # 7. TRUSTWORTHINESS + GOLD EVAL + MONITORING
        trust, trust_band, trust_comp = self.compute_trust_score(
            final_text, ev_claims, r_conf, source_conflict, action, recheck_passed, chunks=chunks
        )
        gold_eval = self.evaluate_against_gold(final_text, gold_evidence, action, gold_abstract=gold_abstract)
        draft_gold_eval = self.evaluate_against_gold(draft_text, gold_evidence, "ship_draft", gold_abstract=gold_abstract) if gold_evidence else {}
        self.monitoring.record(domain, action, aborted=False)

        trace["components"]["answer"] = {
            "status": "executed",
            "final_text": final_text,
            "routing_action": action,
            "trust_score": trust,
            "trust_band": trust_band,
            "trust_components": trust_comp,
        }
        trace["components"]["monitoring"] = self.monitoring.snapshot(domain)
        trace["timings"] = {
            "R_s": round(r_dur, 4),
            "G_s": round(g_dur, 4),
            "V_s": round(v_dur + v2_dur, 4),
            "F_s": round(f_dur, 4),
            "R2_s": round(r2_dur, 4),
            "total_s": round(time.perf_counter() - t_start, 4),
        }
        trace["metrics"] = {
            "action": action,
            "aborted_early": False,
            "draft_passed": (action == "ship_draft"),
            "reworked": action in ("patch_draft", "write_from_ledger", "regenerate_grounded", "recheck_regenerated"),
            "abstained": (action == "abstain"),
            "omission_count": len(omissions),
            "draft_error_detected": draft_error_detected,
            "draft_gold_precision": draft_gold_eval.get("gold_precision"),
            "trust_score": trust,
            "trust_band": trust_band,
            **gold_eval,
        }
        return trace


if __name__ == "__main__":
    import json
    eng = PSVRAGEngine()
    q = "What direct molecular target does low-dose metformin bind to activate the lysosomal AMPK pathway?"
    gold = "Low-dose metformin binds PEN2 and initiates a signalling route intersecting through ATP6AP1 to inhibit the lysosomal proton pump v-ATPase and activate the lysosomal AMPK pathway."
    for pipe in ["plain_rag", "psv_base", "psv_hardened"]:
        tr = eng.run_query(q, pipeline=pipe, domain="health_medicine", requires_evidence=True, gold_evidence=gold)
        print(f"=== {pipe} ===")
        print("  action:", tr["metrics"]["action"], "| trust:", tr["metrics"]["trust_score"], tr["metrics"]["trust_band"], "| gold_prec:", tr["metrics"]["gold_precision"])
        print("  timings:", tr["timings"])
        if tr["components"]["drafter"]["status"] == "executed":
            print("  draft:", tr["components"]["drafter"]["draft_text"][:160])
        print("  final:", tr["components"]["answer"]["final_text"][:200])
    eng.close()
