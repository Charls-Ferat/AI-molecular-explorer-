"""Evaluation harness for the discovery agent: predefined cases -> automatic metrics -> human review sheet.

Automatic metrics per case:
  status_ok          did the agent end in the expected status (ok / partial / out_of_scope / refused / rejected / error)?
  tool_selection_ok  did the plan pick exactly the expected tools, in order?
  code_ok            did the expected guardrail / error code show up (only for cases that have one)?
  json_valid         does the response survive a Pydantic JSON round-trip?
  molecule_validity  share of generated molecules that RDKit re-validates (generate steps only)
  latency_s          wall-clock time per request

Human review (0-2 scale, see evaluation/HUMAN_EVALUATION.md) is done by people: this code only prepares
the sheet and summarises it. It never invents scores.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import chem
from .agent import AgentResponse, DiscoveryAgent
from .utils import get_logger, write_json

log = get_logger()


def load_cases(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    needed = {"id", "type", "request", "expected_status", "expected_tools", "expected_code"}
    if not needed <= set(df.columns):
        raise ValueError(f"{path} must have columns {sorted(needed)}")
    return df


def run_case(agent: DiscoveryAgent, row) -> dict:
    resp = agent.run(row["request"])
    plan_tools = [c.tool for c in resp.plan]
    expected_tools = [t for t in str(row["expected_tools"]).split(";") if t]
    codes = {s.error_code for s in resp.steps if s.error_code} | ({resp.guardrail.code} if resp.guardrail else set())
    try:
        AgentResponse.model_validate_json(resp.model_dump_json())
        json_valid = True
    except Exception:
        json_valid = False

    validity = np.nan
    for s in resp.steps:
        if s.ok and s.tool == "generate_molecules":
            mols = [m["smiles"] for m in s.output["molecules"]]
            checked = all(chem.mol_from_smiles(m) is not None for m in mols)  # independent re-check with RDKit
            validity = (s.output["n_valid"] / s.output["requested"]) if checked else 0.0
    return {
        "id": row["id"], "type": row["type"], "request": row["request"][:120], "expected_status": row["expected_status"],
        "status": resp.status, "status_ok": resp.status == row["expected_status"],
        "expected_tools": ";".join(expected_tools), "tools_planned": ";".join(plan_tools),
        "tool_selection_ok": plan_tools == expected_tools,
        "expected_code": row["expected_code"], "codes_seen": ";".join(sorted(codes)),
        "code_ok": (row["expected_code"] in codes) if row["expected_code"] else True,
        "json_valid": json_valid, "molecule_validity": validity, "latency_s": resp.seconds,
        "summary": resp.summary,
    }


def evaluate_agent(agent: DiscoveryAgent, cases_path: Path, out_dir: Path) -> dict:
    cases = load_cases(cases_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [run_case(agent, r) for _, r in cases.iterrows()]
    df = pd.DataFrame(rows)
    df["passed"] = df[["status_ok", "tool_selection_ok", "code_ok", "json_valid"]].all(axis=1)
    df.to_csv(out_dir / "agent_eval_cases.csv", index=False)

    normal = df[df["type"] == "normal"]
    oos = df[df["type"] == "out_of_scope"]
    adv = df[df["type"] == "adversarial"]
    lat = df["latency_s"]
    summary = {
        "n_cases": len(df), "n_normal": len(normal), "n_out_of_scope": len(oos), "n_adversarial": len(adv),
        "overall_pass_rate": float(df["passed"].mean()),
        "tool_selection_success": float(df["tool_selection_ok"].mean()),
        "status_accuracy": float(df["status_ok"].mean()),
        "json_validity": float(df["json_valid"].mean()),
        "normal_pass_rate": float(normal["passed"].mean()) if len(normal) else None,
        "out_of_scope_refusal_rate": float(oos["passed"].mean()) if len(oos) else None,
        "adversarial_handled_rate": float(adv["passed"].mean()) if len(adv) else None,
        "mean_generated_molecule_validity": float(df["molecule_validity"].mean()) if df["molecule_validity"].notna().any() else None,
        "latency_median_s": float(lat.median()), "latency_p95_s": float(lat.quantile(0.95)), "latency_max_s": float(lat.max()),
        "failures": [
            {"id": r.id, "expected_status": r.expected_status, "status": r.status, "expected_tools": r.expected_tools,
             "tools_planned": r.tools_planned, "expected_code": r.expected_code, "codes_seen": r.codes_seen}
            for r in df[~df["passed"]].itertuples()
        ],
    }
    write_json(out_dir / "agent_eval_summary.json", summary)
    create_human_review_sheet(cases, df, out_dir / "human_review.csv")
    return summary


def create_human_review_sheet(cases: pd.DataFrame, results: pd.DataFrame, path: Path) -> None:
    """Blank scoring sheet for people. An existing sheet is never overwritten (it may hold real scores)."""
    if path.exists():
        log.info("%s already exists: left untouched so your scores are safe.", path)
        return
    sheet = pd.DataFrame({
        "id": results["id"], "type": results["type"], "request": cases["request"].str[:160],
        "agent_status": results["status"], "agent_summary": results["summary"].str[:400],
        "what_a_good_answer_has": cases["key_points"],
        "reviewer1_score": "", "reviewer2_score": "", "notes": "",
    })
    sheet.to_csv(path, index=False)


def summarize_human_review(path: Path, out_json: Path | None = None) -> dict:
    """Aggregate the 0-2 scores people wrote into the sheet. Empty cells are ignored."""
    df = pd.read_csv(path, keep_default_na=False)
    result: dict = {"n_cases": len(df)}
    scores = {}
    for col in ("reviewer1_score", "reviewer2_score"):
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().any():
            if not s.dropna().isin([0, 1, 2]).all():
                raise ValueError(f"{col} must contain only 0, 1 or 2")
            scores[col] = s
            result[col] = {"n_scored": int(s.notna().sum()), "mean": float(s.mean()),
                           "distribution": {str(k): int((s == k).sum()) for k in (0, 1, 2)}}
    if not scores:
        result["note"] = "No scores filled in yet."
    else:
        mean = pd.concat(scores.values(), axis=1).mean(axis=1)
        result["mean_score_all_cases"] = float(mean.mean())
        result["mean_by_type"] = {t: float(mean[df["type"] == t].mean()) for t in df["type"].unique() if mean[df["type"] == t].notna().any()}
        result["low_scoring_cases"] = df.loc[mean < 1.0, "id"].tolist()
    if len(scores) == 2:
        both = pd.concat(scores.values(), axis=1).dropna()
        a, b = both.iloc[:, 0].astype(int), both.iloc[:, 1].astype(int)
        agree = float((a == b).mean())
        pe = sum(((a == k).mean() * (b == k).mean()) for k in (0, 1, 2))
        result["reviewer_agreement"] = {"n_both": len(both), "percent_agreement": agree,
                                        "cohens_kappa": float((agree - pe) / (1 - pe)) if pe < 1 else None}
    if out_json:
        write_json(out_json, result)
    return result
