"""Human-readable discovery report (Markdown) built from a validated AgentResponse."""
from __future__ import annotations

from .schemas import AgentResponse

LIMITATIONS = (
    "*Novelty means only \"not found in the QM9 training set\". It does not imply the molecule can be synthesized, "
    "is stable, is biologically active, or is patentable.*"
)


def format_report(resp: AgentResponse) -> str:
    lines = [f"# Discovery report", "", f"**Request:** {resp.request}", f"**Status:** `{resp.status}`  |  **Time:** {resp.seconds:.2f}s", ""]
    if resp.guardrail:
        lines += [f"**Guardrail triggered:** `{resp.guardrail.code}` - {resp.guardrail.message}", ""]
    lines += ["## Summary", resp.summary, ""]
    if resp.warnings:
        lines += ["## Notes"] + [f"- {w}" for w in resp.warnings] + [""]
    for s in resp.steps:
        lines.append(f"## Step {s.step}: `{s.tool}`")
        if not s.ok:
            lines += [f"Failed with `{s.error_code}`: {s.error}", ""]
            continue
        o = s.output
        if s.tool == "generate_molecules":
            lines += [f"Method: **{o['method']}** | valid: {o['n_valid']}/{o['requested']} | unique: {o['n_unique']} | novel: {o['n_novel']}", "",
                      "| SMILES | In QM9? |", "|---|---|"]
            lines += [f"| `{m['smiles']}` | {'no (novel)' if m['novel'] else 'yes'} |" for m in o["molecules"][:30]]
            if len(o["molecules"]) > 30:
                lines.append(f"| ... {len(o['molecules']) - 30} more | |")
        elif s.tool == "calculate_properties":
            lines += ["| SMILES | MW | LogP | HBD | HBA | TPSA | Heavy atoms |", "|---|---|---|---|---|---|---|"]
            lines += [f"| `{r['smiles']}` | {r['mw']:.1f} | {r['logp']:.2f} | {r['hbd']} | {r['hba']} | {r['tpsa']:.1f} | {r['heavy_atoms']} |"
                      for r in o["records"]]
        elif s.tool == "search_reference_molecules":
            lines += [f"Query `{o['query_canonical']}` against {o['n_searched']} training molecules.", "",
                      "| Rank | SMILES | Tanimoto |", "|---|---|---|"]
            lines += [f"| {i} | `{h['smiles']}` | {h['tanimoto']:.2f} |" for i, h in enumerate(o["hits"], 1)]
        elif s.tool == "analyze_latent_region":
            mean = o["property_mean"]
            lines += [f"Center `{o['center_smiles']}` reconstructs as `{o['reconstruction_smiles']}` "
                      f"({'exact' if o['reconstructs_exactly'] else 'not exact'}).",
                      f"Radius {o['radius']:g}, {o['n_samples']} samples: {o['n_valid']} valid, {o['n_unique']} unique, {o['n_novel']} novel; "
                      f"mean Tanimoto to center: {o['mean_tanimoto_to_center'] if o['mean_tanimoto_to_center'] is None else round(o['mean_tanimoto_to_center'], 2)}."]
            if mean:
                lines.append("Mean properties: " + ", ".join(f"{k}={v:.2f}" for k, v in mean.items()))
        lines.append("")
    lines += ["---", LIMITATIONS]
    return "\n".join(lines)
