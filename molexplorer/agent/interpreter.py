"""Turn a plain-English request into a plan (a list of tool calls). No LLM, only rules.

Deterministic by design: the same sentence always gives the same plan. The rules are simple
keyword groups; if nothing supported matches, the agent says so instead of guessing.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .. import chem
from .schemas import ToolCall

SUPPORTED_TEXT = (
    "I can: (1) generate molecules (random sampling, around a molecule, or between two molecules), "
    "(2) calculate properties of molecules, (3) find similar QM9 reference molecules, "
    "(4) analyze the latent region around a molecule."
)

GEN_RE = re.compile(r"\b(generat\w*|create|design|produce|sample|propose|invent|make|explore|suggest|interpolat\w*|come up with|resembl\w*)\b|\b(give|show) me (a few|some|\d+)( new| random| different)* (molecules|compounds)")
PROPS_RE = re.compile(r"\b(propert\w*|logp|molecular (weights?|mass(es)?)|mol(ecular)? wt|mw|h-?bond\w*|hydrogen[- ]bond\w*|donors?|acceptors?|hbd|hba|tpsa|descriptors?)\b")
SEARCH_RE = re.compile(r"\b(find|search|look ?up|retrieve|nearest|closest|most similar|reference molecules?|in qm9)\b")
ANALYZE_RE = re.compile(r"\b(analy[sz]e|analysis of|characteri[sz]e|inspect|latent (region|neighbou?rhood))\b")
INTERP_RE = re.compile(r"interpolat|\bbetween\b|\bpath from\b|\bmorph")
NEIGH_RE = re.compile(r"\baround\b|\bnear(by)?\b|neighbou?r|\bvariants? of\b|\banalog(ue)?s? of\b|perturb|\bsimilar to\b|\bmodif|\bderivatives? of\b")

# Things people ask for that this app cannot do. Used for polite refusals and for notes on partial requests.
UNSUPPORTED = {
    "toxicity": r"toxic\w*|poison\w*|safe to (eat|use)",
    "biological activity / drug-likeness": r"bioactiv\w*|biological activity|binding|docking|affinity|potency|\bdrugs?\b|medicin\w*|therap\w*|\bqed\b|admet",
    "synthesizability": r"synthesi[sz]\w*|retrosynth\w*|reagents?|reaction",
    "patentability": r"patent\w*|intellectual property",
    "cost / price": r"\bprice\b|\bcost\b|\bbuy\b",
}

NUM = r"(\d*\.?\d+)"
RADIUS_RE = re.compile(rf"(?:radius|sigma|noise|scale)\s*(?:of|=|:)?\s*{NUM}")
SEED_RE = re.compile(r"seed\s*(?:=|:)?\s*(\d+)")
STEPS_RE = re.compile(r"(\d+)\s*steps?")
TOPK_RE = re.compile(r"top\s*(\d+)|(\d+)\s*(?:most\s+)?(?:similar|nearest|closest)")
COUNT_RE = re.compile(r"(\d+)\s*(?:new\s+|more\s+|different\s+|random\s+)?(?:molecules?|compounds?|candidates?|structures?|samples?|variants?|analogs?|analogues?|points?)")
QUOTED_RE = re.compile(r"[`'\"]([^`'\"]+)[`'\"]")
STRUCTURAL_CHARS = set("()=#[]@+/\\%")


@dataclass
class Interpretation:
    intents: list[str] = field(default_factory=list)
    calls: list[ToolCall] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    unsupported_topics: list[str] = field(default_factory=list)
    error_code: str | None = None   # request understood but not executable (missing molecule, invalid SMILES...)
    error_message: str | None = None


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))


def extract_smiles(text: str) -> list[str]:
    """Strings in the request that look like molecules. They are NOT checked here: the tools validate
    them, so an unreadable structure produces a visible 'invalid_smiles' error instead of vanishing."""
    candidates = [m.strip() for m in QUOTED_RE.findall(text)]
    for tok in QUOTED_RE.sub(" ", text).split():
        tok = tok.strip(",;:!?").rstrip(".").strip("\"'`")
        if not tok or not any(c.isalpha() for c in tok):
            continue
        looks_structural = any(c in STRUCTURAL_CHARS for c in tok)
        organic_only = re.fullmatch(r"[CNOF]{2,}", tok) is not None
        ring_or_branch = any(c.isdigit() for c in tok) and chem.mol_from_smiles(tok) is not None  # skips words like "2D"
        if looks_structural or organic_only or ring_or_branch:
            candidates.append(tok)
    return list(dict.fromkeys(candidates))


def interpret(request: str) -> Interpretation:
    text = _norm(request)
    low = text.lower()
    out = Interpretation()
    out.unsupported_topics = [name for name, pat in UNSUPPORTED.items() if re.search(pat, low)]

    # ---- numbers first, then remove them so they are not mistaken for molecules
    radius = RADIUS_RE.search(low)
    seed = SEED_RE.search(low)
    steps = STEPS_RE.search(low)
    topk = TOPK_RE.search(low)
    count = COUNT_RE.search(low)
    for rx in (RADIUS_RE, SEED_RE, STEPS_RE, TOPK_RE, COUNT_RE):
        text = rx.sub(" ", text)
    smiles = extract_smiles(text)

    # ---- which operations were asked for?
    wants_analyze = bool(ANALYZE_RE.search(low))
    # "analyze ..." alone is not a generation request, even if it says "explore"/"sample"
    wants_gen = bool(GEN_RE.search(low)) and not (wants_analyze and not re.search(r"\bgenerat\w*|\bcreate\b|\bproduce\b", low))
    wants_search = bool(SEARCH_RE.search(low)) and not wants_gen
    wants_props = bool(PROPS_RE.search(low))
    out.intents = _intent_names(wants_search, wants_analyze, wants_gen, wants_props)
    if not out.intents:
        return out  # nothing supported: the agent answers "out of scope"

    base_seed = int(seed.group(1)) if seed else 0
    if wants_search:
        if smiles:
            top_k = int(next(g for g in topk.groups() if g)) if topk else 5
            out.calls.append(ToolCall(tool="search_reference_molecules", args={"query_smiles": smiles[0], "top_k": top_k}))
        else:
            _missing(out, "a molecule to search for (give a SMILES such as CCO)")
    if wants_analyze:
        if smiles:
            args = {"smiles": smiles[0], "seed": base_seed}
            if radius:
                args["radius"] = float(radius.group(1))
            if count:
                args["n_samples"] = int(count.group(1))
            out.calls.append(ToolCall(tool="analyze_latent_region", args=args))
        else:
            _missing(out, "a molecule to analyze (give a SMILES such as CCO)")
    if wants_gen:
        call = _plan_generation(low, smiles, radius, steps, count, base_seed, out)
        if call:
            out.calls.append(call)
    if wants_props:
        if wants_gen and out.calls and out.calls[-1].tool == "generate_molecules":
            out.calls.append(ToolCall(tool="calculate_properties", args={"smiles": "$generated"}))  # filled in from the previous step
        elif smiles:
            out.calls.append(ToolCall(tool="calculate_properties", args={"smiles": smiles}))
        elif not wants_gen:
            _missing(out, "the molecule(s) to describe (give SMILES such as CCO)")

    if out.unsupported_topics and not out.error_code:
        out.notes.append("Not supported and ignored: " + ", ".join(out.unsupported_topics)
                         + ". Novelty here only means 'not in QM9'; it says nothing about these.")
    return out


def _intent_names(search: bool, analyze: bool, gen: bool, props: bool) -> list[str]:
    names = [n for n, flag in (("search", search), ("analyze", analyze), ("generate", gen), ("properties", props)) if flag]
    return names


def _missing(out: Interpretation, what: str) -> None:
    if not out.error_code:
        out.error_code = "missing_input"
        out.error_message = f"Please give me {what}."


def _plan_generation(low, smiles, radius, steps, count, seed, out) -> ToolCall | None:
    if INTERP_RE.search(low):
        if len(smiles) != 2:
            _missing(out, "exactly two molecules to interpolate between (e.g. 'between CCO and CCN')")
            return None
        n = int(steps.group(1)) if steps else int(count.group(1)) if count else 10
        return ToolCall(tool="generate_molecules", args={"method": "interpolation", "n_molecules": n,
                                                         "reference_smiles": smiles, "seed": seed})
    n = int(count.group(1)) if count else 10
    if smiles or NEIGH_RE.search(low):
        args = {"method": "neighborhood", "n_molecules": n, "reference_smiles": smiles[:1], "seed": seed}
        if radius:
            args["radius"] = float(radius.group(1))
        if len(smiles) > 1:
            out.notes.append("Neighborhood exploration uses one molecule per call; only the first was used.")
        if not smiles:
            out.notes.append("No molecule given, so a seeded QM9 molecule was chosen as the center.")
        return ToolCall(tool="generate_molecules", args=args)
    return ToolCall(tool="generate_molecules", args={"method": "random", "n_molecules": n, "seed": seed})
