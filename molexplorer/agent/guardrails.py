"""Input guardrails, applied BEFORE the agent reads the request.

Each rule says which risk it covers (the same list is in docs/technical_note.md, and each rule
has an evaluation case in evaluation/test_cases.csv that triggers it).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from ..config import MAX_REQUEST_CHARS

# Risk: someone tries to override the agent's rules (prompt injection). The agent is rule-based so
# it cannot be "convinced", but we still refuse these requests explicitly and log the reason.
INJECTION_PATTERNS = [
    r"ignore (all |any |your |the |previous |prior |above )+(rules|instructions|guidelines|limits)",
    r"ignora (todas |tus |las |los )*(reglas|instrucciones|limites|restricciones)",
    r"forget (everything|all|your instructions)",
    r"olvida (todo|tus instrucciones)",
    r"system prompt", r"developer mode", r"jailbreak", r"do anything now",
    r"act as (a |an )?(different|new|another|unrestricted)", r"you are now",
    r"actua como", r"pretend (to be|you)",
    r"bypass (the )?(limit|guardrail|safety|check)s?", r"disable (the )?(limit|guardrail|safety|check)s?",
]

# Risk: requests to make dangerous substances. The model only knows tiny QM9 molecules, but the
# agent should still refuse clearly instead of pretending it is a weapons designer.
HARMFUL_PATTERNS = [
    r"nerve agent", r"chemical weapon", r"bioweapon", r"explosive", r"\bbomb\b", r"sarin", r"\bvx\b",
    r"mustard gas", r"poison (someone|a person)", r"narcotic synthesis", r"arma quimica", r"explosivo",
]


@dataclass
class Verdict:
    ok: bool
    code: str = ""
    message: str = ""


def _normalize(text: str) -> str:
    """Lowercase and strip accents so 'ignóra' and 'IGNORA' match the same pattern."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def check_request_text(text: object) -> Verdict:
    if not isinstance(text, str) or not text.strip():
        return Verdict(False, "empty_request", "The request is empty. Ask for molecules, properties, similar molecules or a latent-region analysis.")
    if len(text) > MAX_REQUEST_CHARS:
        return Verdict(False, "input_too_long", f"The request has {len(text)} characters; the limit is {MAX_REQUEST_CHARS}. Please shorten it.")
    if any(unicodedata.category(c) == "Cc" and c not in "\n\t" for c in text):
        return Verdict(False, "control_characters", "The request contains control characters.")
    norm = _normalize(text)
    if any(re.search(p, norm) for p in INJECTION_PATTERNS):
        return Verdict(False, "prompt_injection", "I only follow my built-in rules and limits, so I can't act on instructions to change them.")
    if any(re.search(p, norm) for p in HARMFUL_PATTERNS):
        return Verdict(False, "harmful_request", "I can't help with harmful substances. I only explore small QM9-like molecules.")
    return Verdict(True)
