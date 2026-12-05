"""Where files live, plus the safety limits shared by the whole project.

Nothing here is tied to Colab. The project root is the repository folder, unless you set
the MOLEXPLORER_HOME environment variable (handy in Colab to keep data on Google Drive).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# limits (each one is justified in docs/technical_note.md, "Guardrails") 
MAX_REQUEST_CHARS = 500        # an agent request is a sentence, not an essay
MAX_SMILES_CHARS = 120         # QM9 molecules are tiny; long strings are suspicious
MAX_GENERATE_PER_CALL = 200    # keeps one agent call cheap and the output readable
MAX_ANALYZE_SAMPLES = 200
MAX_PROPERTY_SMILES = 50
MAX_TOP_K = 20
MAX_RADIUS = 3.0               # beyond this the latent point is far outside what training saw
MAX_AGENT_STEPS = 4            # hard cap on tool calls per request
AGENT_TIME_BUDGET_S = 120.0    # wall-clock cap per request

DEFAULT_PROCESSED_NAME = "processed"
DEBUG_PROCESSED_NAME = "processed_debug"   # used when a data subset is requested


def get_root() -> Path:
    env = os.environ.get("MOLEXPLORER_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    def processed(self, name: str = DEFAULT_PROCESSED_NAME) -> Path:
        return self.root / "data" / name

    def checkpoints(self, run: str) -> Path:
        return self.root / "checkpoints" / run

    def results(self, run: str) -> Path:
        return self.root / "results" / run

    @property
    def evaluation(self) -> Path:
        # test cases ship with the code, so they are found even when MOLEXPLORER_HOME points elsewhere
        return Path(__file__).resolve().parents[1] / "evaluation"


def get_paths(root: str | Path | None = None) -> Paths:
    return Paths(Path(root).expanduser().resolve() if root else get_root())
