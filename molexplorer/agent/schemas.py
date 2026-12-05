"""Pydantic models: what each tool accepts, what it returns, and what the agent answers.

Every tool input is validated BEFORE running, and every output is validated BEFORE it is returned,
so the agent's JSON always has a known shape.
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..config import (MAX_ANALYZE_SAMPLES, MAX_GENERATE_PER_CALL, MAX_PROPERTY_SMILES, MAX_RADIUS, MAX_SMILES_CHARS,
                      MAX_TOP_K)

SMILES_CHARS = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)=#$:/\\.%]+$")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unknown arguments are an error, not silently ignored


def _check_smiles_text(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("SMILES is empty")
    if len(value) > MAX_SMILES_CHARS:
        raise ValueError(f"SMILES is longer than {MAX_SMILES_CHARS} characters")
    if not SMILES_CHARS.match(value):
        raise ValueError("SMILES contains characters that are not allowed")
    return value


# ------------------------------------------------------------------ generate_molecules
class GenerateMoleculesInput(Strict):
    method: Literal["random", "neighborhood", "interpolation"]
    n_molecules: int = Field(10, ge=1, le=MAX_GENERATE_PER_CALL, description="How many latent points to decode")
    reference_smiles: list[str] = Field(default_factory=list, max_length=2)
    radius: float = Field(0.5, gt=0, le=MAX_RADIUS, description="Noise size for neighborhood exploration")
    seed: int = Field(0, ge=0, le=2**31 - 1)

    @field_validator("reference_smiles")
    @classmethod
    def _smiles_ok(cls, v: list[str]) -> list[str]:
        return [_check_smiles_text(s) for s in v]

    @model_validator(mode="after")
    def _refs_match_method(self):
        n = len(self.reference_smiles)
        if self.method == "neighborhood" and n > 1:
            raise ValueError("neighborhood exploration takes one reference molecule per call")
        if self.method == "interpolation" and n != 2:
            raise ValueError("interpolation needs exactly two reference molecules")
        if self.method == "random" and n:
            raise ValueError("random sampling does not use reference molecules")
        return self


class GeneratedMolecule(Strict):
    smiles: str
    novel: bool  # True = not in the QM9 training set


class GenerateMoleculesOutput(Strict):
    method: str
    reference_smiles: list[str]
    requested: int
    n_valid: int
    n_unique: int
    n_novel: int
    molecules: list[GeneratedMolecule]
    seconds: float


# ------------------------------------------------------------------ calculate_properties
class CalculatePropertiesInput(Strict):
    smiles: list[str] = Field(min_length=1, max_length=MAX_PROPERTY_SMILES)

    @field_validator("smiles")
    @classmethod
    def _each_ok(cls, v: list[str]) -> list[str]:
        return [_check_smiles_text(s) for s in v]


class PropertyRecord(Strict):
    smiles: str
    mw: float
    logp: float
    hbd: int
    hba: int
    tpsa: float
    heavy_atoms: int
    rotatable_bonds: int
    rings: int


class CalculatePropertiesOutput(Strict):
    records: list[PropertyRecord]


# ------------------------------------------------------------------ search_reference_molecules
class SearchReferenceInput(Strict):
    query_smiles: str
    top_k: int = Field(5, ge=1, le=MAX_TOP_K)

    @field_validator("query_smiles")
    @classmethod
    def _ok(cls, v: str) -> str:
        return _check_smiles_text(v)


class ReferenceHit(Strict):
    smiles: str
    tanimoto: float
    is_exact_match: bool


class SearchReferenceOutput(Strict):
    query_canonical: str
    n_searched: int
    hits: list[ReferenceHit]


# ------------------------------------------------------------------ analyze_latent_region
class AnalyzeLatentRegionInput(Strict):
    smiles: str
    radius: float = Field(0.5, gt=0, le=MAX_RADIUS)
    n_samples: int = Field(50, ge=5, le=MAX_ANALYZE_SAMPLES)
    seed: int = Field(0, ge=0, le=2**31 - 1)

    @field_validator("smiles")
    @classmethod
    def _ok(cls, v: str) -> str:
        return _check_smiles_text(v)


class AnalyzeLatentRegionOutput(Strict):
    center_smiles: str
    reconstruction_smiles: str | None
    reconstructs_exactly: bool
    radius: float
    n_samples: int
    n_valid: int
    n_unique: int
    n_novel: int
    share_same_as_reconstruction: float
    mean_tanimoto_to_center: float | None
    property_mean: dict[str, float]
    property_std: dict[str, float]


# ------------------------------------------------------------------ agent plumbing
class ToolCall(Strict):
    tool: str
    args: dict[str, Any]


class StepRecord(Strict):
    step: int
    tool: str
    args: dict[str, Any]
    ok: bool
    output: dict[str, Any] | None = None
    error_code: str | None = None
    error: str | None = None
    attempts: int = 1
    seconds: float = 0.0


Status = Literal["ok", "partial", "out_of_scope", "refused", "rejected", "error"]


class GuardrailEvent(Strict):
    code: str
    message: str


class AgentResponse(Strict):
    status: Status
    request: str
    intents: list[str]
    plan: list[ToolCall]
    steps: list[StepRecord]
    summary: str
    warnings: list[str] = Field(default_factory=list)
    guardrail: GuardrailEvent | None = None
    seconds: float = 0.0
    agent_version: str = "1.0"
