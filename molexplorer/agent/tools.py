"""The four tools the agent can call, plus the registry that validates inputs and outputs.

A tool is: a name, a plain description, a Pydantic input model, a Pydantic output model and a
function. The agent never calls the functions directly; it goes through `ToolRegistry`, which
validates arguments first and checks the output shape afterwards.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from pydantic import BaseModel
from rdkit import DataStructs

from .. import chem
from ..generate import MoleculeGenerator
from ..utils import MoleculeError
from .schemas import (AnalyzeLatentRegionInput, AnalyzeLatentRegionOutput, CalculatePropertiesInput,
                      CalculatePropertiesOutput, GenerateMoleculesInput, GenerateMoleculesOutput,
                      SearchReferenceInput, SearchReferenceOutput)


class ToolError(Exception):
    """A tool failed in a way the agent can explain (bad molecule, unknown tool...)."""

    def __init__(self, message: str, code: str = "tool_error"):
        super().__init__(message)
        self.code = code


@dataclass
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    fn: Callable[[BaseModel], dict]


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self._tools = {t.name: t for t in tools}

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ToolError(f"Unknown tool '{name}'. Available: {self.names()}", code="unknown_tool")
        return self._tools[name]

    def describe(self) -> list[dict]:
        """Machine-readable catalogue of tools (name, description, JSON schema of the arguments)."""
        return [{"name": t.name, "description": t.description, "input_schema": t.input_model.model_json_schema()}
                for t in self._tools.values()]

    def validate_args(self, name: str, args: dict) -> BaseModel:
        return self.get(name).input_model.model_validate(args)  # raises pydantic.ValidationError

    def execute(self, name: str, validated: BaseModel) -> dict:
        tool = self.get(name)
        result = tool.fn(validated)
        return tool.output_model.model_validate(result).model_dump()  # output must match its schema


# ---------------------------------------------------------------- helpers
def _canonical_or_raise(smiles: str) -> str:
    can = chem.canonical(smiles)
    if can is None:
        raise MoleculeError(f"'{smiles}' is not a valid molecule (RDKit could not parse it).", code="invalid_smiles")
    return can


def _summary_stats(smiles: list[str]) -> tuple[dict, dict]:
    props = chem.descriptor_table(smiles)
    keys = ("mw", "logp", "hbd", "hba", "tpsa", "heavy_atoms")
    if not len(props["mw"]):
        return {}, {}
    return ({k: float(props[k].mean()) for k in keys}, {k: float(props[k].std()) for k in keys})


# ---------------------------------------------------------------- build the tools
def build_tools(gen: MoleculeGenerator) -> ToolRegistry:
    def generate_molecules(inp: GenerateMoleculesInput) -> dict:
        t0 = time.perf_counter()
        refs = [_canonical_or_raise(s) for s in inp.reference_smiles]
        if inp.method == "random":
            res = gen.generate_random(inp.n_molecules, inp.seed, source="prior")
        elif inp.method == "neighborhood":
            refs = refs or gen.pick_references(1, inp.seed)  # no molecule given: take a seeded QM9 one
            res = gen.explore_neighborhood(refs, inp.n_molecules, sigma=inp.radius, seed=inp.seed)
        else:
            res = gen.interpolate([(refs[0], refs[1])], steps=inp.n_molecules, mode="linear", seed=inp.seed)
        valid = [s for s in res.smiles if s and chem.mol_from_smiles(s) is not None]  # re-check before reporting
        unique = list(dict.fromkeys(valid))
        train = gen.train_set
        return {
            "method": inp.method, "reference_smiles": refs, "requested": inp.n_molecules,
            "n_valid": len(valid), "n_unique": len(unique), "n_novel": sum(s not in train for s in unique),
            "molecules": [{"smiles": s, "novel": s not in train} for s in unique],
            "seconds": round(time.perf_counter() - t0, 4),
        }

    def calculate_properties(inp: CalculatePropertiesInput) -> dict:
        bad = [s for s in inp.smiles if chem.mol_from_smiles(s) is None]
        if bad:
            raise MoleculeError(f"Invalid molecule(s): {bad}. RDKit could not parse them.", code="invalid_smiles")
        records = []
        for s in inp.smiles:
            mol = chem.mol_from_smiles(s)
            records.append({"smiles": chem.canonical(s), **chem.descriptors(mol)})
        return {"records": records}

    def search_reference_molecules(inp: SearchReferenceInput) -> dict:
        can = _canonical_or_raise(inp.query_smiles)
        sims = np.array(DataStructs.BulkTanimotoSimilarity(chem.fingerprint(chem.mol_from_smiles(can)), gen.train_fps))
        k = min(inp.top_k, len(sims))
        order = np.argsort(-sims, kind="stable")[:k]
        smi = gen.train_smiles
        return {"query_canonical": can, "n_searched": len(sims),
                "hits": [{"smiles": smi[i], "tanimoto": float(sims[i]), "is_exact_match": smi[i] == can} for i in order]}

    def analyze_latent_region(inp: AnalyzeLatentRegionInput) -> dict:
        can = _canonical_or_raise(inp.smiles)
        mu = gen.encode_smiles([can])  # raises MoleculeError if the model cannot represent it
        recon = gen.decode(mu)[0][0]
        noise = np.random.default_rng(inp.seed).standard_normal((inp.n_samples, gen.latent_dim))
        samples = gen.decode(mu + inp.radius * noise)[0]
        valid = [s for s in samples if s]
        unique = list(dict.fromkeys(valid))
        center_fp = chem.fingerprint(chem.mol_from_smiles(can))
        sims = [chem.tanimoto(center_fp, chem.fingerprint(chem.mol_from_smiles(s))) for s in unique]
        mean, std = _summary_stats(unique)
        return {
            "center_smiles": can, "reconstruction_smiles": recon, "reconstructs_exactly": recon == can,
            "radius": inp.radius, "n_samples": inp.n_samples, "n_valid": len(valid), "n_unique": len(unique),
            "n_novel": sum(s not in gen.train_set for s in unique),
            "share_same_as_reconstruction": float(np.mean([s == recon for s in valid])) if valid else 0.0,
            "mean_tanimoto_to_center": float(np.mean(sims)) if sims else None,
            "property_mean": mean, "property_std": std,
        }

    return ToolRegistry([
        Tool("generate_molecules",
             "Generate new molecules with the VAE: random sampling, neighborhood exploration around one molecule, or interpolation between two.",
             GenerateMoleculesInput, GenerateMoleculesOutput, generate_molecules),
        Tool("calculate_properties",
             "Compute molecular weight, LogP, H-bond donors/acceptors, TPSA and size descriptors with RDKit.",
             CalculatePropertiesInput, CalculatePropertiesOutput, calculate_properties),
        Tool("search_reference_molecules",
             "Find the QM9 training molecules most similar (Morgan fingerprint, Tanimoto) to a query molecule.",
             SearchReferenceInput, SearchReferenceOutput, search_reference_molecules),
        Tool("analyze_latent_region",
             "Sample around a molecule's latent point and summarise how stable, novel and varied the surrounding molecules are.",
             AnalyzeLatentRegionInput, AnalyzeLatentRegionOutput, analyze_latent_region),
    ])
