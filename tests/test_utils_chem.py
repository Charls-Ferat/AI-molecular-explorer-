import math
import urllib.error

import pytest

from molexplorer import chem
from molexplorer.utils import is_transient, retry_with_backoff, write_json, read_json


# ---- retries with exponential backoff
def test_retry_succeeds_after_temporary_failures():
    calls, waits = {"n": 0}, []

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("busy")
        return "ok"

    assert retry_with_backoff(flaky, attempts=4, base_delay=1.0, sleep=waits.append) == "ok"
    assert calls["n"] == 3
    assert 1.0 <= waits[0] < 1.5 and 2.0 <= waits[1] < 2.5  # 1s then 2s (plus a little jitter)


def test_retry_does_not_retry_permanent_errors():
    calls = {"n": 0}

    def broken():
        calls["n"] += 1
        raise FileNotFoundError("nope")

    with pytest.raises(FileNotFoundError):
        retry_with_backoff(broken, attempts=4, sleep=lambda s: None)
    assert calls["n"] == 1


def test_retry_gives_up_after_all_attempts():
    calls = {"n": 0}

    def always():
        calls["n"] += 1
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        retry_with_backoff(always, attempts=3, sleep=lambda s: None)
    assert calls["n"] == 3


def test_transient_classification():
    assert is_transient(urllib.error.HTTPError("u", 503, "x", {}, None))
    assert not is_transient(urllib.error.HTTPError("u", 404, "x", {}, None))
    assert not is_transient(ValueError("bad value"))


def test_write_json_turns_nan_into_null(tmp_path):
    write_json(tmp_path / "a.json", {"x": float("nan"), "y": 1})
    assert read_json(tmp_path / "a.json") == {"x": None, "y": 1}


# ---- RDKit helpers
def test_canonical_and_invalid():
    assert chem.canonical("OCC") == "CCO"
    assert chem.canonical("C(C(C") is None
    assert chem.canonical("") is None and chem.canonical(None) is None


def test_generation_metrics_toy_example():
    m = chem.generation_metrics(["CCO", "CCO", "CCN", None], train_set={"CCO"})
    assert m["n_generated"] == 4 and m["n_valid"] == 3 and m["n_unique"] == 2
    assert m["validity"] == 0.75
    assert math.isclose(m["uniqueness"], 2 / 3)
    assert m["novelty"] == 0.5          # CCN is new, CCO is in the training set
    assert m["novel_unique_yield"] == 0.25
    assert 0 <= m["diversity_unique"] <= 1


def test_descriptors_acetic_acid():
    d = chem.descriptors(chem.mol_from_smiles("CC(=O)O"))
    assert abs(d["mw"] - 60.05) < 0.05 and d["hbd"] == 1 and d["heavy_atoms"] == 4
