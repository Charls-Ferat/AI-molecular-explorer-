"""Shared fixtures. A tiny model is trained once per test session on 1,500 real QM9 molecules (seconds, CPU)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from molexplorer.config import Paths
from molexplorer.data import preprocess
from molexplorer.generate import MoleculeGenerator
from molexplorer.train import TrainConfig, train

FIXTURE = Path(__file__).parent / "fixtures" / "mini_qm9.csv"


@pytest.fixture(scope="session")
def paths(tmp_path_factory):
    return Paths(tmp_path_factory.mktemp("molexplorer_home"))


@pytest.fixture(scope="session")
def processed(paths):
    out = paths.processed()
    preprocess(FIXTURE, out, seed=1)
    return out


@pytest.fixture(scope="session")
def tiny_cfg():
    return TrainConfig(run_name="tiny", epochs=1, batch_size=64, max_train_batches=6, hidden_dim=64, emb_dim=16,
                       latent_dim=16, num_layers=1, exact_match_n=50, device="cpu")


@pytest.fixture(scope="session")
def trained(paths, processed, tiny_cfg):
    train(tiny_cfg, paths)
    return paths.checkpoints("tiny")


@pytest.fixture(scope="session")
def generator(paths, trained):
    return MoleculeGenerator.from_checkpoint(trained / "best.pt", device="cpu", root=paths.root)
