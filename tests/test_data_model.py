import numpy as np
import pytest
import torch

from molexplorer import data
from molexplorer.checkpoint import load_checkpoint
from molexplorer.model import VAE, ModelConfig, vae_loss
from molexplorer.train import train
from molexplorer.utils import CheckpointError, DataError, MoleculeError, read_json


def test_splits_do_not_overlap_and_cover_everything(processed):
    sets = {n: set(data.load_split(processed, n)["smiles"]) for n in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    assert sum(len(s) for s in sets.values()) == 1500
    assert read_json(processed / "preprocess_report.json")["leakage_overlaps"] == {"train_val": 0, "train_test": 0, "val_test": 0}


def test_vocab_comes_from_train_only(processed):
    import selfies as sf

    vocab = data.load_vocab(processed)
    train_tokens = {t for s in data.load_split(processed, "train")["selfies"] for t in sf.split_selfies(s)}
    assert set(vocab.tokens) == train_tokens


def test_encode_decode_roundtrip(processed):
    vocab = data.load_vocab(processed)
    df = data.load_split(processed, "train").head(20)
    X, _ = data.encode_dataframe(df, vocab)
    assert [data.ids_to_smiles(r, vocab) for r in X] == df["smiles"].tolist()


def test_unknown_token_and_missing_data_errors(processed, tmp_path):
    vocab = data.load_vocab(processed)
    with pytest.raises(MoleculeError):
        vocab.encode(["[Si]"])
    with pytest.raises(DataError):
        data.load_vocab(tmp_path)


def test_model_forward_loss_and_generate():
    cfg = ModelConfig(vocab_size=10, seq_len=12, hidden_dim=32, emb_dim=8, latent_dim=8, num_layers=1)
    m = VAE(cfg)
    x = torch.randint(4, 10, (5, 12))
    x[:, 0] = data.SOS
    lengths = torch.full((5,), 12)
    logits, mu, logvar = m(x, lengths)
    assert logits.shape == (5, 11, 10) and mu.shape == (5, 8)
    loss, parts = vae_loss(logits, x[:, 1:], mu, logvar, beta=0.1, free_bits=0.01)
    assert torch.isfinite(loss) and parts["kl"] >= 0
    m.eval()
    assert m.generate(torch.randn(3, 8)).shape[0] == 3


def test_checkpoint_roundtrip_is_exact(generator, paths, trained):
    from molexplorer.generate import MoleculeGenerator

    again = MoleculeGenerator.from_checkpoint(trained / "best.pt", device="cpu", root=paths.root)
    a, b = generator.encode_smiles(["CCO", "CC(=O)O"]), again.encode_smiles(["CCO", "CC(=O)O"])
    assert np.allclose(a, b)


def test_checkpoint_errors(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "missing.pt")
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"this is not a checkpoint")
    with pytest.raises(CheckpointError):
        load_checkpoint(bad)


def test_resume_continues_history(paths, processed, tiny_cfg, trained):
    import dataclasses

    summary = train(dataclasses.replace(tiny_cfg, epochs=2), paths, resume=True)
    assert summary["epochs_run"] == 2
