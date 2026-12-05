"""Train the VAE, save checkpoints, and watch for posterior collapse.

Training recipe (all values are command-line options):
  * KL annealing   beta stays at 0 for `warmup_epochs`, then rises linearly to `beta_max`
                   over `anneal_epochs`. Early on the model learns to reconstruct, then it is
                   gradually asked to organise latent space.
  * free bits      each latent dimension may carry `free_bits` nats of KL "for free", so the
                   model is not punished for using a dimension a little.
  * model selection  the best checkpoint is the one with the lowest validation loss computed at
                   the FINAL beta (`beta_max`), so epochs are comparable even while beta changes.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import pandas as pd
import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .config import DEFAULT_PROCESSED_NAME, Paths
from .data import Vocab, encode_dataframe, load_split, load_vocab
from .generate import decode_latents
from .model import VAE, ModelConfig, vae_loss
from .utils import MolExplorerError, detect_device, get_logger, library_versions, set_seed, write_json

log = get_logger()


@dataclass
class TrainConfig:
    run_name: str = "default"
    processed_name: str = DEFAULT_PROCESSED_NAME
    epochs: int = 40
    batch_size: int = 256
    lr: float = 1e-3
    grad_clip: float = 1.0
    beta_max: float = 0.1
    warmup_epochs: int = 2
    anneal_epochs: int = 10
    free_bits: float = 0.01
    patience: int = 0              # 0 = never stop early
    exact_match_every: int = 2     # how often to test "decode(encode(x)) == x"
    exact_match_n: int = 1000
    seed: int = 42
    device: str = "auto"
    max_train_batches: int = 0     # debugging only: cap on batches per epoch (0 = use all)
    # model size
    latent_dim: int = 64
    hidden_dim: int = 256
    emb_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    word_dropout: float = 0.15


@torch.no_grad()
def evaluate(model: VAE, X, L, batch_size: int, device) -> dict:
    """Validation numbers: reconstruction loss, KL, token accuracy and how many latent dims are used."""
    model.eval()
    recon = kl = acc = 0.0
    mus = []
    for i in range(0, len(X), batch_size):
        xb, lb = X[i:i + batch_size].to(device), L[i:i + batch_size]
        logits, mu, logvar = model(xb, lb)
        _, parts = vae_loss(logits, xb[:, 1:], mu, logvar, beta=0.0)
        w = len(xb)
        recon += float(parts["recon"]) * w
        kl += float(parts["kl"]) * w
        acc += float(parts["token_acc"]) * w
        mus.append(mu.cpu())
    n = len(X)
    mu_all = torch.cat(mus)
    return {
        "recon": recon / n, "kl": kl / n, "token_acc": acc / n,
        "active_units": int((mu_all.var(dim=0) > 0.01).sum()),  # dims whose mean actually changes between molecules
    }


@torch.no_grad()
def reconstruction_exact_match(model: VAE, vocab: Vocab, df: pd.DataFrame, device, n: int = 1000) -> float:
    """Share of molecules that decode back to exactly the same canonical SMILES (greedy, from mu)."""
    model.eval()
    df = df.head(n)
    X, L = encode_dataframe(df, vocab)
    mus = [model.encode(X[i:i + 1000].to(device), L[i:i + 1000])[0].cpu() for i in range(0, len(X), 1000)]
    smiles, _, _ = decode_latents(model, vocab, torch.cat(mus), device)
    return sum(a == b for a, b in zip(smiles, df["smiles"])) / len(df)


def train(cfg: TrainConfig, paths: Paths, resume: bool = False) -> dict:
    set_seed(cfg.seed)
    device = detect_device(cfg.device)
    pdir = paths.processed(cfg.processed_name)
    vocab = load_vocab(pdir)
    train_df = load_split(pdir, "train")
    val_df = load_split(pdir, "val", only_in_vocab=True)
    Xtr, Ltr = encode_dataframe(train_df, vocab)
    Xva, Lva = encode_dataframe(val_df, vocab)
    Xtr_dev = Xtr.to(device)  # the whole dataset is tiny (tens of MB): keep it on the GPU, skip DataLoader overhead

    model_cfg = ModelConfig(vocab_size=vocab.size, seq_len=vocab.seq_len, emb_dim=cfg.emb_dim, hidden_dim=cfg.hidden_dim,
                            latent_dim=cfg.latent_dim, num_layers=cfg.num_layers, dropout=cfg.dropout,
                            word_dropout=cfg.word_dropout)
    model = VAE(model_cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3, min_lr=1e-5)

    ckpt_dir = paths.checkpoints(cfg.run_name)
    last_path, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    history, start_epoch, step, best_val, best_epoch = [], 0, 0, float("inf"), -1

    if resume and last_path.exists():
        ck = load_checkpoint(last_path, device)
        model.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer_state"])
        sched.load_state_dict(ck["scheduler_state"])
        history, start_epoch, step = ck["history"], ck["meta"]["epoch"] + 1, ck["meta"]["step"]
        best_val, best_epoch = ck["meta"]["best_val_loss"], ck["meta"]["best_epoch"]
        log.info("Resuming from epoch %d", start_epoch)
    elif resume:
        log.info("No last.pt found for run '%s'; starting from scratch.", cfg.run_name)

    n_train = len(Xtr)
    batches_per_epoch = (n_train + cfg.batch_size - 1) // cfg.batch_size
    if cfg.max_train_batches:
        batches_per_epoch = min(batches_per_epoch, cfg.max_train_batches)
    warmup_steps, anneal_steps = cfg.warmup_epochs * batches_per_epoch, max(1, cfg.anneal_epochs * batches_per_epoch)

    def beta_at(s: int) -> float:
        return cfg.beta_max * min(1.0, max(0.0, (s - warmup_steps) / anneal_steps))

    def payload(epoch: int, with_optimizer: bool) -> dict:
        p = {
            "model_state": model.state_dict(),
            "model_config": model_cfg.to_dict(),
            "vocab": vocab.to_dict(),
            "history": history,
            "meta": {
                "run_name": cfg.run_name, "processed_name": cfg.processed_name, "epoch": epoch, "step": step,
                "best_val_loss": best_val, "best_epoch": best_epoch, "train_config": asdict(cfg),
                "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
        }
        if with_optimizer:
            p["optimizer_state"], p["scheduler_state"] = opt.state_dict(), sched.state_dict()
        return p

    log.info("Training '%s' on %s: %d train / %d val molecules, %d epochs, beta_max=%.3f, latent_dim=%d",
             cfg.run_name, device, n_train, len(Xva), cfg.epochs, cfg.beta_max, cfg.latent_dim)
    t_start, epochs_since_best = time.time(), 0

    for epoch in range(start_epoch, cfg.epochs):
        t_ep = time.time()
        model.train()
        order = torch.randperm(n_train, generator=torch.Generator().manual_seed(cfg.seed + epoch))
        tot_loss = torch.zeros((), device=device)
        seen = 0
        for b, i in enumerate(range(0, n_train, cfg.batch_size)):
            if cfg.max_train_batches and b >= cfg.max_train_batches:
                break
            idx = order[i:i + cfg.batch_size]
            xb, lb = Xtr_dev[idx.to(device)], Ltr[idx]
            beta = beta_at(step)
            logits, mu, logvar = model(xb, lb)
            loss, _ = vae_loss(logits, xb[:, 1:], mu, logvar, beta, cfg.free_bits)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            step += 1
            tot_loss += loss.detach() * len(idx)
            seen += len(idx)
        train_loss = float(tot_loss) / max(1, seen)
        if train_loss != train_loss or train_loss == float("inf"):
            raise MolExplorerError("Training loss became NaN/inf. Try a smaller --lr (e.g. 5e-4) and resume from last.pt.")

        val = evaluate(model, Xva, Lva, cfg.batch_size, device)
        val_loss = val["recon"] + cfg.beta_max * val["kl"]  # comparable across epochs
        sched.step(val_loss)
        row = {"epoch": epoch, "beta": round(beta_at(step), 5), "train_loss": train_loss, "val_loss": val_loss,
               "val_recon": val["recon"], "val_kl": val["kl"], "val_token_acc": val["token_acc"],
               "active_units": val["active_units"], "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t_ep}
        if (epoch + 1) % cfg.exact_match_every == 0 or epoch + 1 == cfg.epochs:
            row["val_exact_match"] = reconstruction_exact_match(model, vocab, val_df, device, cfg.exact_match_n)
        history.append(row)

        improved = val_loss < best_val
        if improved:
            best_val, best_epoch, epochs_since_best = val_loss, epoch, 0
            save_checkpoint(best_path, payload(epoch, with_optimizer=False))
        else:
            epochs_since_best += 1
        save_checkpoint(last_path, payload(epoch, with_optimizer=True))
        pd.DataFrame(history).to_csv(ckpt_dir / "history.csv", index=False)

        log.info("epoch %2d | beta %.3f | train %.3f | val recon %.3f kl %.2f acc %.3f | active %d/%d | exact %s | %.0fs%s",
                 epoch, row["beta"], train_loss, val["recon"], val["kl"], val["token_acc"], val["active_units"],
                 cfg.latent_dim, f"{row['val_exact_match']:.3f}" if "val_exact_match" in row else "  -  ",
                 row["seconds"], "  *best*" if improved else "")

        past_annealing = epoch + 1 >= cfg.warmup_epochs + cfg.anneal_epochs
        if cfg.patience and past_annealing and epochs_since_best >= cfg.patience:
            log.info("Early stopping: no improvement for %d epochs.", cfg.patience)
            break

    final = history[-1] if history else {}
    warnings = []
    if final and (final["val_kl"] < 1.0 or final["active_units"] <= 2):
        warnings.append("Possible posterior collapse: very low KL or almost no active latent dimensions. "
                        "Try a lower --beta-max, higher --word-dropout, or more --anneal-epochs.")
        log.warning(warnings[-1])
    summary = {
        "run_name": cfg.run_name, "device": str(device), "epochs_run": len(history), "best_epoch": best_epoch,
        "best_val_loss": best_val, "final": final, "seconds_total": time.time() - t_start,
        "mean_seconds_per_epoch": float(pd.DataFrame(history)["seconds"].mean()) if history else None,
        "warnings": warnings, "config": asdict(cfg), "model_config": model_cfg.to_dict(),
        "parameters": sum(p.numel() for p in model.parameters()), "versions": library_versions(),
    }
    write_json(ckpt_dir / "train_summary.json", summary)
    return summary
