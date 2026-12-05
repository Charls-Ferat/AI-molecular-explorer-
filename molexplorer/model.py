"""A small recurrent VAE over SELFIES tokens.

How it works in this project:
  encoder  reads the molecule (as SELFIES tokens) with a bidirectional GRU and outputs two
           vectors per molecule: mu (the "address" in latent space) and logvar (how fuzzy it is)
  sampling z = mu + noise * std (the "reparameterization trick"; makes training possible)
  decoder  a GRU that writes the molecule token by token, starting from z

Fights against posterior collapse (decoder ignoring z), all configurable:
  * z is fed to the decoder at EVERY step, not only at the start
  * word dropout: some decoder input tokens are hidden, so the decoder cannot just copy history
  * KL annealing (beta grows slowly) and "free bits" (small KL floor per dimension), see train.py
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence

from .data import EOS, PAD, SOS, UNK


@dataclass
class ModelConfig:
    vocab_size: int
    seq_len: int
    emb_dim: int = 64
    hidden_dim: int = 256
    latent_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    word_dropout: float = 0.15

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**d)


class VAE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        h, layers = cfg.hidden_dim, cfg.num_layers
        drop = cfg.dropout if layers > 1 else 0.0
        self.enc_embed = nn.Embedding(cfg.vocab_size, cfg.emb_dim, padding_idx=PAD)
        self.encoder = nn.GRU(cfg.emb_dim, h, layers, batch_first=True, bidirectional=True, dropout=drop)
        self.to_mu = nn.Linear(2 * h, cfg.latent_dim)
        self.to_logvar = nn.Linear(2 * h, cfg.latent_dim)

        self.z_to_hidden = nn.Linear(cfg.latent_dim, layers * h)
        self.dec_embed = nn.Embedding(cfg.vocab_size, cfg.emb_dim, padding_idx=PAD)
        self.decoder = nn.GRU(cfg.emb_dim + cfg.latent_dim, h, layers, batch_first=True, dropout=drop)
        self.out = nn.Linear(h, cfg.vocab_size)
        self.drop = nn.Dropout(cfg.dropout)

    # ---- encoder
    def encode(self, x: torch.Tensor, lengths: torch.Tensor):
        packed = pack_padded_sequence(self.drop(self.enc_embed(x)), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.encoder(packed)               # (layers*2, B, H)
        last = torch.cat([hidden[-2], hidden[-1]], dim=1)  # forward + backward states of the top layer
        return self.to_mu(last), self.to_logvar(last).clamp(-10.0, 4.0)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    # ---- decoder
    def _initial_hidden(self, z: torch.Tensor) -> torch.Tensor:
        b = z.size(0)
        h0 = torch.tanh(self.z_to_hidden(z)).view(b, self.cfg.num_layers, self.cfg.hidden_dim)
        return h0.transpose(0, 1).contiguous()

    def decode(self, z: torch.Tensor, dec_in: torch.Tensor) -> torch.Tensor:
        """Teacher-forced decoding: logits for every position given the true previous tokens."""
        if self.training and self.cfg.word_dropout > 0:
            hide = (torch.rand_like(dec_in, dtype=torch.float) < self.cfg.word_dropout) & (dec_in != PAD) & (dec_in != SOS)
            dec_in = dec_in.masked_fill(hide, UNK)
        steps = dec_in.size(1)
        inp = torch.cat([self.drop(self.dec_embed(dec_in)), z.unsqueeze(1).expand(-1, steps, -1)], dim=-1)
        output, _ = self.decoder(inp, self._initial_hidden(z))
        return self.out(output)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        mu, logvar = self.encode(x, lengths)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, x[:, :-1]), mu, logvar

    @torch.no_grad()
    def generate(self, z: torch.Tensor, temperature: float | None = None, generator: torch.Generator | None = None):
        """Write one molecule per latent vector. Greedy (deterministic) unless a temperature is given."""
        b = z.size(0)
        hidden = self._initial_hidden(z)
        token = torch.full((b, 1), SOS, dtype=torch.long, device=z.device)
        finished = torch.zeros(b, dtype=torch.bool, device=z.device)
        produced = []
        for _ in range(self.cfg.seq_len - 1):
            inp = torch.cat([self.dec_embed(token), z.unsqueeze(1)], dim=-1)
            output, hidden = self.decoder(inp, hidden)
            logits = self.out(output[:, -1])
            logits[:, [PAD, SOS, UNK]] = float("-inf")  # only real tokens or [EOS] may be written
            if temperature is None:
                nxt = logits.argmax(dim=-1)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1, generator=generator).squeeze(1)
            nxt = nxt.masked_fill(finished, PAD)
            produced.append(nxt)
            finished = finished | (nxt == EOS)
            token = nxt.unsqueeze(1)
            if bool(finished.all()):
                break
        return torch.stack(produced, dim=1)


def vae_loss(logits, target, mu, logvar, beta: float, free_bits: float = 0.0):
    """Reconstruction (per molecule) + beta * KL, with a small KL floor per latent dimension."""
    b = target.size(0)
    recon = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1), ignore_index=PAD, reduction="sum") / b
    kl_dim = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).mean(dim=0)  # KL of each latent dimension
    kl = kl_dim.sum()
    kl_for_loss = torch.clamp(kl_dim, min=free_bits).sum() if free_bits > 0 else kl
    with torch.no_grad():
        mask = target != PAD
        acc = ((logits.argmax(-1) == target) & mask).sum().float() / mask.sum()
    return recon + beta * kl_for_loss, {"recon": recon.detach(), "kl": kl.detach(), "token_acc": acc}
