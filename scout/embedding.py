"""A learned player embedding that keeps the player and drops his team.

The encoder is a small neural network that turns a spell's 36 centred
percentiles (scout/windows.py) into a 32-number unit vector. Two forces train
it:

- Contrastive (supervised contrastive loss, Khosla et al. 2020): a batch holds
  a few spells each of many players; spells of the same player are pulled
  together and every other pair pushed apart. Nobody says what style is --
  the model learns whatever makes a player recognisable from spell to spell,
  across seasons and, for the players who moved, across clubs.
- Adversarial (domain-adversarial training, Ganin & Lempitsky 2015): a second
  small network tries to tell the spell's club from the embedding. Between
  the two sits a gradient-reversal layer: identity on the way forward,
  gradient times -lambda on the way back. The adversary gets better at
  spotting clubs; the encoder is pushed to make clubs unspottable. lambda
  sets how hard -- 0 is pure contrastive.

The trade-off is built in: a stayer's club never changes, so whatever marks
his club also marks him. Too much lambda and stayers stop finding themselves.

Two more levers, since the club is barely recognisable from one spell and
what moves a player's numbers is his team's style, not its badge:

- context: the encoder also sees his teammates' mean percentiles that season
  (windows.team_context), so it can learn "he passes a lot, but so does
  everyone at his club" -- conditioning on the nuisance instead of fighting it.
- which positives: a player's spells are drawn from different seasons and
  clubs where he has them (two spells of one club-season are near-duplicates
  that mostly teach team context), and players seen at two clubs fill
  `mover_share` of every batch: their cross-club pairs are what teach a style
  that travels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Config:
    dim: int = 32             # embedding size
    hidden: int = 128
    dropout: float = 0.1
    tau: float = 0.1          # contrastive temperature: lower = sharper
    lam: float = 0.3          # adversary strength; 0 turns it off
    players_per_batch: int = 64
    spells_per_player: int = 4
    epochs: int = 60
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup: float = 0.3       # share of training over which lambda ramps up from 0
    context: bool = False     # also feed the team's style (windows.team_context)
    mover_share: float = 0.0  # share of each batch from players seen at 2+ clubs
    diverse: bool = False     # draw a player's spells from different club-seasons first
    encoder: str = "mlp"      # "mlp", or "linear": today's engine with learned weights
    seed: int = 0

    def asdict(self) -> dict:
        return asdict(self)


class _Reverse(torch.autograd.Function):
    """Identity forward; the gradient flips sign (times lambda) backward."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def reverse_gradient(x: torch.Tensor, lam: float) -> torch.Tensor:
    return _Reverse.apply(x, lam)


class Encoder(nn.Module):
    def __init__(self, n_in: int, cfg: Config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class LinearEncoder(nn.Module):
    """Today's engine, made learnable: z = unit((x - a * ctx) * w), one weight w
    and one team adjustment a per feature -- 72 numbers. w starts at the
    engine's trait weights and a near 0, so before training this *is* the
    engine; a is squashed into (0, 1), so it can only subtract team style,
    never add it, and the team can't become a shortcut to the player."""

    def __init__(self, n_features: int, init_weights: np.ndarray, context: bool):
        super().__init__()
        w = torch.tensor(init_weights, dtype=torch.float32)
        self.raw_w = nn.Parameter(torch.log(torch.expm1(w)))     # softplus(raw_w) == w at start
        self.raw_a = nn.Parameter(torch.full((n_features,), -4.0))  # sigmoid(-4) ~ 0.02
        self.n, self.context = n_features, context

    def weights(self) -> torch.Tensor:
        return F.softplus(self.raw_w)

    def adjustment(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_a)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spell = x[:, : self.n]
        if self.context:
            spell = spell - self.adjustment() * x[:, self.n:]
        return F.normalize(spell * self.weights(), dim=-1)


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, tau: float) -> torch.Tensor:
    """Supervised contrastive loss: for each spell, the log-probability of its
    same-player spells among all others in the batch, averaged."""
    sim = z @ z.T / tau
    self_mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & ~self_mask
    has_pos = pos.any(dim=1)
    mean_pos = (log_prob * pos).sum(dim=1)[has_pos] / pos.sum(dim=1)[has_pos]
    return -mean_pos.mean()


def _pick(groups: list[np.ndarray], k: int, diverse: bool, rng: np.random.Generator) -> np.ndarray:
    """k of a player's spells. `groups` holds his spells per club-season;
    diverse takes one from each club-season in turn, then a second from each,
    and so on, so his positives span seasons and clubs before any repeats."""
    spells = np.concatenate(groups)
    if not diverse or len(groups) == 1:
        return rng.choice(spells, k, replace=len(spells) < k)
    pools = [rng.permutation(groups[i]) for i in rng.permutation(len(groups))]
    out, turn = [], 0
    while len(out) < k:
        for pool in pools:
            if len(out) < k:
                out.append(pool[turn % len(pool)])
        turn += 1
    return np.array(out)


def _batches(players: list[list[np.ndarray]], movers: np.ndarray, cfg: Config,
             rng: np.random.Generator):
    """One epoch of batches: players drawn without replacement, a few spells
    each, with players seen at 2+ clubs making up `mover_share` of a batch."""
    # no players at two clubs (a small or synthetic sample): plain sampling
    n_move = int(round(cfg.players_per_batch * cfg.mover_share)) if len(movers) else 0
    rest = rng.permutation(np.setdiff1d(np.arange(len(players)), movers))
    moving = rng.permutation(movers)
    steps = len(players) // cfg.players_per_batch
    for b in range(steps):
        chosen = np.concatenate([
            moving[np.arange(b * n_move, (b + 1) * n_move) % max(1, len(moving))] if n_move else [],
            rest[np.arange(b * (cfg.players_per_batch - n_move), (b + 1) * (cfg.players_per_batch - n_move)) % len(rest)],
        ]).astype(int)
        chosen = np.unique(chosen)
        yield np.concatenate([_pick(players[p], cfg.spells_per_player, cfg.diverse, rng) for p in chosen])


def inputs(x: np.ndarray, ctx: np.ndarray | None, cfg: Config) -> np.ndarray:
    """The encoder's input: the spell, and with `context` his team's style beside it."""
    return np.hstack([x, ctx]).astype(np.float32) if cfg.context else x


def train(x: np.ndarray, players: np.ndarray, teams: np.ndarray, cfg: Config,
          seasons: np.ndarray | None = None, ctx: np.ndarray | None = None,
          init_weights: np.ndarray | None = None, log=None) -> nn.Module:
    """Fit an encoder on spells x (n, 36) with their player and club labels
    (and season, for picking diverse positives; team style, with `context`).
    Players need 2+ spells to have a positive, so the rest are left out."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    x = inputs(x, ctx, cfg)
    _, pid = np.unique(players, return_inverse=True)
    _, tid = np.unique(teams, return_inverse=True)
    stint = teams.astype(str) if seasons is None else np.char.add(teams.astype(str), seasons.astype(str))
    by_player, moved = [], []
    for p in range(pid.max() + 1):
        ix = np.flatnonzero(pid == p)
        if len(ix) < 2:
            continue
        groups = [ix[stint[ix] == g] for g in np.unique(stint[ix])]
        if len(np.unique(teams[ix])) > 1:
            moved.append(len(by_player))
        by_player.append(groups)
    moved = np.array(moved, dtype=int)

    X = torch.tensor(x, dtype=torch.float32)
    P = torch.tensor(pid)
    T = torch.tensor(tid)
    if cfg.encoder == "linear":
        n = x.shape[1] // 2 if cfg.context else x.shape[1]
        enc = LinearEncoder(n, init_weights if init_weights is not None else np.ones(n), cfg.context)
        out_dim = n
    else:
        enc = Encoder(x.shape[1], cfg)
        out_dim = cfg.dim
    adv = nn.Sequential(nn.Linear(out_dim, cfg.hidden), nn.ReLU(), nn.Linear(cfg.hidden, int(tid.max()) + 1))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(adv.parameters()),
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * max(1, len(by_player) // cfg.players_per_batch)
    step = 0
    for epoch in range(cfg.epochs):
        enc.train(); adv.train()
        totals = np.zeros(2)
        n = 0
        for batch in _batches(by_player, moved, cfg, rng):
            b = torch.tensor(batch)
            z = enc(X[b])
            con = supcon_loss(z, P[b], cfg.tau)
            # lambda ramps from 0, so the encoder learns players before it fights clubs
            lam = cfg.lam * min(1.0, step / max(1, cfg.warmup * steps))
            team = F.cross_entropy(adv(reverse_gradient(z, lam)), T[b]) if cfg.lam > 0 else z.new_zeros(())
            loss = con + team
            opt.zero_grad()
            loss.backward()
            opt.step()
            totals += [con.item(), team.item()]
            n += 1
            step += 1
        if log and (epoch % 10 == 9 or epoch == cfg.epochs - 1):
            log(f"epoch {epoch + 1}: contrastive {totals[0] / n:.3f}, club {totals[1] / n:.3f}")
    enc.eval()
    return enc


@torch.no_grad()
def embed(enc: nn.Module, x: np.ndarray, ctx: np.ndarray | None = None,
          cfg: Config | None = None) -> np.ndarray:
    enc.eval()
    if cfg is not None:
        x = inputs(x, ctx, cfg)
    return enc(torch.tensor(x, dtype=torch.float32)).numpy()
