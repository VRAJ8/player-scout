"""The learned embedding (scout/embedding.py): the pieces that are easy to get
subtly wrong -- the gradient reversal, the contrastive loss, the engine-shaped
linear encoder, the positive sampling -- and that training runs at all."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scout import embedding  # noqa: E402


def test_gradient_reversal_is_identity_forward_and_flips_backward():
    x = torch.tensor([1.0, -2.0], requires_grad=True)
    y = embedding.reverse_gradient(x, 0.5)
    assert torch.equal(y, x)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.tensor([-0.5, -0.5]))


def test_contrastive_loss_rewards_a_players_spells_being_together():
    labels = torch.tensor([0, 0, 1, 1])
    together = torch.nn.functional.normalize(torch.tensor([[1.0, 0], [1, 0.01], [0, 1], [0.01, 1]]), dim=1)
    apart = torch.nn.functional.normalize(torch.tensor([[1.0, 0], [0, 1], [1, 0.01], [0.01, 1]]), dim=1)
    assert embedding.supcon_loss(together, labels, 0.1) < embedding.supcon_loss(apart, labels, 0.1)


def test_the_linear_encoder_starts_as_the_engine():
    w = np.array([0.5, 0.7, 1.0], dtype=np.float32)
    enc = embedding.LinearEncoder(3, w, context=False)
    x = np.random.default_rng(0).normal(size=(4, 3)).astype(np.float32)
    ref = x * w
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    assert np.allclose(enc(torch.tensor(x)).detach().numpy(), ref, atol=1e-6)


def test_the_team_adjustment_can_only_subtract():
    enc = embedding.LinearEncoder(2, np.ones(2, dtype=np.float32), context=True)
    with torch.no_grad():
        enc.raw_a.fill_(50.0)                     # as far as it goes: a -> 1
    a = enc.adjustment()
    assert torch.all((a > 0) & (a <= 1))


def test_diverse_positives_cover_every_club_season_first():
    rng = np.random.default_rng(0)
    groups = [np.array([0, 1, 2]), np.array([10, 11]), np.array([20, 21])]
    picks = embedding._pick(groups, 3, diverse=True, rng=rng)
    assert {p // 10 for p in picks} == {0, 1, 2}


def test_training_runs_and_gives_unit_vectors():
    rng = np.random.default_rng(0)
    players = np.repeat(np.arange(40), 3)
    x = (rng.normal(size=(40, 6))[players] + 0.1 * rng.normal(size=(120, 6))).astype(np.float32)
    teams = np.array([f"t{p % 8}" for p in players])
    for cfg in (embedding.Config(epochs=3, players_per_batch=8, lam=0.3),
                embedding.Config(epochs=3, players_per_batch=8, encoder="linear", diverse=True, mover_share=0.25)):
        enc = embedding.train(x, players, teams, cfg, init_weights=np.ones(6, dtype=np.float32))
        z = embedding.embed(enc, x, None, cfg)
        assert np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)
