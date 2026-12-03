"""cfg.gate_lemma_slots: the lemma decoder runs only on the slots that decode.

The lemma decoder is two thirds of the forward pass by measurement and runs
once per slot, K = 8, whilst a ReM token averages about one item. Everything
past the first NULL part of speech was generated and then dropped on the floor
by metrics.decode_batch's prefix rule, so gating it is not a trade-off and the
test that matters is not an accuracy bound: it is that the decoded strings are
IDENTICAL, character for character, at every rate of empty slots.

The gate must also stay out of the way of teacher forcing, where the gold
count -- not the predicted one -- decides which slots carry a target.
"""
import dataclasses

import torch

from hydra.data import IGNORE, Token
from hydra.metrics import decode_batch
from hydra.model import HydraModel
from hydra.vocab import NULL, PAD, Vocabs

T, H, W, L = 8, 4, 12, 16
# a NULL bias sweep: far below the other classes, level with them, far above.
# The middle of the sweep is what produces a ragged mask -- some tokens one
# item, some several -- which is the case the prefix rule actually meets.
BIASES = (-50.0, -4.0, -2.0, 0.0, 2.0, 4.0, 50.0)


def build(model_cfg, **kw):
    toks = [Token(f"w{i}", [f"l{i}"], [f"P{i}"], [f"M{i}"]) for i in range(12)] * 3
    vocabs = Vocabs.build(toks)
    cfg = dataclasses.replace(model_cfg, **kw)
    torch.manual_seed(0)
    model = HydraModel(cfg, len(vocabs.chars), len(vocabs.pos), len(vocabs.morph),
                       W, L, T, H, n_lemma_types=len(vocabs.lemma_types))
    model.eval()
    return model, vocabs


def random_chars(n_chars, B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    chars = torch.randint(3, n_chars, (B, T + 2 * H, W), generator=g)
    chars[:, :, 6:] = PAD
    return chars


def triples(preds):
    return [[(p.lemma, p.pos, p.morph) for p in row] for row in preds]


def _compare(model, vocabs, bias):
    with torch.no_grad():
        model.pos_head.bias[NULL] = bias
    chars = random_chars(len(vocabs.chars))
    surf = [["x"] * T for _ in range(chars.shape[0])]
    with torch.no_grad():
        ungated = model(chars, gate_slots=False)
        gated = model(chars, gate_slots=True)
    assert ungated.slot_keep is None
    a = triples(decode_batch(ungated, vocabs, surf, 0.5, model=model))
    b = triples(decode_batch(gated, vocabs, surf, 0.5, model=model))
    return a, b, gated.slot_keep


def test_predictions_are_identical_at_every_null_rate(model_cfg):
    model, vocabs = build(model_cfg)
    rates = []
    for bias in BIASES:
        a, b, keep = _compare(model, vocabs, bias)
        assert a == b, f"gating changed the output at NULL bias {bias}"
        rates.append(keep.float().mean().item())
    assert min(rates) < max(rates), "the sweep never changed the mask"
    assert any(0.0 < r < 1.0 for r in rates), "no ragged mask in the sweep"


def test_classifier_path_is_identical(model_cfg):
    """The classify-or-generate head runs per slot too, over ~36k classes in
    the real vocabulary, and is gated by the same mask."""
    model, vocabs = build(model_cfg, lemma_classifier=True)
    for bias in BIASES:
        a, b, _ = _compare(model, vocabs, bias)
        assert a == b, f"gating changed the classifier's output at bias {bias}"


def test_autoregressive_decoder_is_identical(model_cfg):
    """The AR decoder generates outside forward, in decode_batch, so it is
    gated there instead -- the same mask, a different place."""
    model, vocabs = build(model_cfg, lemma_decoder="ar_tcn")
    for bias in BIASES:
        a, b, _ = _compare(model, vocabs, bias)
        assert a == b, f"gating changed the AR output at bias {bias}"


def test_slot_zero_is_always_kept(model_cfg):
    """Decoding forces slot 0 non-NULL, so a token can never decode to nothing
    however certain the head is that the slot is empty."""
    model, vocabs = build(model_cfg)
    a, b, keep = _compare(model, vocabs, 50.0)
    assert a == b
    assert keep[..., 0].all()
    assert keep.sum(dim=-1).eq(1).all(), "NULL everywhere should keep one slot"
    for row in a:
        for _lemma, pos, _morph in row:
            assert "+" not in pos, "one kept slot cannot decode to two items"


def test_the_decoder_really_sees_fewer_rows(model_cfg):
    """The saving itself, counted on the decoder's own input tensor."""
    model, vocabs = build(model_cfg)
    seen = []
    model.lemma_decoder.register_forward_pre_hook(
        lambda mod, args: seen.append(args[0].shape[0]))
    _compare(model, vocabs, 50.0)
    ungated, gated = seen
    B = 2
    assert ungated == B * T * model.K
    assert gated == B * T, f"expected one row per token, got {gated}"


def test_teacher_forcing_is_never_gated(model_cfg):
    """Training targets live in the slots the GOLD count fills, which the
    model's own NULL predictions know nothing about. The gate must be inert
    wherever a teacher is given, and in training mode either way."""
    model, vocabs = build(model_cfg, lemma_decoder="ar_tcn")
    chars = random_chars(len(vocabs.chars))
    K = model.K
    teacher = torch.full((chars.shape[0], T, K, L), IGNORE)
    with torch.no_grad():
        model.pos_head.bias[NULL] = 50.0
        assert model(chars, lemma_teacher=teacher).slot_keep is None
    model.train()
    with torch.no_grad():
        assert model(chars).slot_keep is None
