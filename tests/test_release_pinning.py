"""The published weights and the code that loads them must not drift apart.

Two ways they can, both closed here:

1. `hydra/hub.py` used to build its URL from `releases/latest`, so cutting any
   new release served different weights to everyone still fetching the old
   ones -- including a reader following a paper that measured them.
2. A checkpoint recorded no package version, and `config_from_dict` fills a
   missing key from the running dataclass. A flag added after a release
   therefore changed what an already-published model did, with nothing in the
   file to say so. `gate_lemma_slots` is the first such flag: it defaults to
   True, and the v2.0.0 weights were published before it existed.
"""
import json

import torch

from hydra.checkpoint import (LEGACY_INFERENCE_DEFAULTS, load_checkpoint,
                              package_version, reconcile_legacy_config,
                              save_model_only)
from hydra.config import config_from_dict
from hydra.hub import MODELS, asset_url


def test_every_published_model_names_its_release():
    assert MODELS, "no published models declared"
    for name, meta in MODELS.items():
        assert meta.get("tag"), f"{name} has no release tag"
        assert meta["tag"].startswith("v"), f"{name}: {meta['tag']!r} is not a tag"


def test_the_download_is_pinned_and_never_follows_latest():
    for name, meta in MODELS.items():
        url = asset_url(name)
        assert "releases/latest" not in url, f"{name} still follows latest"
        assert f"/releases/download/{meta['tag']}/" in url, url
        assert url.endswith(meta["asset"])


def test_slim_checkpoint_records_the_code_that_wrote_it(tmp_path):
    p = tmp_path / "model_only.pt"
    save_model_only(p, model_state={"w": torch.zeros(2)},
                    config_dict={"model": {"gate_lemma_slots": True}})
    payload = torch.load(p, map_location="cpu", weights_only=False)
    assert payload["hydra_version"] == package_version()
    assert payload["hydra_version"], "an empty stamp is no stamp"


def test_a_flag_the_checkpoint_predates_keeps_its_old_value():
    """The regression that matters: v2.0.0 weights must behave like v2.0.0."""
    for section, flags in LEGACY_INFERENCE_DEFAULTS.items():
        for key, legacy in flags.items():
            payload = {"config": {section: {}}}
            changed = reconcile_legacy_config(payload)
            assert payload["config"][section][key] == legacy
            assert any(key in c for c in changed), changed


def test_an_explicit_value_is_never_overwritten():
    for value in (True, False):
        payload = {"config": {"model": {"gate_lemma_slots": value}}}
        assert reconcile_legacy_config(payload) == []
        assert payload["config"]["model"]["gate_lemma_slots"] is value


def test_published_weights_load_with_the_behaviour_they_shipped(tmp_path):
    """End to end, through the real loader and the real config builder.

    A v2.0.0-shaped payload -- no version stamp, no `gate_lemma_slots` -- must
    come back with the gate OFF even though the dataclass default is now on,
    because that is what those weights did when they were published.
    """
    from hydra.config import ModelConfig
    assert ModelConfig().gate_lemma_slots is True, \
        "this test is meaningless unless the current default is True"

    p = tmp_path / "v2_0_0.pt"
    torch.save({"model": {"w": torch.zeros(1)},
                "config": {"model": {"n_slots": 8},
                           "data": {"corpus_dir": str(tmp_path)}}}, p)
    payload = load_checkpoint(p)
    assert "hydra_version" not in payload
    cfg = config_from_dict(payload["config"])
    assert cfg.model.gate_lemma_slots is False
    assert cfg.model.n_slots == 8, "reconciling must not disturb real settings"


def test_reconcile_tolerates_payloads_without_a_config():
    for payload in ({}, {"config": None}, {"config": {"model": None}}):
        assert reconcile_legacy_config(payload) == []


def test_the_model_card_template_states_the_pair(tmp_path):
    """The card is what a downloader reads; it must name the release, the code
    version and what the weights do at inference."""
    import tools.package_model as pm
    for field in ("{tag}", "{version}", "{gate}"):
        assert field in pm.CARD, f"the model card does not state {field}"


def test_repackaging_does_not_claim_to_have_trained_the_weights(tmp_path):
    """Two version facts, kept apart: who wrote the file, who trained it."""
    p = tmp_path / "m.pt"
    save_model_only(p, model_state={"w": torch.zeros(1)},
                    config_dict={"model": {}}, trained_by="1.4.2")
    payload = torch.load(p, map_location="cpu", weights_only=False)
    assert payload["trained_by"] == "1.4.2"
    assert payload["hydra_version"] == package_version()


def test_the_archive_leaves_no_inference_flag_to_a_default(tmp_path, monkeypatch):
    """A release that means to ship the gate on must SAY so in the archive.

    Omitting the flag would make every load pin it to its pre-release value,
    so the asset would quietly ship the old behaviour under a new tag.
    """
    import tarfile

    import tools.package_model as pm

    run = tmp_path / "run"
    run.mkdir()
    torch.save({"model": {"w": torch.zeros(1)},
                "config": {"model": {"n_slots": 8},
                           "data": {"corpus_dir": str(tmp_path)}}},
               run / "model_only.pt")
    (run / "vocab.json").write_text("{}", encoding="utf-8")
    (run / "config.json").write_text(
        json.dumps({"data": {"split_mode": "stratified"}}), encoding="utf-8")

    name = next(iter(MODELS))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["package_model.py", str(run), name])
    pm.main()

    archive = tmp_path / "dist" / MODELS[name]["asset"]
    assert archive.exists()
    with tarfile.open(archive) as tar:
        assert sorted(m.name for m in tar.getmembers()) == \
            ["MODEL_CARD.md", "model_only.pt", "vocab.json"]

    packaged = torch.load(tmp_path / "dist" / "model_only.pt",
                          map_location="cpu", weights_only=False)
    # explicit, so reconciling on load finds nothing left to decide
    assert "gate_lemma_slots" in packaged["config"]["model"]
    assert reconcile_legacy_config(packaged) == []
    # and the run's own checkpoint was not rewritten under it
    original = torch.load(run / "model_only.pt", map_location="cpu",
                          weights_only=False)
    assert "gate_lemma_slots" not in original["config"]["model"]
    card = (run / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert MODELS[name]["tag"] in card
    assert "slot gating at inference" in card
