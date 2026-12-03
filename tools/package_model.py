"""Bundle a run directory into a release asset that `hydra-tag` can fetch.

    python tools/package_model.py runs/stage2 de-4corpus

writes dist/hydra-de-4corpus.tar.gz holding model_only.pt, vocab.json and a
model card. hydra/hub.py expects those three names at the archive root; the
name on the command line must be a key of hub.MODELS.

Upload it as an asset of a GitHub release and `--model de-4corpus` works on
any machine:

    gh release create v2.1.0 dist/hydra-de-4corpus.tar.gz --generate-notes
    gh release upload v2.1.0 dist/hydra-mhg.tar.gz

The tag must match the `tag` field of the model's hub.MODELS entry: that is
what pins the download, and publishing weights under a tag hub.py does not
name leaves users fetching the previous release.
"""
from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hydra.hub import MODELS  # noqa: E402

CARD = """# Hydra model: {name}

{summary}

| | |
|---|---|
| run | `{run}` |
| released as | {tag} |
| weights trained by | hydra-tagger {trained_by} |
| archive built by | hydra-tagger {version} |
| slot gating at inference | {gate} |
| split protocol | {protocol} |
| parameters | {params} |
| training corpora | {corpora} |
| checkpoint | {ckpt_mb:.0f} MB |

Use it with:

    pip install "hydra-tagger @ git+https://github.com/Lukasz-G/Hydra"
    hydra-tag --model {name} --input texts/ --output tagged/

The first call downloads this archive and caches it; later calls read the
cache. Output is 4-column TSV: surface, lemma, part of speech, morphology,
with the items of a multi-item token joined by `+`.

Licence: CC BY-SA 4.0 for these weights, Apache-2.0 for the code. The
corpora the model was trained on are
not redistributed and carry their own terms; see NOTICE in the repository.
"""


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    run, name = Path(sys.argv[1]), sys.argv[2]
    if name not in MODELS:
        raise SystemExit(f"{name!r} is not in hydra.hub.MODELS "
                         f"({', '.join(MODELS)}); add it there first")

    ckpt, vocab = run / "model_only.pt", run / "vocab.json"
    for f in (ckpt, vocab):
        if not f.exists():
            raise SystemExit(f"{f} is missing")

    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    import torch
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    params = sum(v.numel() for v in payload["model"].values())
    trained_by = payload.get("trained_by") or payload.get("hydra_version")
    if trained_by is None:
        print(f"note: {ckpt} predates the version stamp, so the card will say "
              f"the training code is unknown rather than guess at it.",
              file=sys.stderr)

    # The archive must carry EXPLICIT inference flags. Shipping a config that
    # omits one means checkpoint.reconcile_legacy_config pins it to its
    # pre-release value on every load -- correct for weights published before
    # the flag existed, and wrong for a release that intends to ship it ON.
    # Writing the value we mean closes that: nothing is left to a default.
    from hydra.checkpoint import (LEGACY_INFERENCE_DEFAULTS, package_version,
                                  save_model_only)
    from hydra.config import ModelConfig
    pkg_cfg = json.loads(json.dumps(payload["config"]))
    settled = []
    for section, flags in LEGACY_INFERENCE_DEFAULTS.items():
        sec = pkg_cfg.setdefault(section, {})
        for key in flags:
            if key not in sec:
                sec[key] = getattr(ModelConfig(), key)
                settled.append(f"{section}.{key}={sec[key]!r}")
    if settled:
        print("writing explicit inference settings into the archive: "
              + ", ".join(settled))
    gate = pkg_cfg.get("model", {}).get("gate_lemma_slots")

    # repackage rather than tar the run's own file, so the run directory keeps
    # the checkpoint its log describes and the archive gets the stamps
    dist = Path("dist")
    dist.mkdir(exist_ok=True)
    packaged = dist / "model_only.pt"
    save_model_only(packaged, model_state=payload["model"], config_dict=pkg_cfg,
                    trained_by=trained_by or "unknown")

    card = run / "MODEL_CARD.md"
    card.write_text(CARD.format(
        name=name,
        summary=MODELS[name]["summary"].capitalize() + ".",
        run=run.name,
        tag=MODELS[name]["tag"],
        trained_by=trained_by or "unknown (predates the version stamp)",
        version=package_version(),
        gate="on" if gate else "off",
        protocol=cfg.get("data", {}).get("split_mode", "unknown"),
        params=f"{params / 1e6:.1f}M",
        corpora=MODELS[name].get("corpora")
        or cfg.get("data", {}).get("corpus_dir", "see config.json"),
        ckpt_mb=packaged.stat().st_size / 1e6,
    ), encoding="utf-8")

    out = dist / MODELS[name]["asset"]
    with tarfile.open(out, "w:gz") as tar:
        tar.add(packaged, arcname="model_only.pt")
        for f in (vocab, card):
            tar.add(f, arcname=f.name)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB) "
          f"from {run} ({params / 1e6:.1f}M parameters)")


if __name__ == "__main__":
    main()
