"""Test material whose text, not whose book, is also in training.

The stratified protocol holds out manuscripts, and it does that correctly:
the sigles ReM gives one physical book are grouped, and no book straddles
train and test. But a medieval work survives in several books, and ReM
sigles those witnesses off a shared stem -- M121F, M121G, M121K ... are eight
fragments of the Kaiserchronik, M084A to M084M one Psalter text in five
libraries. Those are distinct codices in distinct hands, so holding one out
is a real test of an unseen hand. It is not a test of an unseen text.

This measures how much of a test split is in that position: the work is
familiar, the witness is not. CPU only.

Usage:
  python tools/work_overlap.py --run=runs/s_joint --corpus=D:/Corpora/MHD
"""
from __future__ import annotations

import collections
import csv
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from hydra.config import config_from_dict                       # noqa: E402
from hydra.data import file_sigle, load_split_tokens            # noqa: E402


def stem(sigle: str) -> str:
    """ReM sigles a work M121 and its witnesses M121F, M121G, M121K ..."""
    m = re.match(r"M\d+", sigle)
    return m.group(0) if m else sigle


def main() -> None:
    opts = {"run": "runs/s_joint", "corpus": "", "split": "test",
            "meta": "meta/rem_metadata.csv", "out": "runs/work_overlap.json"}
    for a in sys.argv[1:]:
        if a.startswith("--") and "=" in a:
            k, v = a[2:].split("=", 1)
            if k not in opts:
                raise SystemExit(f"unknown option --{k}")
            opts[k] = v

    repo = pathlib.Path(__file__).resolve().parents[1]
    run = pathlib.Path(opts["run"])
    run = run if run.is_absolute() else repo / run
    corpus = pathlib.Path(opts["corpus"]) if opts["corpus"] else None

    cfg = config_from_dict(json.loads((run / "config.json").read_text(encoding="utf-8")))
    splits = json.loads((run / "split.json").read_text(encoding="utf-8"))
    if splits["train"] == splits[opts["split"]]:
        raise SystemExit(f"{run.name} is a chunk split: every file is in every role")

    def local(f: str) -> pathlib.Path:
        name = f.replace("\\", "/").rsplit("/", 1)[-1]
        return (corpus / name) if corpus else pathlib.Path(f)

    def sigle_of(f: str) -> str:
        return file_sigle(pathlib.Path(f.replace("\\", "/").rsplit("/", 1)[-1])).upper()

    titles = {}
    with (repo / opts["meta"]).open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            t = re.sub(r"</?h4>", "", r.get("title") or "")
            titles[r["sigle"].upper()] = re.sub(r"^M\d+[A-Za-z]*:\s*", "", t).strip()

    train_stems = {stem(sigle_of(f)) for f in splits["train"]}
    total = shared = 0
    works: collections.Counter = collections.Counter()
    for f in splits[opts["split"]]:
        docs = load_split_tokens([str(local(f))], cfg.data.on_mismatch, cfg.model.n_slots,
                                 cfg.data.combined_tags, cfg.data.align_max_items)
        n = sum(1 for d in docs for t in d if t.lemmas is not None)
        total += n
        if stem(sigle_of(f)) in train_stems:
            shared += n
            works[titles.get(sigle_of(f), sigle_of(f))] += n

    res = {"run": run.name, "split": opts["split"], "tokens": total,
           "shared_work_tokens": shared,
           "shared_work_pct": 100.0 * shared / total if total else 0.0,
           "n_works": len(works),
           "works": [{"title": w, "tokens": n} for w, n in works.most_common()]}
    print(f"{res['split']} tokens {total:,}; sharing a work with training "
          f"{shared:,} ({res['shared_work_pct']:.1f}%) over {len(works)} works")
    for w in res["works"]:
        print(f"   {w['tokens']:7,}  {w['title'][:56]}")
    dest = repo / opts["out"]
    dest.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", dest.relative_to(repo).as_posix())


if __name__ == "__main__":
    main()
