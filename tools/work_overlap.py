"""Test material whose text, not whose book, is also in training.

The stratified protocol holds out manuscripts, and it does that correctly:
the sigles ReM gives one physical book are grouped, and no book straddles
train and test. But a medieval work survives in several books, and ReM
sigles those witnesses off a shared stem -- M121F, M121G, M121K ... are eight
fragments of the Kaiserchronik, M084A to M084M one Psalter text in five
libraries. Those are distinct codices in distinct hands, so holding one out
is a real test of an unseen hand. It is not a test of an unseen text.

This measures how much of a test split is in that position -- the work is
familiar, the witness is not -- and, given a prediction dump, what that
position is worth: the subset scored against the rest, each split again by
whether the surface itself was in training. CPU only.

Usage:
  python tools/work_overlap.py --run=runs/s_joint --corpus=D:/Corpora/MHD       --hydra=s_joint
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
    opts = {"hydra": "", "run": "runs/s_joint", "corpus": "", "split": "test",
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
    spans = []                      # (is_shared, start, end) in dump order
    for f in splits[opts["split"]]:
        docs = load_split_tokens([str(local(f))], cfg.data.on_mismatch, cfg.model.n_slots,
                                 cfg.data.combined_tags, cfg.data.align_max_items)
        n = sum(1 for d in docs for t in d if t.lemmas is not None)
        is_shared = stem(sigle_of(f)) in train_stems
        spans.append((is_shared, total, total + n,
                      titles.get(sigle_of(f), sigle_of(f))))
        total += n
        if is_shared:
            shared += n
            works[titles.get(sigle_of(f), sigle_of(f))] += n

    # --- is a familiar text worth anything, when the hand is new? ---------
    # Counting the overlap says how much of the test set is in that position.
    # It does not say what it buys, which is the question a philologist asks
    # first. Scoring the two subsets does, and the unseen-surface rate of each
    # is reported beside it: a work already in training is also a work whose
    # vocabulary is, and without that rate the accuracy gap means nothing.
    scored = {}
    dump = run.parent / f"dump.{opts['hydra'] or run.name}.tsv"
    if dump.exists():
        rows = [l.split(chr(9)) for l in dump.read_text(encoding="utf-8").splitlines()[1:]]
        if len(rows) != total:
            raise SystemExit(f"{dump.name}: {len(rows)} rows against {total} tokens")
        train_surfaces, train_lemmas = set(), set()
        for f in splits["train"]:
            docs = load_split_tokens([str(local(f))], cfg.data.on_mismatch, cfg.model.n_slots,
                                     cfg.data.combined_tags, cfg.data.align_max_items)
            for d in docs:
                for tok in d:
                    if tok.lemmas is None:
                        continue
                    train_surfaces.add(tok.surface)
                    train_lemmas.update(tok.lemmas)
        for label, want in (("shared_work", True), ("rest", False)):
            idx = [i for is_shared, a, b, _ in spans if is_shared is want
                   for i in range(a, b)]
            if not idx:
                continue
            scored[label] = {
                "n": len(idx),
                "lemma": 100.0 * sum(rows[i][3] == rows[i][1] for i in idx) / len(idx),
                "pos": 100.0 * sum(rows[i][4] == rows[i][2] for i in idx) / len(idx),
                "unseen_pct": 100.0 * sum(rows[i][0] not in train_surfaces
                                          for i in idx) / len(idx),
            }
            # Split again by whether the surface itself was in training, so
            # that "the text is familiar" can be told apart from "the words
            # are". SS4.2 decomposes the protocol gap the same way.
            for part, want_seen in (("seen", True), ("unseen", False)):
                sub = [i for i in idx
                       if (rows[i][0] in train_surfaces) is want_seen]
                if sub:
                    scored[label][f"{part}_lemma"] = (
                        100.0 * sum(rows[i][3] == rows[i][1] for i in sub) / len(sub))
                    scored[label][f"{part}_n"] = len(sub)
            # Whether the second witness is doing the work it looks like it is
            # doing: for a surface training never saw, is the LEMMA one that
            # training did see? If a familiar text helps because it supplies
            # the vocabulary of the passage, this share is where it shows.
            unseen = [i for i in idx if rows[i][0] not in train_surfaces]
            if unseen:
                scored[label]["unseen_lemma_known_pct"] = (
                    100.0 * sum(rows[i][1] in train_lemmas for i in unseen) / len(unseen))
                top = collections.Counter()
                for is_shared, a, b, title in spans:
                    if is_shared is want:
                        top[title] += sum(1 for i in range(a, b)
                                          if rows[i][0] not in train_surfaces)
                title, n = top.most_common(1)[0]
                scored[label]["unseen_top_work"] = title
                scored[label]["unseen_top_pct"] = 100.0 * n / len(unseen)
        for label, v in scored.items():
            print(f"   {label:11s} n={v['n']:6,}  lemma {v['lemma']:5.2f}  "
                  f"pos {v['pos']:5.2f}  unseen surfaces {v['unseen_pct']:5.2f}%")

    res = {"run": run.name, "split": opts["split"], "tokens": total,
           "scored": scored,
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
