"""Configuration: TOML file -> nested frozen dataclasses, with dotted-key overrides."""
from __future__ import annotations

import ast
import dataclasses

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunConfig:
    run_dir: str = "runs/default"
    seed: int = 1337


@dataclass(frozen=True)
class DataConfig:
    corpus_dir: str | None = None
    train_dir: str | None = None
    dev_dir: str | None = None
    test_dir: str | None = None
    dev_fraction: float = 0.05
    test_fraction: float = 0.05
    split_seed: int = 42
    # "file": random whole manuscripts held out (hard protocol, historical default)
    # "stratified": whole manuscripts held out, balanced by dialect x period x type
    #               (requires metadata_csv), token-weighted
    # "chunk": random chunks within all files (protocol comparable to Pie/Schmid)
    split_mode: str = "file"
    metadata_csv: str | None = None
    # directory of additional UNANNOTATED text files (one token per line),
    # added to the training set as context-only tokens (masked-LM signal)
    extra_train_dir: str | None = None
    # use this existing vocab.json instead of building one — required when a
    # fine-tune must share embeddings with a pretraining run's vocabulary
    vocab_file: str | None = None
    limit_files: int = 0  # >0: cap files per split (smoke runs)
    max_word_len: int = 48
    max_lemma_len: int = 32
    chunk_len: int = 128
    halo: int = 16
    on_mismatch: str = "skip"  # "skip" | "error"
    # only useful with small chunk_len: at chunk_len=128 ~85% of chunks contain
    # a multi-item token, so upsampling them rebalances nothing
    multi_item_upsample: int = 1
    lemma_type_min_freq: int = 1  # train freq threshold for the lemma-classifier vocab
    word_type_min_freq: int = 2   # train freq threshold for the masked-LM word vocab
    mask_prob: float = 0.15       # fraction of tokens blanked for the masked-LM aux
    # train-time spelling augmentation: fraction of training tokens passed
    # through the learned diplomatic-noise sampler (input chars only; targets
    # untouched). Requires noise_rules. Within a chosen token the learned
    # identity mass still applies, so the changed-token rate is lower than this.
    spelling_noise: float = 0.0
    noise_rules: str | None = None  # path to meta/rem_layers/noise_rules.json
    # within a chosen token, scales the non-identity replacement mass (the
    # offline MHDBDB pipeline used 0.3). spelling_noise=1.0 with strength 0.3
    # reproduces that regime, resampled fresh every epoch: clean corpora fed
    # via extra_train_dir are then seen alternately clean and noised — the
    # normalised/diplomatic input swap
    spelling_noise_strength: float = 1.0
    # surface -> normalised-form lookup (tools/build_norm_lookup.py): the
    # masked-LM word-type targets are built over normalised forms, folding
    # spelling variants onto one class; a token's corpus-carried norm
    # (2-column unannotated files) takes precedence over the lookup
    norm_lookup: str | None = None
    # ABLATION: treat each token as ONE item with a combined tag ("APPR+NA")
    # and a joined lemma ("in+hant") instead of splitting on '+'. This is
    # RNNTagger's convention and the baseline the K=8 slot decoder has never
    # been measured against (paper SS6.2). Pair with model.n_slots = 1.
    combined_tags: bool = False
    # Max items a token may have before it is skipped as malformed. 0 = use
    # model.n_slots, which is right for the slot decoder. It is NOT right for
    # the combined_tags ablation: that sets n_slots=1, which would skip every
    # multi-item token -- exactly the tokens the ablation exists to measure,
    # silently shrinking its test set (observed: n=91,726 vs the baseline's
    # 94,259, short by precisely the 2,533 multi-item tokens). The ablation
    # must set this to the BASELINE's n_slots (8) so both arms skip the same
    # tokens and are scored on the same n.
    align_max_items: int = 0
    # CSV with a 'file' column and a label column (default 'corpus') giving the
    # language/variety of each document. Supervision for model.language_head,
    # and free: the corpus a file belongs to is already known.
    language_map: str | None = None
    language_field: str = "corpus"
    # Hold out MANUSCRIPTS rather than sigles under split_mode='stratified'.
    # ReM's sigles are not manuscript-unique -- M402/M402Y are one book -- so
    # sigle-level holdout let one scribe's hand reach both sides (15.2% of dev
    # tokens in runs/s_crf; test was clean). Default OFF so every split
    # produced before 2026-09-15 still reproduces exactly.
    group_by_manuscript: bool = False
    num_workers: int = 0

    def __post_init__(self) -> None:
        if self.on_mismatch not in ("skip", "error"):
            raise ValueError(f"data.on_mismatch must be 'skip' or 'error', got {self.on_mismatch!r}")
        if self.split_mode not in ("file", "stratified", "chunk"):
            raise ValueError(f"data.split_mode must be file|stratified|chunk, got {self.split_mode!r}")
        if self.split_mode == "stratified" and not self.metadata_csv:
            raise ValueError("data.split_mode='stratified' requires data.metadata_csv")
        if self.spelling_noise > 0 and not self.noise_rules:
            raise ValueError("data.spelling_noise > 0 requires data.noise_rules")
        if self.corpus_dir is None and self.train_dir is None:
            raise ValueError("config must set data.corpus_dir or data.train_dir")
        if self.train_dir is not None and (self.dev_dir is None):
            raise ValueError("data.train_dir requires data.dev_dir")


@dataclass(frozen=True)
class ModelConfig:
    d_char: int = 64
    d_tok: int = 256
    d_model: int = 512
    n_slots: int = 8
    kernel_size: int = 3
    char_tcn_dilations: tuple[int, ...] = (1, 2, 4, 8)
    ctx_tcn_dilations: tuple[int, ...] = (1, 2, 4)
    d_dec: int = 256
    # refinement TCN inside the lemma decoder. The decoder is two thirds of the
    # forward pass by measurement, so its depth is a knob and not a constant:
    # (1,) halves this stack for the slim-decoder arm.
    dec_refine_dilations: tuple[int, ...] = (1, 2)
    # run the lemma decoder and the lemma classifier only on the slots that
    # decoding will actually read -- slot 0, then the prefix up to the first
    # NULL part of speech, which is the rule metrics.decode_batch applies
    # AFTER the fact. Bit-identical by construction: the slots this skips are
    # exactly the ones whose output was computed and then discarded. ReM
    # averages ~1.03 items per token against n_slots = 8, so this is most of
    # the decoder's work. Inference only -- teacher forcing needs every gold
    # slot -- and off reproduces the ungated path for the equivalence test.
    gate_lemma_slots: bool = True
    lemma_cross_attention: bool = True
    lemma_classifier: bool = False   # classify-or-generate hybrid head
    lemma_decoder: str = "grid"      # "grid" (parallel) | "ar_tcn" (causal-TCN autoregressive)
    tcn_channel_gate: bool = False   # ECA-style channel gating in encoder TCN blocks
    ctx_self_attention: bool = False # one self-attention layer after the context TCN
    masked_lm: bool = False          # masked-token auxiliary head on the context encoder
    attention_pooling: bool = False  # learned-query pooling over char states (vs max-pool)
    joint_tag: bool = False          # auxiliary head over combined POS|morph tags
    pretrain_mlm: bool = False       # MLM-only mode: skip tagging heads in forward
    # linear-chain CRF over the slot-0 POS sequence, modelling dependencies
    # ACROSS tokens (the heads are otherwise independent per token). Motivated
    # by §5.4: the tag-conditioned decoder's remaining headroom is entirely
    # gated by POS accuracy. Slot 0 only -- 76 states, 5,776 transitions.
    pos_crf: bool = False
    # predict-then-condition cascade (POS -> morph -> lemma), mirroring
    # RNNTagger's tag-conditioned lemmatiser. "off" | "lemma" (feed POS+morph
    # into the lemma decoder) | "morph+lemma" (also feed POS into the morph
    # head). Gold tags are teacher-forced in training, predicted at inference.
    tag_condition: str = "off"
    tag_cond_dim: int = 64           # width of the POS/morph conditioning embeddings
    # also condition the classify-or-generate head (lemma *selection* is where
    # most lemma errors live, so this is on by default; separable for ablation)
    tag_condition_classifier: bool = True
    # consume the tag DISTRIBUTION instead of one hard decision: the
    # conditioning vector becomes a softmax-weighted blend of the tag rows, so
    # the lemma head degrades gracefully where the tagger is unsure instead of
    # inheriting a single wrong argmax. Motivated by the oracle gap (§5.4) and
    # by the confidence gate's failure -- the gate discarded the argmax for an
    # UNTRAINED "unsure" row and only ever hurt; a blend does neither.
    # The distribution is detached: this changes what the lemma head consumes,
    # not what trains the tagger (gradient flow is a separate ablation).
    tag_cond_soft: bool = False
    # explicit item-count head. Item count is otherwise implicit -- decoding
    # reads slots until the first NULL POS -- and the error analysis localises
    # the multi-item gap there: count is right only ~87% of the time and the
    # errors are UNDER-segmentation to n=1, while content given the count is
    # about as good as on single-item tokens. This predicts the count directly
    # from the token representation instead.
    count_head: bool = False
    # language-ID cascade: predict which variety a token's document is in, and
    # feed that prediction forward into the POS, morph and lemma heads -- the
    # same predict-then-condition discipline as tag_condition, one level up.
    # Active in MLM pretraining as well as fine-tuning: the head sits above the
    # pretrain_mlm return, so a pretrained encoder already knows the varieties
    # apart before any tagging loss is seen.
    language_head: bool = False
    # predict the token's whole '+'-joined POS sequence as one class and feed
    # it into the slot heads. Measured worth: +0.64pp overall POS (sd 0.04,
    # 3 seeds) for the representation, 81% of it on single-item tokens.
    combo_head: bool = False
    dropout: float = 0.15

    def __post_init__(self) -> None:
        if self.tag_condition not in ("off", "lemma", "morph+lemma"):
            raise ValueError("model.tag_condition must be off|lemma|morph+lemma, "
                             f"got {self.tag_condition!r}")


@dataclass(frozen=True)
class LossConfig:
    w_pos: float = 1.0
    w_morph: float = 1.0
    w_lemma: float = 1.5
    w_lemma_cls: float = 1.0
    w_mlm: float = 0.5
    w_joint_tag: float = 0.5
    w_count: float = 0.5        # model.count_head
    w_lang: float = 0.5         # model.language_head
    w_combo: float = 0.5        # model.combo_head
    null_weight: float = 0.2
    # label smoothing for the tagging/classification heads (pos, morph, lemma
    # chars, lemma classifier, joint tag); the masked-LM aux stays unsmoothed —
    # its long-tail word-type distribution is diffuse enough already
    label_smoothing: float = 0.0


@dataclass(frozen=True)
class TrainConfig:
    batch_chunks: int = 16
    max_epochs: int = 60
    lr: float = 3e-4
    lr_min: float = 1e-5
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    amp: bool = True
    # "fp16" (GradScaler) or "bf16" (fp32-range exponent, no scaler — cures
    # activation overflows on large models; needs Ampere+)
    amp_dtype: str = "fp16"
    patience: int = 8
    min_delta: float = 0.0005
    log_every_steps: int = 50
    # LR multiplier for the large classification heads (lemma_cls/mlm/joint),
    # which train slower than the pretrained/warm encoder at big d_model
    cls_head_lr_mult: float = 1.0
    # exponential moving average of weights (0 = off; typical 0.999). Dev eval
    # and best.pt use the EMA weights; last.pt keeps raw weights + shadow.
    ema_decay: float = 0.0
    # model.tag_cond_soft: linearly ramp the hard->soft mix over this many
    # optimiser steps (0 = soft from step 0). At lambda=0 the conditioning is
    # a plain gold lookup, so step 0 is bit-identical to a hard-conditioned
    # checkpoint and warm-starting stays a provable no-op -- the property that
    # made the cascade and CRF runs interpretable.
    tag_cond_ramp_steps: int = 0


@dataclass(frozen=True)
class DistributedConfig:
    backend: str = "auto"  # "auto" | "gloo" | "nccl"


@dataclass(frozen=True)
class InferConfig:
    batch_chunks: int = 32
    snap_lemmas: bool = True  # lexicon-constrained snapping of generated lemmas
    # classify-or-generate: use the classifier's lemma only when its softmax
    # probability clears this bar; otherwise trust the character generator.
    # 0.3 won the dev sweep {0.3, 0.5, 0.7, 0.9} (nearly flat to 0.5)
    classifier_min_prob: float = 0.3
    # tag-conditioning gate (model.tag_condition): feed a predicted POS/morph
    # into the downstream heads only when its softmax probability clears this
    # bar, else a learned "unsure" embedding. 0.0 = always trust the argmax.
    tag_cond_min_prob: float = 0.0
    # diagnostic: feed GOLD tags as conditioning instead of predicted ones.
    # Separates "does conditioning help" from "does the tag head's own error
    # rate eat the gain". Never use for reported numbers.
    tag_cond_oracle: bool = False
    # model.count_head: trust the predicted item count only above this softmax
    # probability, else fall back to the first-NULL rule. Unlike the tag-cond
    # gate -- whose fallback was an UNTRAINED "unsure" row, which is why it
    # only ever hurt -- this falls back to a trained, working mechanism.
    # It also restores the warm-start no-op: an untrained count head peaks at
    # ~1/(K+1) probability, far below this bar, so at step 0 decoding is
    # exactly the first-NULL behaviour of the checkpoint being warm-started.
    count_min_prob: float = 0.5
    # language-ID gate: trust the predicted language as conditioning only above
    # this probability, else the learned "unsure" row. 0.0 = always trust it.
    lang_min_prob: float = 0.0
    combo_min_prob: float = 0.0


@dataclass(frozen=True)
class Config:
    run: RunConfig = field(default_factory=RunConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    infer: InferConfig = field(default_factory=InferConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


_SECTIONS = {f.name: f.type for f in fields(Config)}
_SECTION_CLASSES = {
    "run": RunConfig,
    "data": DataConfig,
    "model": ModelConfig,
    "loss": LossConfig,
    "train": TrainConfig,
    "distributed": DistributedConfig,
    "infer": InferConfig,
}


def _build_section(cls: type, values: dict[str, Any], section: str) -> Any:
    known = {f.name: f for f in fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, val in values.items():
        if key not in known:
            raise KeyError(f"unknown config key [{section}] {key}")
        # TOML arrays arrive as lists; tuple-typed fields want tuples
        if isinstance(val, list):
            val = tuple(val)
        kwargs[key] = val
    return cls(**kwargs)


def config_from_dict(raw: dict[str, Any]) -> Config:
    kwargs: dict[str, Any] = {}
    for section, values in raw.items():
        if section not in _SECTION_CLASSES:
            raise KeyError(f"unknown config section [{section}]")
        if not isinstance(values, dict):
            raise TypeError(f"config section [{section}] must be a table")
        kwargs[section] = _build_section(_SECTION_CLASSES[section], values, section)
    return Config(**kwargs)


def _parse_override_value(text: str) -> Any:
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text  # bare string


def apply_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply --set section.key=value overrides onto the raw TOML dict."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects section.key=value, got {item!r}")
        dotted, value = item.split("=", 1)
        parts = dotted.strip().split(".")
        if len(parts) != 2:
            raise ValueError(f"--set expects section.key=value, got {item!r}")
        section, key = parts
        raw.setdefault(section, {})[key] = _parse_override_value(value.strip())
    return raw


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    if overrides:
        raw = apply_overrides(raw, overrides)
    return config_from_dict(raw)
