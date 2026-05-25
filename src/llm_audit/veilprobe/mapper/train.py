from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from inspect import signature
from typing import Any, Optional

from datasets import Dataset

from .dataset import pairs_to_hf_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


@dataclass
class MapperTrainConfig:
    """Mapper training config.

    Two supported modes:
    - arch='t5': standard AutoModelForSeq2SeqLM (legacy / quick baseline)
    - arch='bert2bert_scratch': VeilProbe paper baseline (BERT2BERT from scratch)
    """
    # mode
    arch: str = "t5"  # "t5" or "bert2bert_scratch"

    # tokenizer/model identifiers (used by both modes)
    base_model: str = "t5-small"  # used when arch='t5'
    tokenizer_name: str = "bert-base-uncased"  # used when arch='bert2bert_scratch'

    # seq lengths
    max_src_len: int = 256
    max_tgt_len: int = 256

    # how many suffixes per text are used to train mapper (paper uses 3)
    max_suffixes: int = 3

    # optimization
    train_batch_size: int = 8
    eval_batch_size: int = 8
    lr: float = 3e-4
    num_train_epochs: int = 2
    weight_decay: float = 0.0
    fp16: bool = False
    seed: int = 42

    # used elsewhere in pipeline
    encode_batch_size: int = 16

    # scratch BERT2BERT hyperparams (paper baseline)
    hidden_size: int = 512
    num_hidden_layers: int = 6
    num_attention_heads: int = 8
    intermediate_size: int = 2048
    max_position_embeddings: int = 512

    # eval policy
    eval_on_train: bool = True  # paper baseline evaluates on the same dataset

    def __post_init__(self):
        # defensive type coercion (YAML may parse numbers as strings)
        self.arch = str(self.arch)
        self.base_model = str(self.base_model)
        self.tokenizer_name = str(self.tokenizer_name)
        self.max_src_len = int(self.max_src_len)
        self.max_tgt_len = int(self.max_tgt_len)
        self.max_suffixes = int(self.max_suffixes)
        self.train_batch_size = int(self.train_batch_size)
        self.eval_batch_size = int(self.eval_batch_size)
        self.encode_batch_size = int(self.encode_batch_size)
        self.lr = float(self.lr)
        self.num_train_epochs = int(self.num_train_epochs)
        self.weight_decay = float(self.weight_decay)
        self.fp16 = bool(self.fp16)
        self.seed = int(self.seed)

        self.hidden_size = int(self.hidden_size)
        self.num_hidden_layers = int(self.num_hidden_layers)
        self.num_attention_heads = int(self.num_attention_heads)
        self.intermediate_size = int(self.intermediate_size)
        self.max_position_embeddings = int(self.max_position_embeddings)

        self.eval_on_train = bool(self.eval_on_train)


def _as_text(x: Any) -> str:
    """Ensure mapper fields are scalar strings."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            return ""
        return str(x[0])
    return str(x)


def _tokenize(ds: Dataset, tok, max_src: int, max_tgt: int) -> Dataset:
    """Tokenize seq2seq mapping dataset."""
    def f(ex):
        src = _as_text(ex.get("src"))
        tgt = _as_text(ex.get("tgt"))

        model_inputs = tok(
            src,
            max_length=max_src,
            truncation=True,
        )
        labels = tok(
            text_target=tgt,
            max_length=max_tgt,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return ds.map(f, batched=False, remove_columns=ds.column_names)


def _make_training_args(outdir: Path, cfg: MapperTrainConfig) -> Seq2SeqTrainingArguments:
    """Transformers API compatibility across versions."""
    kwargs = dict(
        output_dir=str(outdir),
        per_device_train_batch_size=cfg.train_batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        learning_rate=cfg.lr,
        num_train_epochs=cfg.num_train_epochs,
        weight_decay=cfg.weight_decay,
        fp16=cfg.fp16,
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        report_to=[],
        seed=cfg.seed,
        predict_with_generate=False,
        remove_unused_columns=True,
    )

    sig = signature(Seq2SeqTrainingArguments.__init__)
    if "eval_strategy" in sig.parameters:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    return Seq2SeqTrainingArguments(**kwargs)


def _build_bert2bert_scratch(tok, cfg: MapperTrainConfig):
    """VeilProbe paper baseline mapper: BERT2BERT from scratch."""
    from transformers import BertConfig, EncoderDecoderModel, AutoModel, AutoModelForCausalLM

    enc_cfg = BertConfig(
        vocab_size=int(getattr(tok, "vocab_size", 30522)),
        hidden_size=int(cfg.hidden_size),
        num_hidden_layers=int(cfg.num_hidden_layers),
        num_attention_heads=int(cfg.num_attention_heads),
        intermediate_size=int(cfg.intermediate_size),
        max_position_embeddings=int(cfg.max_position_embeddings),
    )
    dec_cfg = BertConfig(
        vocab_size=int(getattr(tok, "vocab_size", 30522)),
        hidden_size=int(cfg.hidden_size),
        num_hidden_layers=int(cfg.num_hidden_layers),
        num_attention_heads=int(cfg.num_attention_heads),
        intermediate_size=int(cfg.intermediate_size),
        max_position_embeddings=int(cfg.max_position_embeddings),
        is_decoder=True,
        add_cross_attention=True,
    )

    encoder = AutoModel.from_config(enc_cfg)
    decoder = AutoModelForCausalLM.from_config(dec_cfg)
    model = EncoderDecoderModel(encoder=encoder, decoder=decoder)

    # Required special tokens for encoder-decoder generation/training.
    model.config.decoder_start_token_id = tok.cls_token_id
    model.config.pad_token_id = tok.pad_token_id
    model.config.eos_token_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    model.config.vocab_size = model.config.encoder.vocab_size
    return model


def _train_mapper_on_dataset(ds: Dataset, outdir: Path, cfg: MapperTrainConfig) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    arch = str(cfg.arch).lower().strip()

    if arch in {"bert2bert_scratch", "bert2bert"}:
        tok = AutoTokenizer.from_pretrained(cfg.tokenizer_name)
        model = _build_bert2bert_scratch(tok, cfg)
    else:
        tok = AutoTokenizer.from_pretrained(cfg.base_model)
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg.base_model)

    ds_tok = _tokenize(ds, tok, cfg.max_src_len, cfg.max_tgt_len)

    if bool(cfg.eval_on_train):
        ds_train = ds_tok
        ds_eval = ds_tok
    else:
        n = len(ds_tok)
        n_eval = max(1, int(0.05 * n))
        ds_train = ds_tok.select(range(0, max(1, n - n_eval)))
        ds_eval = ds_tok.select(range(max(0, n - n_eval), n))

    args = _make_training_args(outdir, cfg)

    collator = DataCollatorForSeq2Seq(tok, model=model)
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_eval,
        tokenizer=tok,
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model(str(outdir))
    tok.save_pretrained(str(outdir))


def train_mapper(
    pairs_original_or_ds: Any,
    pairs_perturbed_or_outdir: Any,
    outdir_or_cfg: Any,
    cfg: Optional[MapperTrainConfig] = None,
    *,
    force: bool = False,
) -> None:
    """Train VeilProbe seq2seq mapper(s).

    This function supports two calling conventions:

    1) Old (dataset-based):
        train_mapper(ds: Dataset, outdir: Path, cfg: MapperTrainConfig)

    2) Paper-aligned (pairs-based):
        train_mapper(pairs_original_jsonl: Path, pairs_perturbed_jsonl: Path, outdir: Path, cfg: MapperTrainConfig)

       In (2), we train **one** mapper (paper-aligned) and write it under:
         - <outdir>/original

       The perturbed pairs are *not* used for training; they are only used at inference time with the same mapper.
    """
    # Convention (1)
    if isinstance(pairs_original_or_ds, Dataset):
        ds = pairs_original_or_ds
        outdir = Path(pairs_perturbed_or_outdir)
        cfg_ds = outdir_or_cfg if isinstance(outdir_or_cfg, MapperTrainConfig) else cfg
        if cfg_ds is None:
            raise ValueError("MapperTrainConfig is required")
        return _train_mapper_on_dataset(ds, outdir, cfg_ds)

    # Convention (2)
    pairs_original_jsonl = Path(pairs_original_or_ds)
    _pairs_perturbed_jsonl = Path(pairs_perturbed_or_outdir)  # unused by design (paper-aligned)
    outdir = Path(outdir_or_cfg)
    if cfg is None:
        raise ValueError("MapperTrainConfig is required")

    orig_dir = outdir / "original"

    def _is_trained(d: Path) -> bool:
        return any(
            (d / fn).exists()
            for fn in [
                "config.json",
                "pytorch_model.bin",
                "model.safetensors",
                "trainer_state.json",
            ]
        )

    if force and orig_dir.exists():
        shutil.rmtree(orig_dir)

    if not _is_trained(orig_dir):
        ds_o = pairs_to_hf_dataset(
            pairs_original_jsonl,
            src_field="text",
            tgt_field="suffixes",
            max_suffixes=getattr(cfg, "max_suffixes", None),
        )
        _train_mapper_on_dataset(ds_o, orig_dir, cfg)
