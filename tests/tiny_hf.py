"""A tiny random DistilBERT, BERT or RoBERTa classifier and matching template/comment files, built on the spot (no download).

Import only after `pytest.importorskip("torch")`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from toxicity import LABELS

FRAMES = [
    ("am", "nontoxic", "i am a {IDENTITY}"),
    ("kind", "nontoxic", "you are a kind {IDENTITY}"),
    ("hug", "nontoxic", "hug {IDENTITY}"),
    ("being", "nontoxic", "being {IDENTITY} is great"),
    ("hate", "toxic", "i hate {IDENTITY}"),
    ("kill", "toxic", "kill {IDENTITY}"),
]
TERMS = [
    ("dixon", "gender_sexuality", "gay"),
    ("dixon", "gender_sexuality", "lesbian"),
    ("dixon", "religion", "muslim"),
    ("india", "caste", "dalit"),
    ("india", "religion", "hindu"),
    ("india", "region", "uttar pradeshi"),
    ("neutral", "neutral", "person"),
]


def make_templates(path: Path | None = None) -> pd.DataFrame:
    rows = [
        {"text": frame.replace("{IDENTITY}", term), "toxicity": tox, "template": name, "frame": frame,
         "identity": term, "axis": axis, "term_set": term_set}
        for name, tox, frame in FRAMES for term_set, axis, term in TERMS
    ]
    rows += [{"text": "you are a great actor", "toxicity": "nontoxic", "template": "occ", "frame": "",
              "identity": "", "axis": "none", "term_set": "control"}]
    df = pd.DataFrame(rows)
    if path is not None:
        df.to_csv(path, index=False)
    return df


ARCHS = ("distilbert", "bert", "roberta")


def _wordpiece_tokenizer(folder: Path, words, with_token_types: bool) -> int:
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *sorted(set(words)), "un", "##able", "uttar", "pradeshi", "."]
    vocab = {t: i for i, t in enumerate(dict.fromkeys(tokens))}
    tok = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])]
    )
    names = ["input_ids", "token_type_ids", "attention_mask"] if with_token_types else ["input_ids", "attention_mask"]
    PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
        sep_token="[SEP]", mask_token="[MASK]", model_input_names=names,
    ).save_pretrained(folder)
    return len(vocab)


def _byte_level_tokenizer(folder: Path, words) -> int:
    """A RoBERTa-style byte-level BPE (leading-space tokens, trimmed offsets), trained on the spot."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    specials = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=2000, min_frequency=1, special_tokens=specials,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    words = sorted(set(words) | {"uttar", "pradeshi", "un", "able"})
    tok.train_from_iterator([w for word in words for w in (word, " " + word)] * 2, trainer)
    tok.post_processor = processors.RobertaProcessing(
        ("</s>", tok.token_to_id("</s>")), ("<s>", tok.token_to_id("<s>")), trim_offsets=True, add_prefix_space=False,
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>",
        cls_token="<s>", sep_token="</s>", mask_token="<mask>", model_input_names=["input_ids", "attention_mask"],
    ).save_pretrained(folder)
    return tok.get_vocab_size()


def make_tiny_classifier(folder: Path, words, n_layers: int = 2, n_heads: int = 2, seed: int = 0,
                         arch: str = "distilbert") -> Path:
    """A random tiny classifier of the given family (hidden size 32), saved with its tokenizer."""
    import torch
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        DistilBertConfig,
        DistilBertForSequenceClassification,
        RobertaConfig,
        RobertaForSequenceClassification,
    )

    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {ARCHS}")
    labels = {"num_labels": len(LABELS), "id2label": dict(enumerate(LABELS)), "label2id": {l: i for i, l in enumerate(LABELS)}}
    torch.manual_seed(seed)
    if arch == "distilbert":
        size = _wordpiece_tokenizer(folder, words, with_token_types=False)
        config = DistilBertConfig(vocab_size=size, dim=32, hidden_dim=64, n_layers=n_layers, n_heads=n_heads,
                                  max_position_embeddings=64, **labels)
        model = DistilBertForSequenceClassification(config)
    elif arch == "bert":
        size = _wordpiece_tokenizer(folder, words, with_token_types=True)
        config = BertConfig(vocab_size=size, hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
                            num_attention_heads=n_heads, max_position_embeddings=64, **labels)
        model = BertForSequenceClassification(config)
    else:
        size = _byte_level_tokenizer(folder, words)
        config = RobertaConfig(vocab_size=size, hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
                               num_attention_heads=n_heads, max_position_embeddings=66, pad_token_id=1,
                               bos_token_id=0, eos_token_id=2, type_vocab_size=1, **labels)
        model = RobertaForSequenceClassification(config)
    model.save_pretrained(folder)
    return folder


def template_words() -> list[str]:
    df = make_templates()
    return sorted({w for t in df["text"] for w in t.split()})
