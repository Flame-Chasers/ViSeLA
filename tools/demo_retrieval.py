#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quick multilingual text-to-image person retrieval CLI for ViSeLA.

Supports two execution modes:
1. Real checkpoint inference (`--checkpoint <path>`) over the bundled CUHK-PEDES(M)
   pedestrian gallery (`examples/demo_gallery/`), a custom image directory, explicit image
   paths, or an annotation JSON gallery using ViSeLA's two-stage retrieval pipeline
   (Stage 1 dual-encoder cosine similarity + Stage 2 cross-attention ITM reranking)
   and Vi-A probe attention inspection.
2. Zero-download CPU verification (`--dry-run` / `--smoke-test`) encoding the bundled
   `examples/demo_gallery/` pedestrian photographs and multilingual/code-switched queries
   through a compact randomly initialized CPU model with deterministic UTF-8 token hashing.

Examples:
    # Zero-download CPU pipeline verification over examples/demo_gallery/
    python tools/demo_retrieval.py --dry-run --top-k 3

    # Real checkpoint inference on the bundled CUHK-PEDES(M) sample gallery
    python tools/demo_retrieval.py \
        --checkpoint ckpts/visela_cuhk_pedes_baseline_router.pth \
        --text-encoder FacebookAI/xlm-roberta-base \
        --top-k 3

    # Real checkpoint inference on a custom directory of pedestrian images
    python tools/demo_retrieval.py \
        --checkpoint ckpts/visela_cuhk_pedes_baseline_router.pth \
        --text-encoder FacebookAI/xlm-roberta-base \
        --image-dir /path/to/gallery_images \
        --query "en:A man wearing a blue and white stripe tank top, a pair of green pants and a pair of pink shoes." \
        --query "zh:一个穿着紫色衬衫、黑色鞋子、灰色长裙和右手拿着黑色包的女人。" \
        --top-k 5
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from easydict import EasyDict
import numpy as np
from PIL import Image
import torch

from misc.caption_dataset import build_tokenizer, pre_caption
from misc.utils import parse_config
from misc.data import build_eval_transform
from models.model_retrieval import ViSeLA
from models.xroberta import RobertaConfig
from utils.torch_io import load_torch_checkpoint

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

LANG_TO_ID: Dict[str, int] = {
    "en": 0,
    "zh": 1,
    "ch": 1,
    "de": 2,
    "fr": 3,
    "cs": 0,
}

DEFAULT_GALLERY_DIR = REPO_ROOT / "examples" / "demo_gallery"
DEFAULT_GALLERY_JSON = DEFAULT_GALLERY_DIR / "gallery.json"
DEFAULT_QUERIES_FILE = DEFAULT_GALLERY_DIR / "queries.json"

# Ground-truth CUHK-PEDES(M) multilingual + intra-sentence code-switched queries
# matching the real pedestrian photographs in examples/demo_gallery/
DEFAULT_DEMO_QUERIES: List[Tuple[str, str]] = [
    (
        "en",
        "A man wearing a blue and white stripe tank top, a pair of green pants and a pair of pink shoes.",
    ),
    (
        "zh",
        "一个穿着紫色衬衫、黑色鞋子、灰色长裙和右手拿着黑色包的女人。",
    ),
    (
        "fr",
        "La femme porte un t-shirt teal, des pantalons noirs et des chaussures de tennis bleues. Elle porte des lunettes et transporte un sac à dos rouge.",
    ),
    (
        "de",
        "Eine Frau trägt ein rosa Hemd, ein Paar schwarze Hosen und ein Paar weiße Schuhe.",
    ),
    (
        "cs",
        "A 步行者 with 黑暗 hair is wearing 红色 and 白色 鞋子, a black hooded sweatshirt, and 黑色 pants.",
    ),
]

_FALLBACK_GALLERY_RGB: List[Tuple[str, Tuple[int, int, int]]] = [
    ("fallback://sample_01", (92, 68, 118)),
    ("fallback://sample_02", (58, 116, 94)),
    ("fallback://sample_03", (44, 46, 52)),
    ("fallback://sample_04", (68, 138, 148)),
    ("fallback://sample_05", (168, 92, 108)),
    ("fallback://sample_06", (88, 128, 76)),
]


class DeterministicHashTokenizer:
    """Offline UTF-8 token hasher used exclusively in --dry-run / --smoke-test mode."""

    bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    unk_token_id = 3

    def __init__(self, vocab_size: int = 2048):
        self.vocab_size = vocab_size

    @staticmethod
    def _split_units(text: str) -> List[str]:
        # Split into CJK characters and whitespace/punctuation-delimited words
        return re.findall(r"[\u4e00-\u9fff]|[A-Za-zÀ-ÿ0-9]+(?:[-'][A-Za-zÀ-ÿ0-9]+)*", text)

    def tokenize_with_ids(self, text: str, max_length: int) -> Tuple[List[int], List[int], List[str]]:
        units = self._split_units(text)[: max(1, max_length - 2)]
        ids = [self.bos_token_id]
        tokens = ["<s>"]
        span = self.vocab_size - 4
        for unit in units:
            digest = hashlib.blake2b(unit.lower().encode("utf-8"), digest_size=4).digest()
            tok_id = 4 + (int.from_bytes(digest, "little") % span)
            ids.append(tok_id)
            tokens.append(unit)
        ids.append(self.eos_token_id)
        tokens.append("</s>")

        attn_mask = [1] * len(ids)
        pad_len = max_length - len(ids)
        if pad_len > 0:
            ids.extend([self.pad_token_id] * pad_len)
            attn_mask.extend([0] * pad_len)
            tokens.extend(["<pad>"] * pad_len)
        return ids[:max_length], attn_mask[:max_length], tokens[:max_length]


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str, dry_run: bool) -> torch.device:
    if device_arg == "auto":
        if dry_run:
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dry_run and torch.device(device_arg).type != "cpu":
        raise ValueError("--dry-run requires a CPU device")
    return torch.device(device_arg)



def parse_query_spec(raw: str, default_lang: str = "en") -> Tuple[str, str]:
    text = raw.strip()
    match = re.match(r"^([A-Za-z]{2})\s*:\s*(.*)$", text)
    if match and match.group(1).lower() in LANG_TO_ID:
        return match.group(1).lower(), match.group(2).strip()
    return default_lang, text


def _parse_queries_from_path(qpath: Path) -> List[Tuple[str, str]]:
    parsed: List[Tuple[str, str]] = []
    content = qpath.read_text(encoding="utf-8").strip()
    if qpath.suffix.lower() == ".json":
        items = json.loads(content)
        for entry in items:
            if isinstance(entry, dict):
                lang = str(entry.get("lang", "en")).lower()
                txt = str(entry.get("text", entry.get("caption", ""))).strip()
                if txt:
                    parsed.append((lang if lang in LANG_TO_ID else "en", txt))
            elif isinstance(entry, str) and entry.strip():
                parsed.append(parse_query_spec(entry))
    else:
        for line in content.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                parsed.append(parse_query_spec(stripped))
    return parsed


def load_queries(
    cli_queries: Optional[Sequence[str]] = None,
    queries_file: Optional[str] = None,
) -> List[Tuple[str, str]]:
    parsed: List[Tuple[str, str]] = []

    if queries_file:
        qpath = Path(queries_file)
        if not qpath.is_file():
            raise FileNotFoundError(f"Queries file not found: {queries_file}")
        parsed.extend(_parse_queries_from_path(qpath))

    if cli_queries:
        for raw in cli_queries:
            if raw and raw.strip():
                parsed.append(parse_query_spec(raw))

    explicit = queries_file is not None or cli_queries is not None
    if not parsed and not explicit and DEFAULT_QUERIES_FILE.is_file():
        parsed.extend(_parse_queries_from_path(DEFAULT_QUERIES_FILE))

    if not parsed and not explicit:
        parsed = list(DEFAULT_DEMO_QUERIES)
    if not parsed or any(not text.strip() for _, text in parsed):
        raise ValueError("Queries must contain at least one nonempty caption")

    return parsed


def _format_gallery_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _load_manifest_id_map(directory: Path) -> Dict[str, Any]:
    manifest = directory / "gallery.json"
    if not manifest.is_file():
        return {}
    try:
        anns = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception:
        return {}
    mapping: Dict[str, Any] = {}
    if isinstance(anns, list):
        for ann in anns:
            if isinstance(ann, dict):
                rel = ann.get("file_path") or ann.get("img_path")
                if rel:
                    mapping[Path(rel).name] = ann.get("id")
    return mapping


def load_gallery(
    image_res: int,
    images: Optional[Sequence[str]] = None,
    image_dir: Optional[str] = None,
    gallery_json: Optional[str] = None,
    image_root: Optional[str] = None,
    max_gallery: int = 64,
    dry_run: bool = False,
    default_gallery_dir: Optional[Path] = None,
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    transform = build_eval_transform(image_res)
    records: List[Dict[str, Any]] = []
    tensors: List[torch.Tensor] = []

    if images:
        for idx, p in enumerate(images[:max_gallery]):
            path = Path(p)
            if not path.is_file():
                raise FileNotFoundError(f"Gallery image not found: {p}")
            with Image.open(path) as im:
                tensors.append(transform(im.convert("RGB")))
            records.append({"gallery_index": idx, "person_id": None, "image": _format_gallery_path(path)})

    elif gallery_json:
        gpath = Path(gallery_json)
        if not gpath.is_file():
            raise FileNotFoundError(f"Gallery JSON not found: {gallery_json}")
        root = Path(image_root or image_dir or gpath.parent)
        anns = json.loads(gpath.read_text(encoding="utf-8"))
        for ann in anns:
            if len(records) >= max_gallery:
                break
            rel = ann.get("file_path") or ann.get("img_path")
            if not rel:
                continue
            img_path = Path(rel) if os.path.isabs(rel) else (root / rel)
            if not img_path.is_file():
                raise FileNotFoundError(f"Gallery image referenced by JSON not found: {img_path}")
            with Image.open(img_path) as im:
                tensors.append(transform(im.convert("RGB")))
            records.append(
                {
                    "gallery_index": len(records),
                    "person_id": ann.get("id"),
                    "image": _format_gallery_path(img_path),
                }
            )

    elif image_dir:
        dpath = Path(image_dir)
        if not dpath.is_dir():
            raise FileNotFoundError(f"Gallery directory not found: {image_dir}")
        id_map = _load_manifest_id_map(dpath)
        files = sorted(
            p for p in dpath.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )[:max_gallery]
        if not files:
            raise ValueError(f"No supported image files found in directory: {image_dir}")
        for idx, path in enumerate(files):
            with Image.open(path) as im:
                tensors.append(transform(im.convert("RGB")))
            records.append(
                {
                    "gallery_index": idx,
                    "person_id": id_map.get(path.name),
                    "image": _format_gallery_path(path),
                }
            )

    else:
        bundled_dir = Path(default_gallery_dir) if default_gallery_dir is not None else DEFAULT_GALLERY_DIR
        bundled_json = bundled_dir / "gallery.json"
        if bundled_json.is_file():
            anns = json.loads(bundled_json.read_text(encoding="utf-8"))
            resolved_entries: List[Tuple[Path, Any]] = []
            for ann in anns:
                if len(resolved_entries) >= max_gallery:
                    break
                rel = ann.get("file_path") or ann.get("img_path")
                if not rel:
                    continue
                img_path = Path(rel) if os.path.isabs(rel) else (bundled_dir / rel)
                if img_path.is_file():
                    resolved_entries.append((img_path, ann.get("id")))
            for idx, (img_path, pid) in enumerate(resolved_entries):
                with Image.open(img_path) as im:
                    tensors.append(transform(im.convert("RGB")))
                records.append(
                    {
                        "gallery_index": idx,
                        "person_id": pid,
                        "image": _format_gallery_path(img_path),
                    }
                )

        if not records and bundled_dir.is_dir():
            id_map = _load_manifest_id_map(bundled_dir)
            files = sorted(
                p for p in bundled_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )[:max_gallery]
            for idx, path in enumerate(files):
                with Image.open(path) as im:
                    tensors.append(transform(im.convert("RGB")))
                records.append(
                    {
                        "gallery_index": idx,
                        "person_id": id_map.get(path.name),
                        "image": _format_gallery_path(path),
                    }
                )

        if not records:
            if dry_run:
                for idx, (uri, rgb) in enumerate(_FALLBACK_GALLERY_RGB[:max_gallery]):
                    size = (image_res, image_res) if isinstance(image_res, int) else tuple(reversed(image_res))
                    pil_img = Image.new("RGB", size, color=rgb)
                    tensors.append(transform(pil_img))
                    records.append({"gallery_index": idx, "person_id": 1001 + idx, "image": uri})
            else:
                raise ValueError(
                    "Provide --image-dir, --images, or --gallery-json for checkpoint inference."
                )

    if not records:
        raise ValueError("Gallery must contain at least one image")
    return torch.stack(tensors, dim=0), records


def build_dry_run_model_and_config(seed: int = 42) -> Tuple[ViSeLA, EasyDict, DeterministicHashTokenizer]:
    set_deterministic_seed(seed)
    cfg = EasyDict(
        {
            "experiment": {"input_resolution": [224, 224], "text_length": 48},
            "refiner": {
                "enable": True,
                "enable_sdm": False,
                "num_query": 4,
                "num_hidden_layers": 1,
                "hidden_size": 768,
                "sim_type": "lsp_max",
                "lambda_feat_div": 0.0,
                "lambda_attn_div": 0.0,
                "diversity_mode": "soft",
                "feat_threshold": 0.6,
                "attn_threshold": 0.01,
            },
            "model": {
                "resume": "",
                "embed_dim": 256,
                "temp": 0.07,
                "k_test": 16,
            },
            "itm": {"weight": 4.0, "use_mask": False},
            "mim": {"weight": 0.0, "use_mim": False, "mask_ratio": 0.5},
            "mlm": {"is_mlm": True, "mask_prob": 0.4, "max_masks": 12},
            "sdm": {"use_sdm": False},
            "id": {"use_id": False},
            "expert_blocks": [1],
            "num_of_experts": 4,
            "routing_temp": 1.0,
            "moe_threshold": 0.7,
            "moe_use_soft": True,
            "moe": {
                "type": "semantic",
                "top_k": 2,
                "lang_expert_map": {"en": 0, "zh": 1, "de": 2, "fr": 3},
            },
            "vision_config": str(REPO_ROOT / "config" / "config_beit2_base.json"),
            "use_clip_vit": False,
            "use_beit_v2": True,
            "vision_num_hidden_layers": 2,
            "image_res": 224,
            "patch_size": 16,
            "text_encoder": "dry-run-local",
            "text_num_hidden_layers": 4,
            "text_fusion_start_at": 2,
        }
    )

    text_cfg = RobertaConfig(
        vocab_size=2048,
        hidden_size=768,
        num_hidden_layers=4,
        num_attention_heads=12,
        intermediate_size=1536,
        max_position_embeddings=128,
        type_vocab_size=1,
        pad_token_id=1,
        layer_norm_eps=1e-5,
    )

    model = ViSeLA(config=cfg, config_text=text_cfg)
    model.eval()
    tokenizer = DeterministicHashTokenizer(vocab_size=text_cfg.vocab_size)
    return model, cfg, tokenizer


def load_inference_state_dict(model, state_dict):
    """Require complete retrieval parameters; allow only unused heads and derived buffers."""
    optional_prefixes = ("classifier.", "text_encoder.cls.", "text_encoder.lm_head.")
    optional_suffixes = (".position_ids", ".relative_position_index")

    def optional(key):
        return key.startswith(optional_prefixes) or key.endswith(optional_suffixes)

    expected = model.state_dict()
    missing = [key for key in expected if key not in state_dict and not optional(key)]
    unexpected = [key for key in state_dict if key not in expected and not optional(key)]
    mismatched = [key for key in expected if key in state_dict and not optional(key)
                  and expected[key].shape != state_dict[key].shape]
    core_prefixes = ("vision_encoder.", "text_encoder.", "vision_proj.", "text_proj.", "itm_head.")
    coverage = []
    for prefix in core_prefixes:
        keys = [key for key in expected if key.startswith(prefix) and not optional(key)]
        loaded = sum(key in state_dict and expected[key].shape == state_dict[key].shape for key in keys)
        coverage.append(f"{prefix.rstrip('.')}: {loaded}/{len(keys)}")
    if missing or unexpected or mismatched:
        raise ValueError(
            "Incompatible ViSeLA checkpoint (" + "; ".join(coverage) + "). "
            f"Missing parameters: {missing[:8]}; unexpected parameters: {unexpected[:8]}; "
            f"shape mismatches: {mismatched[:8]}"
        )
    compatible = {key: value for key, value in state_dict.items() if key in expected
                  and expected[key].shape == value.shape}
    result = model.load_state_dict(compatible, strict=False)
    if any(not optional(key) for key in result.missing_keys + result.unexpected_keys):
        raise ValueError(f"Incompatible ViSeLA checkpoint: {result}")
    print("Checkpoint parameter coverage: " + "; ".join(coverage))


def load_checkpoint_model_and_config(
    checkpoint_path: str,
    config_path: Optional[str] = None,
    text_encoder_override: Optional[str] = None,
) -> Tuple[ViSeLA, EasyDict, Any]:
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"ViSeLA checkpoint not found: '{checkpoint_path}'. "
            "Download a v1.0.0 checkpoint from https://github.com/Flame-Chasers/ViSeLA/releases/tag/v1.0.0 "
            "or run with --dry-run to verify the pipeline without weights."
        )

    try:
        checkpoint = load_torch_checkpoint(checkpoint_path, map_location="cpu")
    except Exception as exc:
        raise ValueError(f"Invalid ViSeLA checkpoint {checkpoint_path!r}: {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise ValueError("ViSeLA checkpoint must contain a model state dictionary")
    state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    if not isinstance(state_dict, dict) or not state_dict or not all(
        isinstance(k, str) and torch.is_tensor(v) for k, v in state_dict.items()
    ):
        raise ValueError("ViSeLA checkpoint requires a nonempty tensor state dictionary")
    state_dict = {(key[7:] if key.startswith("module.") else key): value
                  for key, value in state_dict.items()}
    core_prefixes = ("vision_encoder.", "text_encoder.", "vision_proj.", "text_proj.", "itm_head.")
    absent = [prefix for prefix in core_prefixes if not any(key.startswith(prefix) for key in state_dict)]
    if absent:
        raise ValueError(f"Incompatible ViSeLA checkpoint: missing core modules {absent}")

    if config_path:
        cfg = parse_config(config_path)
    elif isinstance(checkpoint, dict) and "config" in checkpoint and isinstance(checkpoint["config"], dict):
        cfg = EasyDict(checkpoint["config"])
    else:
        cfg = parse_config(str(REPO_ROOT / "config" / "examples" / "visela_cuhk_pedes.yaml"))

    if text_encoder_override:
        cfg.text_encoder = text_encoder_override
    elif str(cfg.get("text_encoder", "")).startswith("/path/to/"):
        cfg.text_encoder = "FacebookAI/xlm-roberta-base"

    cfg.setdefault("itm", EasyDict({"weight": 4.0, "use_mask": False}))
    cfg.setdefault("mlm", EasyDict({"is_mlm": True}))
    cfg.setdefault("sdm", EasyDict({"use_sdm": False}))
    cfg.setdefault("id", EasyDict({"use_id": False}))
    cfg.setdefault("mim", EasyDict({"use_mim": False}))
    if not os.path.isfile(str(cfg.get("vision_config", ""))):
        cfg.vision_config = str(REPO_ROOT / "config" / "config_beit2_base.json")

    cfg.id.use_id = False
    model = ViSeLA(config=cfg)

    if not model.use_mlm:
        state_dict = {
            (f"text_encoder.{k[len('text_encoder.bert.'):]}" if k.startswith("text_encoder.bert.") else k): v
            for k, v in state_dict.items()
        }

    load_inference_state_dict(model, state_dict)
    model.eval()
    tokenizer = build_tokenizer(cfg.text_encoder)
    return model, cfg, tokenizer


def encode_queries_tokens(
    queries: Sequence[Tuple[str, str]],
    tokenizer: Any,
    max_length: int,
    dry_run: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[str]]]:
    all_ids: List[List[int]] = []
    all_atts: List[List[int]] = []
    all_lang_ids: List[int] = []
    all_token_strs: List[List[str]] = []

    for lang, raw_text in queries:
        cleaned = pre_caption(raw_text, max_words=max_length)
        lang_id = LANG_TO_ID.get(lang.lower(), 0)
        all_lang_ids.append(lang_id)

        if dry_run:
            ids, atts, tok_strs = tokenizer.tokenize_with_ids(cleaned, max_length=max_length)
            all_ids.append(ids)
            all_atts.append(atts)
            all_token_strs.append(tok_strs)
        else:
            encoded = tokenizer(
                cleaned,
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            ids_row = encoded.input_ids[0].tolist()
            atts_row = encoded.attention_mask[0].tolist()
            tok_strs = [t.lstrip("▁") or t for t in tokenizer.convert_ids_to_tokens(ids_row)]
            all_ids.append(ids_row)
            all_atts.append(atts_row)
            all_token_strs.append(tok_strs)

    return (
        torch.tensor(all_ids, dtype=torch.long),
        torch.tensor(all_atts, dtype=torch.long),
        torch.tensor(all_lang_ids, dtype=torch.long),
        all_token_strs,
    )


def summarize_probe_focus(
    q2tok_attn: torch.Tensor,
    text_atts: torch.Tensor,
    token_strs: Sequence[str],
) -> List[Dict[str, Any]]:
    """Return each Vi-A probe's highest-attended content token."""
    valid_len = int(text_atts.sum().item())
    # Exclude BOS at index 0 and EOS at valid_len - 1 when content tokens exist
    content_start = 1 if valid_len > 2 else 0
    content_end = max(content_start + 1, valid_len - 1) if valid_len > 2 else max(1, valid_len)

    probes: List[Dict[str, Any]] = []
    for q_idx in range(q2tok_attn.size(0)):
        row = q2tok_attn[q_idx, content_start:content_end]
        rel_idx = int(torch.argmax(row).item())
        tok_idx = content_start + rel_idx
        probes.append(
            {
                "probe": f"Q{q_idx + 1}",
                "token": token_strs[tok_idx],
                "weight": round(float(q2tok_attn[q_idx, tok_idx].item()), 4),
            }
        )
    return probes


@torch.no_grad()
def run_retrieval_pipeline(
    model: ViSeLA,
    gallery_images: torch.Tensor,
    gallery_records: Sequence[Dict[str, Any]],
    queries: Sequence[Tuple[str, str]],
    tokenizer: Any,
    max_length: int,
    device: torch.device,
    top_k: int = 3,
    k_rerank: int = 16,
    rerank: bool = True,
    batch_size: int = 16,
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    model = model.to(device)
    model.eval()

    num_gallery = gallery_images.size(0)
    image_feats_list: List[torch.Tensor] = []
    image_embeds_list: List[torch.Tensor] = []

    for start in range(0, num_gallery, batch_size):
        imgs = gallery_images[start : start + batch_size].to(device)
        img_emb, _, _ = model.get_vision_embeds(imgs)
        img_feat = model.get_features(image_embeds=img_emb)
        image_embeds_list.append(img_emb.cpu())
        image_feats_list.append(img_feat.cpu())

    image_embeds_all = torch.cat(image_embeds_list, dim=0)
    image_feats_all = torch.cat(image_feats_list, dim=0)

    text_ids_all, text_atts_all, lang_ids_all, token_strs_all = encode_queries_tokens(
        queries=queries,
        tokenizer=tokenizer,
        max_length=max_length,
        dry_run=dry_run,
    )

    num_queries = len(queries)
    text_feats_list: List[torch.Tensor] = []
    text_embeds_list: List[torch.Tensor] = []
    probe_focus_all: List[List[Dict[str, Any]]] = []

    for start in range(0, num_queries, batch_size):
        end = min(num_queries, start + batch_size)
        t_ids = text_ids_all[start:end].to(device)
        t_atts = text_atts_all[start:end].to(device)
        l_ids = lang_ids_all[start:end].to(device)

        t_emb, _ = model.get_text_embeds(t_ids, t_atts, lang_ids=l_ids)
        t_feat = model.get_features(text_embeds=t_emb)
        text_embeds_list.append(t_emb.cpu())
        text_feats_list.append(t_feat.cpu())

        if not dry_run and getattr(model, "refiner", None) is not None:
            _, q2tok = model.refiner.forward_train(t_emb, attention_mask=t_atts, return_attn=True)
            q2tok_cpu = q2tok.cpu()
            for row_idx in range(end - start):
                probe_focus_all.append(
                    summarize_probe_focus(
                        q2tok_cpu[row_idx],
                        text_atts_all[start + row_idx],
                        token_strs_all[start + row_idx],
                    )
                )
        else:
            for _ in range(end - start):
                probe_focus_all.append([])

    text_embeds_cat = torch.cat(text_embeds_list, dim=0)
    text_feats_cat = torch.cat(text_feats_list, dim=0)

    # Stage 1: dual-encoder cosine similarity
    sims_t2i = text_feats_cat @ image_feats_all.t()

    effective_top_k = max(1, min(top_k, num_gallery))
    effective_rerank = max(effective_top_k, min(k_rerank, num_gallery))
    img_seq_len = image_embeds_all.size(1)

    results: List[Dict[str, Any]] = []
    for q_idx, (lang, query_text) in enumerate(queries):
        if rerank:
            topk_sim, topk_idx = sims_t2i[q_idx].topk(k=effective_rerank)
            itm_scores_chunks: List[torch.Tensor] = []

            for c_start in range(0, effective_rerank, batch_size):
                c_end = min(effective_rerank, c_start + batch_size)
                cand_indices = topk_idx[c_start:c_end]
                cand_img_emb = image_embeds_all[cand_indices].to(device)
                cand_img_att = torch.ones((cand_img_emb.size(0), img_seq_len), dtype=torch.long, device=device)

                rep_t_emb = text_embeds_cat[q_idx].unsqueeze(0).expand(cand_img_emb.size(0), -1, -1).to(device)
                rep_t_att = text_atts_all[q_idx].unsqueeze(0).expand(cand_img_emb.size(0), -1).to(device)

                cross_out = model.get_cross_embeds(
                    cand_img_emb,
                    cand_img_att,
                    text_embeds=rep_t_emb,
                    text_atts=rep_t_att,
                )
                itm_logit = model.itm_head(cross_out[:, 0, :])[:, 1].cpu()
                itm_scores_chunks.append(itm_logit)

            itm_scores = torch.cat(itm_scores_chunks, dim=0)
            order = torch.argsort(itm_scores, descending=True)[:effective_top_k]

            matches = []
            for rank_pos, local_i in enumerate(order.tolist(), start=1):
                gal_i = int(topk_idx[local_i].item())
                rec = gallery_records[gal_i]
                matches.append(
                    {
                        "rank": rank_pos,
                        "gallery_index": gal_i,
                        "person_id": rec["person_id"],
                        "image": rec["image"],
                        "score": round(float(itm_scores[local_i].item()), 4),
                        "cosine_sim": round(float(topk_sim[local_i].item()), 4),
                        "itm_score": round(float(itm_scores[local_i].item()), 4),
                    }
                )
        else:
            topk_sim, topk_idx = sims_t2i[q_idx].topk(k=effective_top_k)
            matches = []
            for rank_pos in range(effective_top_k):
                gal_i = int(topk_idx[rank_pos].item())
                sim_val = float(topk_sim[rank_pos].item())
                rec = gallery_records[gal_i]
                matches.append(
                    {
                        "rank": rank_pos + 1,
                        "gallery_index": gal_i,
                        "person_id": rec["person_id"],
                        "image": rec["image"],
                        "score": round(sim_val, 4),
                        "cosine_sim": round(sim_val, 4),
                        "itm_score": None,
                    }
                )

        results.append(
            {
                "query_index": q_idx,
                "lang": lang.upper(),
                "query": query_text,
                **({"vi_a_probe_attention": probe_focus_all[q_idx]} if not dry_run else {}),
                "matches": matches,
            }
        )

    return results


def format_results_table(
    results: Sequence[Dict[str, Any]],
    mode_label: str,
    device: torch.device,
    gallery_size: int,
    rerank: bool,
) -> str:
    lines = [
        "=" * 88,
        "ViSeLA Multilingual Text-Based Person Retrieval Demo",
        f"Mode: {mode_label} | Device: {device} | Gallery: {gallery_size} images | "
        f"Scoring: {'Stage-1 Cosine + Stage-2 Cross-Modal ITM' if rerank else 'Stage-1 Cosine Only'}",
        "=" * 88,
    ]

    for item in results:
        lines.append("")
        lines.append(f"[{item['lang']}] Query #{item['query_index'] + 1}: {item['query']}")
        if item.get("vi_a_probe_attention"):
            probe_summary = ", ".join(
                f"{p['probe']}->{p['token']} ({p['weight']:.2f})" for p in item["vi_a_probe_attention"]
            )
            lines.append(f"  Vi-A Probe Attention: {probe_summary}")
        if rerank:
            lines.append("  Rank  Score     Cosine    ITM       Gallery Target")
            lines.append("  ----  --------  --------  --------  ------------------------------------------")
            for m in item["matches"]:
                pid_tag = f" (id={m['person_id']})" if m["person_id"] is not None else ""
                lines.append(
                    f"  #{m['rank']:<3d}  {m['score']:>8.4f}  {m['cosine_sim']:>8.4f}  "
                    f"{m['itm_score']:>8.4f}  {m['image']}{pid_tag}"
                )
        else:
            lines.append("  Rank  Cosine    Gallery Target")
            lines.append("  ----  --------  ------------------------------------------")
            for m in item["matches"]:
                pid_tag = f" (id={m['person_id']})" if m["person_id"] is not None else ""
                lines.append(f"  #{m['rank']:<3d}  {m['cosine_sim']:>8.4f}  {m['image']}{pid_tag}")

    lines.append("")
    lines.append("=" * 88)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ViSeLA multilingual text-based person retrieval demo CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="path to a ViSeLA checkpoint (.pth / .th); omit when using --dry-run",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="optional YAML config path (defaults to embedded checkpoint['config'] or visela_cuhk_pedes.yaml)",
    )
    parser.add_argument(
        "--text-encoder",
        type=str,
        default=None,
        help="local xlm-roberta-base directory or Hugging Face ID (e.g. FacebookAI/xlm-roberta-base)",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default=None,
        help="directory of gallery pedestrian images (.jpg/.png/.webp); defaults to examples/demo_gallery/",
    )
    parser.add_argument(
        "--images",
        type=str,
        nargs="+",
        default=None,
        help="explicit gallery image file paths",
    )
    parser.add_argument(
        "--gallery-json",
        type=str,
        default=None,
        help="annotation JSON ([{'id': ..., 'file_path': ...}]) defining the image gallery",
    )
    parser.add_argument(
        "--image-root",
        type=str,
        default=None,
        help="image root directory prepended to file_path entries from --gallery-json",
    )
    parser.add_argument(
        "--max-gallery",
        type=int,
        default=64,
        help="maximum number of gallery images loaded from --image-dir or --gallery-json",
    )
    parser.add_argument(
        "--query",
        action="append",
        default=None,
        help="repeatable query in '<lang>:<text>' format (en/zh/fr/de/cs); defaults to examples/demo_gallery/queries.json",
    )
    parser.add_argument(
        "--queries-file",
        type=str,
        default=None,
        help="UTF-8 .txt or .json file of queries (defaults to examples/demo_gallery/queries.json when --query is omitted)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="number of ranked gallery matches displayed per query",
    )
    parser.add_argument(
        "--k-rerank",
        type=int,
        default=16,
        help="Stage-1 candidate pool size passed to Stage-2 cross-modal ITM reranking",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="rank by Stage-1 dual-encoder cosine similarity without Stage-2 ITM reranking",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="inference batch size for gallery/query encoding and reranking",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="compute device: auto, cpu, cuda, cuda:0",
    )
    parser.add_argument(
        "--dry-run",
        "--smoke-test",
        dest="dry_run",
        action="store_true",
        help="CPU pipeline smoke test (compact randomly initialized model)",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="optional path to save structured retrieval rankings and Vi-A probe attention as JSON",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="deterministic random seed",
    )
    return parser


def validate_gallery_source(args, parser):
    if args.gallery_json and not args.images:
        path = Path(args.gallery_json)
        entries = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not any(
            isinstance(item, dict) and (item.get("file_path") or item.get("img_path")) for item in entries
        ):
            parser.error("Gallery must contain at least one image")
    elif args.image_dir and not args.images:
        directory = Path(args.image_dir)
        if not directory.is_dir() or not any(
            path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS for path in directory.rglob("*")
        ):
            parser.error(f"Gallery directory contains no supported images: {directory}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    for name in ("batch_size", "top_k", "max_gallery"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be >= 1")
    queries = load_queries(cli_queries=args.query, queries_file=args.queries_file)
    validate_gallery_source(args, parser)
    if not args.dry_run and not args.checkpoint:
        parser.error("Pass --checkpoint <path> for trained inference, or --dry-run for zero-download CPU verification.")

    set_deterministic_seed(args.seed)
    device = resolve_device(args.device, dry_run=args.dry_run)

    if args.dry_run:
        model, cfg, tokenizer = build_dry_run_model_and_config(seed=args.seed)
        mode_label = "CPU pipeline smoke test (compact randomly initialized model)"
    else:
        model, cfg, tokenizer = load_checkpoint_model_and_config(
            checkpoint_path=args.checkpoint,
            config_path=args.config,
            text_encoder_override=args.text_encoder,
        )
        mode_label = f"checkpoint ({Path(args.checkpoint).name})"

    exp_cfg = cfg.get("experiment", {})
    input_res = exp_cfg.get("input_resolution", [cfg.get("image_res", 224), cfg.get("image_res", 224)])
    image_res = tuple(map(int, input_res)) if isinstance(input_res, (list, tuple)) else int(input_res)
    max_length = int(exp_cfg.get("text_length", cfg.get("max_tokens", 77)))

    gallery_tensor, gallery_records = load_gallery(
        image_res=image_res,
        images=args.images,
        image_dir=args.image_dir,
        gallery_json=args.gallery_json,
        image_root=args.image_root,
        max_gallery=args.max_gallery,
        dry_run=args.dry_run,
    )
    results = run_retrieval_pipeline(
        model=model,
        gallery_images=gallery_tensor,
        gallery_records=gallery_records,
        queries=queries,
        tokenizer=tokenizer,
        max_length=max_length,
        device=device,
        top_k=args.top_k,
        k_rerank=args.k_rerank,
        rerank=not args.no_rerank,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
    )

    print(
        format_results_table(
            results=results,
            mode_label=mode_label,
            device=device,
            gallery_size=len(gallery_records),
            rerank=not args.no_rerank,
        )
    )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": "dry_run" if args.dry_run else "checkpoint",
            "checkpoint": args.checkpoint,
            "device": str(device),
            "gallery_size": len(gallery_records),
            "rerank": not args.no_rerank,
            "results": results,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON results to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
