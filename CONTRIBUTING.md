# Contributing to ViSeLA

Bug fixes, clearer documentation, new benchmark support, and improvements to training and retrieval are welcome.

## Development Setup

Create the Python 3.10 environment from the Conda specification or `requirements.txt`:

```bash
conda env create -f environment_tbps_py310.yml
conda activate tbps_py310
```

For CPU-only development and unit testing on PyTorch 2.6+ (matching `.github/workflows/ci.yml`), install CPU PyTorch wheels first and exclude the CUDA 11.7 `torch`/`torchvision`/`torchaudio` pins in `requirements.txt`:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
grep -Ev '^(torch|torchaudio|--extra-index-url|#|$)' requirements.txt \
  | sed 's/^opencv-python==/opencv-python-headless==/' \
  | python -m pip install -r /dev/stdin "huggingface-hub>=0.23.0,<1.0"
```

Optional offline code-switching generation (`tools/offline_code_switch.py`) additionally requires `spacy>=3.8,<3.9` and language pipelines (`en_core_web_sm`, `zh_core_web_sm`, `de_core_news_sm`, `fr_core_news_sm`).

## Repository Layout

- `models/` — Vision encoder (`beit2.py`), multilingual text/fusion encoder with `Se-L` Semantic MoE (`xbert.py`), `Vi-A` Semantic Probe (`queries.py`), pretraining (`model_pretrain.py`), and retrieval (`model_retrieval.py`).
- `misc/` — Downstream dataset loaders, multilingual caption preprocessing, and two-stage retrieval evaluation (`cclm_test`, `metric_eval`).
- `dataset/` — Streaming MultiPedes JSONL pretraining dataset (`pretrain_dataset.py`) and tokenizers.
- `config/examples/` — Reference configurations for MultiPedes pretraining and CUHK-PEDES, ICFG-PEDES, UFineBench, and RSTPReid fine-tuning.
- `tools/` — Multilingual retrieval CLI (`demo_retrieval.py`) and offline code-switching generator (`offline_code_switch.py`).
- `examples/demo_gallery/` — Sample CUHK-PEDES(M) pedestrian gallery and multilingual/code-switched query manifest (`gallery.json`, `queries.json`).
- `scripts/` — Annotation converters (`prepare_dataset.py`) and batch code-switching shell wrappers.
- `tests/` — Deterministic CPU unit and smoke tests.

## Compatibility Requirements

1. **Checkpoint compatibility:** Changes to `models/` or `misc/` must preserve parameter key compatibility with the released `v1.0.0` checkpoints (`checkpoint['state_dict']` in fine-tuned `.pth` files and `checkpoint['model']` in pretrained `.th` files).
2. **Single-process & DDP parity:** Loss and evaluation functions (`Refiner`, `XVLMBase`, `cclm_test`) must work both under `torchrun` distributed execution and in single-process CPU/GPU runs without requiring `torch.distributed.init_process_group`.
3. **Config stability:** Keep existing YAML keys in `config/examples/*.yaml` backward-compatible; expose new options with sensible defaults.

## Pre-Submission Verification

Run the CPU test suite and the retrieval pipeline smoke test before opening a pull request:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
PYTHONDONTWRITEBYTECODE=1 python tools/demo_retrieval.py --dry-run --top-k 3
```

Keep temporary outputs, `.pyc` files, and local dataset paths out of your changes.

## License

By submitting a pull request, you agree that your contribution will be licensed under the [MIT License](LICENSE).
