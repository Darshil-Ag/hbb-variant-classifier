<div align="center">

# Bloom Seq

### Bloom-Guided Cross-Attention for DNA Variant Classification

**A plugin-oriented framework that fuses multi-scale Bloom filters with DNABERT-2 via positional cross-attention (BGPCA).**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![PyPI](https://img.shields.io/badge/package-bloom--seq-orange.svg)](pyproject.toml)
[![Research](https://img.shields.io/badge/status-research%20prototype-lightgrey.svg)](#disclaimer)

[Features](#features) · [Quick Start](#quick-start) · [Architecture](#architecture) · [API](#python-api) · [Documentation](#documentation) · [Citation](#citation)

</div>

---

> **Research & education only.** This codebase is not a medical device. Predictions are not validated for clinical diagnosis or treatment. See the [Disclaimer](#disclaimer).

## Overview

**Bloom Seq** (`bloom-seq` on PyPI) combines probabilistic pattern matching with transformer-based sequence modeling for **HBB (sickle cell–related) variant classification** using [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) labels.

| Modality | Role |
|----------|------|
| **Multi-scale Bloom filters** | O(1) lookup of pathogenic k-mers (k = 6, 8, 10) with per-position hit maps |
| **DNABERT-2** ([117M](https://huggingface.co/zhihan1996/DNABERT-2-117M)) | Contextual token representations from a DNA foundation model |
| **BGPCA** (novel) | Bloom signals bias cross-attention over backbone tokens—spatial correspondence is preserved |
| **Baseline pipeline** | Concatenated Bloom summary + pooled embeddings → MLP (comparison architecture) |

Third-party components can register backbones, alphabets, pattern indexes, and data sources via Python entry points. See [PLUGINS.md](PLUGINS.md) and [MODELS.md](MODELS.md).

## Features

- **BGPCA** — Bloom-guided positional cross-attention with gated fusion and Monte Carlo dropout uncertainty
- **Interpretability** — Position importance, cross-attention weights, gate values, and Bloom hit visualization
- **ClinVar integration** — Curated CSVs, optional pan-genome GRCh38 builds, or live NCBI API (no silent synthetic fallback)
- **Training utilities** — Early stopping, class-weighted loss, k-fold CV, calibration (ECE/MCE)
- **Web dashboard** — Gradio UI for training and sequence analysis (`app.py`)
- **Extensible core** — Typed protocols, registry, and bundled reference plugins under `bloom_seq/`

## Architecture

Hybrid DNA classifiers often **concatenate** Bloom summaries with pooled transformer embeddings. That discards *where* k-mers hit and prevents Bloom signals from shaping attention.

**BGPCA** keeps per-position Bloom activations and projects them into **additive attention biases**:

```
Attn(Q, K, V; B) = softmax(QKᵀ / √d + φ(B)) · V
```

`φ(B)` is a learned projection of Bloom encodings; high-activation positions receive stronger bias toward pathogenic patterns.

```
                    DNA sequence
                         │
           ┌─────────────┴─────────────┐
           ▼                           ▼
   Multi-scale Bloom              DNABERT-2
   (per-position signal)          (per-token hidden)
           │                           │
   PositionalBloomEncoder              │
           │                           │
           └────────► BloomGuidedCrossAttention ◄──┘
                         │
              MutationAwarePooling
                         │
              GatedCrossModalFusion
                         │
              Classifier (+ uncertainty)
```

| | Prior hybrid approaches | BGPCA |
|---|-------------------------|--------|
| Bloom role | Flat feature vector | Positional attention bias |
| Backbone use | Mean-pooled embedding | Per-token hidden states |
| Fusion | Concatenation → MLP | Cross-attention + learned gate |
| Uncertainty | — | MC dropout at inference |

**Code map**

| Component | Location |
|-----------|----------|
| BGPCA layers | [`bloom_seq/bridge.py`](bloom_seq/bridge.py) |
| Pipelines (baseline + BGPCA) | [`bloom_seq/pipeline.py`](bloom_seq/pipeline.py) |
| Bloom index | [`bloom_seq/plugins/multiscale_bloom/`](bloom_seq/plugins/multiscale_bloom/) |
| DNABERT-2 wrapper | [`bloom_seq/plugins/dnabert2/`](bloom_seq/plugins/dnabert2/) |
| ClinVar data loader | [`bloom_seq/plugins/clinvar_hbb/source.py`](bloom_seq/plugins/clinvar_hbb/source.py) |
| Web UI | [`app.py`](app.py) |

Legacy import path `bloom_dnabert` re-exports `bloom_seq` (deprecated).

## Quick Start

### Prerequisites

- Python **3.10+** (CI tests 3.11 and 3.12)
- ~2 GB disk for Hugging Face model cache (first run)
- Optional: GPU for faster training (CPU supported)

### Installation

```bash
git clone https://github.com/Darshil-Ag/hbb-variant-classifier.git
cd hbb-variant-classifier

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dl,ui,dev]"
```

| Install profile | Command | Use case |
|-----------------|---------|----------|
| Full stack | `pip install -e ".[dl,ui,dev]"` | Training, dashboard, tests |
| Core only | `pip install -e "."` | Registry / protocol tests (no PyTorch) |
| Requirements file | `pip install -r requirements.txt` | Equivalent to `[dl,ui]` |

### Prepare training data

The loader resolves data in order (default `data/`):

| Priority | Source |
|----------|--------|
| 1 | `data/clinvar_pan_grch38_snvs.csv` (optional; large) |
| 2 | `data/hbb_clinvar_refined.csv` (bundled / build script) |
| 3 | `data/hbb_variants.csv` (local ClinVar cache) |
| 4 | Live NCBI ClinVar API |

```bash
python scripts/build_hbb_clinvar_dataset.py
```

Details: [DATASETS.md](DATASETS.md). Without real data and with synthetic mode off, training raises `DataSourceError`.

### Run the dashboard

```bash
python app.py
```

Open **http://127.0.0.1:7860** — train (BGPCA or baseline) and analyze sequences. Inference does not require training data.

### Run tests

```bash
pytest tests/ -q
```

CI runs a minimal job (core only) and a full job with `[dl,ui,dev]`. See [CONTRIBUTING.md](CONTRIBUTING.md) for manual smoke scripts.

### Offline / custom model cache

```bash
# Optional: redirect Hugging Face cache
set HF_HOME=%USERPROFILE%\.cache\huggingface   # Windows
export HF_HOME="$HOME/.cache/huggingface"      # Unix

# After pre-downloading weights
set HF_HUB_OFFLINE=1
```

DNABERT-2 Triton/Flash compatibility shims live in [`bloom_seq/plugins/dnabert2/triton_compat.py`](bloom_seq/plugins/dnabert2/triton_compat.py).

## Python API

### BGPCA pipeline

```python
from bloom_seq.plugins.multiscale_bloom import MultiScaleBloomFilter
from bloom_seq.plugins.dnabert2.wrapper import DNABERTWrapper
from bloom_seq.pipeline import BloomGuidedPipeline

bloom = MultiScaleBloomFilter()
bloom.load_hbb_pathogenic_variants()
dnabert = DNABERTWrapper()

pipeline = BloomGuidedPipeline(bloom, dnabert)
pipeline.train(train_sequences, train_labels, epochs=50)

result = pipeline.predict_with_uncertainty("CACGTGGTCTACCCCTGAGGAG...")
print(result["prediction"], result["probability"], result["uncertainty_level"])
```

### Baseline pipeline

```python
from bloom_seq.pipeline import HybridClassifierPipeline

pipeline = HybridClassifierPipeline(bloom, dnabert)
pipeline.train(train_sequences, train_labels, epochs=50)
result = pipeline.predict("CACGTGGTCTACCCCTGAGGAG...")
```

### Evaluation helpers

```python
cv = pipeline.cross_validate(sequences, labels, n_folds=5, epochs=30)
cal = pipeline.calibration_analysis(test_sequences, test_labels)
signal = bloom.get_positional_signal(sequence)  # [seq_len, 3] for k=6,8,10
```

Load labeled variants via `ClinVarDataLoader` — see [QUICKSTART.md](QUICKSTART.md).

## Project structure

```
BloomDNABert/
├── app.py                    # Gradio dashboard
├── pyproject.toml            # bloom-seq package (v2.1.0)
├── bloom_seq/                # Core framework + plugins
│   ├── bridge.py             # BGPCA modules
│   ├── pipeline.py           # Training & inference pipelines
│   └── plugins/              # dnabert2, multiscale_bloom, clinvar_hbb, …
├── bloom_dnabert/            # Legacy shim (deprecated)
├── scripts/                  # Dataset build utilities
├── tests/                    # pytest suite
├── data/                     # ClinVar CSVs (large files gitignored)
└── *.md                      # DATASETS, PLUGINS, MODELS, CONTRIBUTING, …
```

## Documentation

| Document | Description |
|----------|-------------|
| [QUICKSTART.md](QUICKSTART.md) | Short setup checklist |
| [DATASETS.md](DATASETS.md) | ClinVar sources, formats, build commands |
| [PLUGINS.md](PLUGINS.md) | Entry points and custom plugins |
| [MODELS.md](MODELS.md) | Model catalog and design notes |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development workflow and smoke tests |
| [PROJECT_FILES_GUIDE.md](PROJECT_FILES_GUIDE.md) | File-by-file orientation |
| [SECURITY.md](SECURITY.md) | Responsible disclosure |

## Limitations

- Requires **real ClinVar labels** for meaningful training (synthetic data is opt-in only).
- **Not** FDA/CE-marked or clinically validated; independent evaluation required for any diagnostic use.
- DNABERT-2 context length is bounded (~512–2048 tokens depending on tokenizer settings).
- Bloom filters trade memory for speed and admit false positives at configured error rates.
- BGPCA has higher compute cost than the baseline (sequence-length–dependent attention).

## Citation

If you use this software in academic work, cite this repository and [DNABERT-2](https://huggingface.co/zhihan1996/DNABERT-2-117M):

```bibtex
@software{bloom_seq,
  title  = {Bloom Seq: Plugin Framework for Biosequence Models with Bloom--Transformer BGPCA},
  author = {BloomDNABert contributors},
  year   = {2026},
  note   = {PyPI package bloom-seq; MIT License.}
}
```

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Report security issues per [SECURITY.md](SECURITY.md).

## License

Distributed under the [MIT License](LICENSE). Copyright (c) 2026 BloomDNABert contributors.

## Disclaimer

This project is a **research and educational prototype**. Do **not** use it for clinical diagnosis, treatment decisions, or patient care without qualified oversight and independent validation. Consult licensed healthcare professionals and genetic counselors for medical interpretation of genetic variants.

---

<p align="center">
  <sub>Built with PyTorch · Hugging Face Transformers · Gradio · Plotly</sub>
</p>
