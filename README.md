# deepSTRF
*A PyTorch library for fitting sensory neural responses with deep neural network models*

[![Documentation Status](https://readthedocs.org/projects/deepstrf/badge/?version=latest)](https://deepstrf.readthedocs.io/en/latest/)
[![CI](https://github.com/urancon/deepSTRF/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/urancon/deepSTRF/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-green)

**Contact:** Ulysse Rançon — [@urancon](https://github.com/urancon/), ulysse.rancon@uni-goettingen.de

----

## 📣 New: decoding — reconstruct the sound from neural activity

deepSTRF now works in both directions. Besides **encoding** models (sound → neural responses), it ships a **decoding** API (neural responses → sound spectrogram) built on the same datasets, metrics and `Fitter`:

- `AudioDecodingModel`, the base class for any decoder (implement one `decode()` method), with two references: `WienerFilter` (causal linear decoder, closed-form ridge fit) and `MeanTargetBaseline` (a control that ignores the neural input);
- decoding metrics: per-band spectrogram correlation and mel-cepstral distortion;
- `Fitter` detects a decoder and swaps input and target by itself;
- a first decoding dataset, **[Yang 2025](docs/_source/md/README_Yang_2025.md)**: single units in the vocal-motor cortex (AAC) of four budgerigars, recorded while the birds sing, with each bird's own voice picked up by a skull microphone (Yang & Long, *Nature* 2025; data CC BY 4.0).

![Decoded budgerigar warble](https://raw.githubusercontent.com/urancon/deepSTRF/develop/docs/_source/img/decoding_yang2025_reconstructions.png)
*Held-out budgerigar warble (top) reconstructed from the birds' vocal-motor cortex by a Wiener filter (middle) and a small GRU (bottom); one column per bird.*

👉 [Decoding docs](https://deepstrf.readthedocs.io/en/latest/_source/md/decoding.html) · [Tutorial notebook](examples/decoding_tutorial_yang2025.ipynb) ([open in Colab](https://colab.research.google.com/github/urancon/deepSTRF/blob/develop/examples/decoding_tutorial_yang2025.ipynb)) · [Yang 2025 dataset page](https://deepstrf.readthedocs.io/en/latest/_source/md/README_Yang_2025.html)

Available on `develop` (`pip install git+https://github.com/urancon/deepSTRF.git@develop`); it will ship in the next release.

----

## 🧠 Overview

deepSTRF is a community-oriented library for **system identification of sensory neurons** — predicting trial-resolved neural responses (spikes, calcium fluorescence, EEG, intracellular potential, ...) from naturalistic stimuli with PyTorch models. It bundles:

- **Datasets.** A growing zoo of publicly available recordings (auditory cortex, midbrain, songbird auditory pallium, EEG, ...) behind a single `NeuralDataset` API with consistent NaN-sentinel handling for missing trials, optional `download=True` auto-download, and built-in selection / concatenation utilities.
- **Models.** A unified four-slot template (`wav2spec → prefiltering → core → readout`) with reference implementations of widely used encoders (Linear, 2D-CNN, StateNet, DNet, Transformer, NRF) and the **AdapTrans** module of ON/OFF auditory adaptation.
- **Benchmark and pretrained models.** Seven architectures benchmarked on fifteen training sets with one common recipe ([results](https://deepstrf.readthedocs.io/en/latest/_source/md/benchmark.html)); the best models are published on the [Hugging Face Hub](https://huggingface.co/deepSTRF), and the training runs on [Weights & Biases](https://wandb.ai/deepstrf-benchmark/benchmark).
- **Metrics.** NaN-aware Pearson, FVE, Schoppe-normalized correlation, signal/noise power, coherence — all functional and `torch.compile`-friendly.
- **Training utility.** A thin opt-in `Fitter` (~150 lines) for early-stopping + best-checkpoint training, on top of the canonical PyTorch loop.
- **Decoding.** The reverse direction — reconstructing the sound from neural activity — with decoder models, decoding metrics and the same `Fitter` (see [above](#-new-decoding--reconstruct-the-sound-from-neural-activity)).

📖 **Full documentation: [deepstrf.readthedocs.io](https://deepstrf.readthedocs.io/)**

![A published deepSTRF model predicting three ferret A1 neurons on a held-out sound](https://raw.githubusercontent.com/urancon/deepSTRF/develop/docs/_source/img/homepage_illustration.png)

*The published [`deepSTRF/statenet-ns1`](https://huggingface.co/deepSTRF/statenet-ns1) model on a sound it never heard during training: spectrogram (top) and, for three neurons of ferret primary auditory cortex (NS1), the recorded response (grey) and the model's prediction (blue). r: correlation on this sound; the three neurons with the highest r on it are shown.*

----

## ⚡ Installation

deepSTRF requires **Python ≥ 3.10**. Install the latest release from PyPI:

```shell
pip install deepSTRF
```

For a development checkout, install from source instead:

```shell
git clone https://github.com/urancon/deepSTRF
cd deepSTRF
pip install -e ".[dev]"      # or `pip install -e .` for runtime only
```

Optional extras: `[docs]`, `[allen]` (Allen Brain Observatory tooling), `[s4]` (CUDA kernels for S4 layers), `[eeg]` (MNE for `.fif` parsing).

See the [Installation guide](https://deepstrf.readthedocs.io/en/latest/_source/md/README_installation.html) for conda recipes and troubleshooting.

----

## 🚀 Quickstart

Load a published checkpoint, score it on the canonical NS1 ferret-A1 dataset:

```python
from torch.utils.data import DataLoader
from deepSTRF.datasets.audio.ns1 import NS1Dataset
from deepSTRF.models.audio import StateNet
from deepSTRF.metrics import corrcoef, normalized_corrcoef
from deepSTRF.utils.data import neural_collate

# 1) Load a dataset (auto-downloads to a local cache the first time).
ds = NS1Dataset(smooth=True, download=True, dt_ms=5.0)   # as in the model card
loader = DataLoader(ds, batch_size=8, collate_fn=neural_collate)

# 2) Load a pretrained model from the Hugging Face Hub.
model = StateNet.from_pretrained("deepSTRF/statenet-ns1").eval()

# 3) Score it. Each batch is a dict: 'stims', 'responses', 'valid_mask', 'stim_meta'.
#    (This first batch includes training sounds; the model card gives the held-out test score.)
batch     = next(iter(loader))
responses = batch['responses']
pred      = model(batch['stims'])                           # (B, N, R=1, T)
psth      = responses.nanmean(dim=2, keepdim=True)
cc        = corrcoef(pred, psth, reduction='mean')
cc_norm   = normalized_corrcoef(pred, responses, method='schoppe', reduction='mean')
print(f"CCraw = {cc:.3f}   CCnorm = {cc_norm:.3f}")
```

----

## 🤖 Train a model

The opt-in `Fitter` wraps the canonical training loop (loss, early stopping, best-on-validation checkpoint) in a few lines. Continuing from the quickstart above (`ds` is the NS1 dataset):

```python
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from deepSTRF.models.audio import StateNet
from deepSTRF.training import Fitter
from deepSTRF.utils import neural_collate

# NS1 has 20 stimuli: 14 for training, 3 for validation, 3 for test
def loader(stims, shuffle=False):
    return DataLoader(Subset(ds, list(stims)), batch_size=1, shuffle=shuffle,
                      collate_fn=neural_collate)
train_loader, val_loader, test_loader = loader(range(14), True), loader(range(14, 17)), loader(range(17, 20))

model = StateNet(n_frequency_bands=ds.F, out_neurons=ds.n_selected)
fitter = Fitter(
    model, train_loader, val_loader,
    optimizer=AdamW(model.parameters(), lr=1e-3),
    patience=15,              # stop after 15 epochs without a better val_cc_norm
    ckpt_path="best.pt",      # restore the best-on-validation weights at the end
)
history = fitter.fit()
test = fitter.evaluate(test_loader)          # per-neuron 'cc' and 'cc_norm' tensors
print(f"test CCnorm = {test['cc_norm'].nanmean():.3f}")
```

Without `ckpt_path`, the model keeps the weights of the last epoch, up to `patience` epochs past the validation optimum. The loss (`mse_loss` by default), the validation metrics, the device and learning-rate scheduling are all arguments of `Fitter`.

For custom loops (mixed precision, multi-GPU, curricula, ...), the canonical three-line PyTorch loop documented in [`metrics_paradigm.md` §7](https://deepstrf.readthedocs.io/en/latest/_source/md/metrics_paradigm.html) stays a one-liner thanks to the metrics API. See the [Fitter docs](https://deepstrf.readthedocs.io/en/latest/_source/md/fitter.html) for hooks and design rationale.

----

## 📓 Tutorials

Runnable notebooks live under [`examples/`](examples/) — each opens in Colab in one click.

| Notebook | Focus |
|---|---|
| `crcns_aa_tutorial.ipynb` | **Start here.** Load CRCNS AA1 / AA2 zebra finch data end-to-end. |
| `explore_nat4.ipynb` | Inspect NAT4 ferret A1 / PEG recordings. |
| `dataset_concatenation.ipynb` | Mix multiple datasets behind one `DataLoader`. |
| `fit_ns1_statenet.ipynb` | Fit StateNet on NS1 from scratch. |
| `load_pretrained_statenet_ns1.ipynb` | Reuse the published HF Hub checkpoint. |
| `alice_eeg_tutorial.ipynb` | EEG (Brodbeck 2023, "Alice"). |
| `le_2025_baseline.ipynb` | Zebra finch responses to occluded conspecific song. |
| `strf_parameterizations_ns1.ipynb` | Parametric Gaussian-mixture STRFs. |
| `strf_gradmap_aa2.ipynb` | Gradient-attribution receptive fields on AA2. |
| `adaptrans_transformer_aa1.ipynb` | AdapTrans + Transformer on AA1 Field L. |
| `espejo_nat_nrf.ipynb` | Network Receptive Field model on Espejo ferret A1. |
| `decoding_tutorial_yang2025.ipynb` | **Decoding:** reconstruct budgerigar song from vocal-motor cortex (Wiener filter, custom GRU, control). |

----

## 🏁 Benchmark

Seven architectures (Linear, LN, NRF, WingertCNN, Transformer, StateNet, ICNet) trained with one common recipe on fifteen training sets, five seeds each. Scores: median over neurons of the noise-corrected correlation (cc_norm) on held-out test sounds, mean ± SD over seeds. Best model of each dataset below; all architectures, the protocol and every published model are on the [benchmark page](https://deepstrf.readthedocs.io/en/latest/_source/md/benchmark.html), and the training runs on [Weights & Biases](https://wandb.ai/deepstrf-benchmark/benchmark).

| Dataset | Best model | cc_norm | Weights |
|:---|:---|:---:|:---|
| AA1 | StateNet | 0.764 ± 0.008 | [deepSTRF/statenet-aa2](https://huggingface.co/deepSTRF/statenet-aa2) |
| AA2 | StateNet | 0.749 ± 0.004 | [deepSTRF/statenet-aa2](https://huggingface.co/deepSTRF/statenet-aa2) |
| AA4 | StateNet | 0.833 ± 0.003 | [deepSTRF/statenet-aa4](https://huggingface.co/deepSTRF/statenet-aa4) |
| Le 2025 | StateNet | 0.561 ± 0.017 | [deepSTRF/statenet-le](https://huggingface.co/deepSTRF/statenet-le) |
| NS1 | StateNet | 0.817 ± 0.007 | [deepSTRF/statenet-ns1](https://huggingface.co/deepSTRF/statenet-ns1) |
| NAT4 | ICNet | 0.659 ± 0.002 | [deepSTRF/icnet-nat4](https://huggingface.co/deepSTRF/icnet-nat4) |
| Espejo 2019 | StateNet | 0.624 ± 0.005 | [deepSTRF/statenet-espejo](https://huggingface.co/deepSTRF/statenet-espejo) |
| Wingert 2026 | ICNet | 0.582 ± 0.002 | [deepSTRF/icnet-wingert](https://huggingface.co/deepSTRF/icnet-wingert) |
| Downer 2025 | ICNet | 0.675 ± 0.005 | [deepSTRF/icnet-downer](https://huggingface.co/deepSTRF/icnet-downer) |
| AC1 Wehr | StateNet | 0.404 ± 0.018 | [deepSTRF/statenet-ac1-wehr](https://huggingface.co/deepSTRF/statenet-ac1-wehr) |
| AC1 Asari A1 | WingertCNN | 0.349 ± 0.035 | [deepSTRF/wingertcnn-ac1-asari-a1](https://huggingface.co/deepSTRF/wingertcnn-ac1-asari-a1) |
| AC1 Asari MGB | StateNet | 0.453 ± 0.035 | [deepSTRF/statenet-ac1-asari-mgb](https://huggingface.co/deepSTRF/statenet-ac1-asari-mgb) |
| Gosselin ephys | ICNet | 0.812 ± 0.002 | [deepSTRF/icnet-gosselin-ephys](https://huggingface.co/deepSTRF/icnet-gosselin-ephys) |
| Gosselin 2p | Transformer | 0.645 ± 0.016 | [deepSTRF/transformer-gosselin-2p](https://huggingface.co/deepSTRF/transformer-gosselin-2p) |
| Bagur ephys | ICNet | 0.803 ± 0.008 | [deepSTRF/icnet-bagur-ephys](https://huggingface.co/deepSTRF/icnet-bagur-ephys) |
| Bagur 2p | Transformer | 0.642 ± 0.005 | [deepSTRF/transformer-bagur-2p](https://huggingface.co/deepSTRF/transformer-bagur-2p) |

AA1 is scored on the AA1 neurons of the AA2 models. Want to claim the podium? Open a PR with a ready-to-deploy PyTorch class so others can reproduce.

----

## 📚 Datasets included

> **CRCNS downloads moved (June 2026).** CRCNS.org now hosts its data on AWS and has retired the NERSC download portal. deepSTRF 0.1.1 and later download from `download.crcns.org`; with 0.1.0, `download=True` fails for the CRCNS datasets, so upgrade (`pip install -U deepSTRF`). CRCNS datasets need a free [CRCNS account](https://crcns.org/register): set `CRCNS_USERNAME` / `CRCNS_PASSWORD`, or pass `username=` / `password=`.

deepSTRF wraps publicly available recordings — please cite the original authors when you use them. See each dataset page on the [docs](https://deepstrf.readthedocs.io/) for details and download instructions.

- **Auditory:** [NS1](docs/_source/md/README_NS1.md), [NAT4](docs/_source/md/README_NAT4.md), [CRCNS AA1](docs/_source/md/README_CRCNS_AA1.md), [CRCNS AA2](docs/_source/md/README_CRCNS_AA2.md), [CRCNS AA4](docs/_source/md/README_CRCNS_AA4.md), [CRCNS AA5](docs/_source/md/README_CRCNS_AA5.md), [CRCNS AC1 (Wehr + Asari)](docs/_source/md/README_CRCNS_AC1.md), [Espejo 2019](docs/_source/md/README_Espejo.md), [Alice EEG (Brodbeck 2023)](docs/_source/md/README_Alice_EEG.md), [Le 2025](docs/_source/md/README_Le_2025.md), [Wingert 2026](docs/_source/md/README_Wingert2026.md), [Downer 2025](docs/_source/md/README_Downer2025.md), [Gosselin 2025](docs/_source/md/README_Gosselin_2025.md), [Bagur 2025](docs/_source/md/README_Bagur_2025.md).
- **Decoding:** [Yang 2025](docs/_source/md/README_Yang_2025.md) (budgerigar vocal-motor cortex and the bird's own voice).
- **Visual:** under construction — see [Status](#-status--audio-first) below.

----

## 🚧 Status — audio-first

The first release of deepSTRF focuses on **auditory** datasets and models. A working video API is on the roadmap but is not yet shipped on `develop` — the `deepSTRF.datasets.video` and `deepSTRF.models.video` namespaces currently expose only their base classes (`VideoNeuralDataset`, `VideoEncodingModel`). Earlier draft loaders (Allen Ophys / Ecephys, CRCNS PVC1 / PVC11 / MT1 / MT2 / VIM2, MICrONS, UW Neural Data Challenge) live on the [`archive/video-api-v0`](https://github.com/urancon/deepSTRF/tree/archive/video-api-v0) branch and will be revived once rewritten against the modernized base class.

----

## 💡 Contributing

Pull requests are welcome — most useful drops are new datasets, new model backbones, and pretrained checkpoints. Please open an issue first so we can scope it together (most importantly to confirm the dataset's license allows redistribution).

----

## 📖 Citation

If deepSTRF is useful for your work, please cite the relevant paper:

```bibtex
@article{rancon2024pcb,
    title   = {A general model unifying the adaptive, transient and sustained properties of ON and OFF auditory neural responses},
    author  = {Rançon, Ulysse and Masquelier, Timothée and Cottereau, Benoit R.},
    journal = {PLOS Computational Biology},
    year    = {2024},
    volume  = {20},
    number  = {8},
    pages   = {1--32},
    doi     = {10.1371/journal.pcbi.1012288},
}

@article{rancon2025commbio,
    title   = {Temporal recurrence as a general mechanism to explain neural responses in the auditory system},
    author  = {Rançon, Ulysse and Masquelier, Timothée and Cottereau, Benoit R.},
    journal = {Communications Biology},
    year    = {2025},
    volume  = {8},
    number  = {1},
    pages   = {1456},
    doi     = {10.1038/s42003-025-08858-3},
}
```

A running list of papers that build on deepSTRF lives on the [Publications](https://deepstrf.readthedocs.io/en/latest/_source/md/README_publications.html) docs page. PRs welcome to add yours.
