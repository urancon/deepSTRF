# Benchmark

The deepSTRF benchmark trains the same seven architectures on 15 training sets drawn from 11 datasets of the
library, with one common recipe and five random seeds, and scores them on held-out sounds.
Its purpose is to measure which architectures keep a high accuracy, and train stably, on data they were not
designed for, rather than to reach the best possible score on each dataset: a model tuned to one dataset may
well exceed these numbers.

- **Results** of the 7 architectures on 16 datasets: [table below](#results). Each dataset page shows its top 3.
- **Pretrained weights** of the best models: on the Hugging Face Hub, [huggingface.co/deepSTRF](https://huggingface.co/deepSTRF),
  loadable in one line ([list below](#published-models)).
- **Training runs** of all 525 fits (curves, configurations, per-neuron test scores): on Weights & Biases,
  [wandb.ai/deepstrf-benchmark/benchmark](https://wandb.ai/deepstrf-benchmark/benchmark?nw=71un62v7axy), with a [guide to reading them](https://wandb.ai/deepstrf-benchmark/benchmark/reports/How-to-read-the-deepSTRF-benchmark-runs--VmlldzoxODQ1MDc4MA==).

## Protocol

- **One population model per dataset.** Each model predicts all neurons of a dataset at once, all areas together.
  Datasets recorded with two techniques (Gosselin 2025 and Bagur 2025: spikes and 2-photon imaging) are fitted
  separately per technique. CRCNS AA1 is a subset of AA2: its neurons are fitted within the AA2 model and scored
  separately.
- **Split by sound.** Where the original study defines a test set, it is kept and a tenth of the remaining
  sounds is drawn for validation; otherwise the sounds are divided 70/10/20 into training, validation and test,
  keeping sounds that share audio (gain-shifted copies, fragments reused in longer sequences) in the same set.
  The test set is the same for every model and seed; the validation set is redrawn for each seed.
- **Inputs.** The spectrogram of the dataset's original study where it is documented, a causal log spectrogram
  otherwise, at 5 or 10 ms per bin, divided by one standard deviation computed on the training and validation
  sounds. ICNet reads the waveform. For calcium imaging, models predict at 5 ms and the prediction is averaged
  over each imaging frame.
- **Model size.** Each dataset gets a size tier from its amount of data in neuron-hours (S below 10, M up to 100,
  L up to 1000, XL above); each architecture has its published size at the tier of its original dataset, and its
  layer widths grow by a factor of √2 per tier.
- **Training.** Mean squared error (Poisson loss for ICNet), AdamW (learning rate 1e-3, 4e-4 for ICNet; weight
  decay 1e-4). Training stops when the validation correlation has not improved for 25 epochs, after one
  learning-rate reduction by 5 after a first 25-epoch plateau; the best-on-validation weights are kept.
- **Score.** Median over neurons of the noise-corrected correlation cc_norm ([Schoppe et al.,
  2016](https://doi.org/10.3389/fncom.2016.00010), as generalised in the
  [metrics](metrics_paradigm.md) to sounds of different durations and repeat counts) on the test sounds, mean
  over the 5 seeds. On AA4, Gosselin and Bagur, which ship every recorded neuron without a selection, only
  neurons with a signal-to-noise ratio above 0.01 are scored.

## Results

Median test cc_norm, mean over 5 seeds; the best architecture of each dataset in bold. \* ICNet with a linear
output (signed responses: intracellular potentials and calcium signals).

| Dataset | Linear | LN | NRF | WingertCNN | Transformer | StateNet | ICNet |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [AA1](README_CRCNS_AA1.md) | 0.399 | 0.487 | 0.610 | 0.702 | 0.738 | **0.764** | 0.671 |
| [AA2](README_CRCNS_AA2.md) | 0.355 | 0.468 | 0.593 | 0.688 | 0.735 | **0.749** | 0.673 |
| [AA4](README_CRCNS_AA4.md) | 0.546 | 0.586 | 0.686 | 0.736 | 0.778 | **0.833** | 0.787 |
| [Le 2025](README_Le_2025.md) | 0.414 | 0.426 | 0.407 | 0.422 | 0.481 | **0.561** | 0.524 |
| [NS1](README_NS1.md) | 0.669 | 0.688 | 0.723 | 0.773 | 0.755 | **0.817** | 0.743 |
| [NAT4](README_NAT4.md) | 0.437 | 0.479 | 0.541 | 0.598 | 0.637 | 0.649 | **0.659** |
| [Espejo 2019](README_Espejo.md) | 0.307 | 0.347 | 0.452 | 0.569 | 0.603 | **0.624** | 0.620 |
| [Wingert 2026](README_Wingert2026.md) | 0.320 | 0.341 | 0.371 | 0.480 | 0.489 | 0.415 | **0.582** |
| [Downer 2025](README_Downer2025.md) | 0.300 | 0.342 | 0.492 | 0.621 | 0.631 | 0.614 | **0.675** |
| [AC1 Wehr](README_CRCNS_AC1.md) | 0.268 | 0.309 | 0.288 | 0.309 | 0.298 | **0.404** | 0.387* |
| [AC1 Asari A1](README_CRCNS_AC1.md) | 0.216 | 0.218 | 0.216 | **0.349** | 0.209 | 0.310 | 0.324* |
| [AC1 Asari MGB](README_CRCNS_AC1.md) | 0.320 | 0.281 | 0.226 | 0.303 | 0.399 | **0.453** | 0.172 |
| [Gosselin ephys](README_Gosselin_2025.md) | 0.579 | 0.639 | 0.670 | 0.751 | 0.760 | 0.747 | **0.812** |
| [Gosselin 2p](README_Gosselin_2025.md) | 0.528 | 0.533 | 0.583 | 0.587 | **0.645** | 0.584 | 0.471* |
| [Bagur ephys](README_Bagur_2025.md) | 0.490 | 0.557 | 0.624 | 0.768 | 0.773 | 0.772 | **0.803** |
| [Bagur 2p](README_Bagur_2025.md) | 0.453 | 0.461 | 0.436 | 0.599 | **0.642** | 0.616 | 0.622* |

Compare scores within a dataset rather than across datasets: species, brain area, recording technique and amount
of data all set how well any model can do.

## Published models

The best architecture of each dataset, and any architecture whose per-neuron scores are not significantly
different from it (two-sided Wilcoxon signed-rank test over neurons, Holm-corrected, α = 0.05), are published
with the weights of seed 0, their data split, per-neuron scores and a model card. cc_norm is the benchmark score
(mean ± SD over 5 seeds).

| Model | Dataset | Architecture | cc_norm | Training runs |
|:---|:---|:---|:---:|:---:|
| [deepSTRF/statenet-aa2](https://huggingface.co/deepSTRF/statenet-aa2) | CRCNS-AA2 | StateNet (GRU) | 0.749 ± 0.004 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/statenet-aa2/workspace) |
| [deepSTRF/statenet-aa4](https://huggingface.co/deepSTRF/statenet-aa4) | CRCNS-AA4 | StateNet (GRU) | 0.833 ± 0.003 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/statenet-aa4/workspace) |
| [deepSTRF/statenet-le](https://huggingface.co/deepSTRF/statenet-le) | Le 2025 | StateNet (GRU) | 0.561 ± 0.017 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/statenet-le/workspace) |
| [deepSTRF/statenet-ns1](https://huggingface.co/deepSTRF/statenet-ns1) | NS1 | StateNet (GRU) | 0.817 ± 0.007 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/statenet-ns1/workspace) |
| [deepSTRF/icnet-nat4](https://huggingface.co/deepSTRF/icnet-nat4) | NAT4 | ICNet | 0.659 ± 0.002 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/icnet-nat4/workspace) |
| [deepSTRF/statenet-nat4](https://huggingface.co/deepSTRF/statenet-nat4) | NAT4 | StateNet (GRU) | 0.649 ± 0.002 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/statenet-nat4/workspace) |
| [deepSTRF/statenet-espejo](https://huggingface.co/deepSTRF/statenet-espejo) | Espejo 2019 (natural sounds) | StateNet (GRU) | 0.624 ± 0.005 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/statenet-espejo/workspace) |
| [deepSTRF/icnet-wingert](https://huggingface.co/deepSTRF/icnet-wingert) | Wingert 2026 | ICNet | 0.582 ± 0.002 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/icnet-wingert/workspace) |
| [deepSTRF/icnet-downer](https://huggingface.co/deepSTRF/icnet-downer) | Downer 2025 | ICNet | 0.675 ± 0.005 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/icnet-downer/workspace) |
| [deepSTRF/statenet-ac1-wehr](https://huggingface.co/deepSTRF/statenet-ac1-wehr) | CRCNS-AC1 (Wehr, A1) | StateNet (GRU) | 0.404 ± 0.018 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/statenet-ac1-wehr/workspace) |
| [deepSTRF/icnet-ac1-wehr](https://huggingface.co/deepSTRF/icnet-ac1-wehr) | CRCNS-AC1 (Wehr, A1) | ICNet (linear output) | 0.387 ± 0.029 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/icnet-ac1-wehr/workspace) |
| [deepSTRF/wingertcnn-ac1-asari-a1](https://huggingface.co/deepSTRF/wingertcnn-ac1-asari-a1) | CRCNS-AC1 (Asari, A1) | WingertCNN (separable 1D-CNN) | 0.349 ± 0.035 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/wingertcnn-ac1-asari-a1/workspace) |
| [deepSTRF/icnet-ac1-asari-a1](https://huggingface.co/deepSTRF/icnet-ac1-asari-a1) | CRCNS-AC1 (Asari, A1) | ICNet (linear output) | 0.324 ± 0.075 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/icnet-ac1-asari-a1/workspace) |
| [deepSTRF/statenet-ac1-asari-mgb](https://huggingface.co/deepSTRF/statenet-ac1-asari-mgb) | CRCNS-AC1 (Asari, MGB) | StateNet (GRU) | 0.453 ± 0.035 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/statenet-ac1-asari-mgb/workspace) |
| [deepSTRF/icnet-gosselin-ephys](https://huggingface.co/deepSTRF/icnet-gosselin-ephys) | Gosselin 2025 (CN + IC spikes) | ICNet | 0.812 ± 0.002 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/icnet-gosselin-ephys/workspace) |
| [deepSTRF/transformer-gosselin-2p](https://huggingface.co/deepSTRF/transformer-gosselin-2p) | Gosselin 2025 (AC, 2-photon) | Transformer (windowed attention) | 0.645 ± 0.016 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/transformer-gosselin-2p/workspace) |
| [deepSTRF/icnet-bagur-ephys](https://huggingface.co/deepSTRF/icnet-bagur-ephys) | Bagur 2025 (IC + thalamus spikes) | ICNet | 0.803 ± 0.008 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/icnet-bagur-ephys/workspace) |
| [deepSTRF/transformer-bagur-2p](https://huggingface.co/deepSTRF/transformer-bagur-2p) | Bagur 2025 (2-photon) | Transformer (windowed attention) | 0.642 ± 0.005 | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/transformer-bagur-2p/workspace) |

Each model card gives the exact loader call that reproduces the data the model was trained on:

```python
from deepSTRF.models.audio import StateNet

model = StateNet.from_pretrained("deepSTRF/statenet-ns1").eval()
```

See [Pretrained models](pretrained_models.md) for loading options and for publishing your own checkpoints.
