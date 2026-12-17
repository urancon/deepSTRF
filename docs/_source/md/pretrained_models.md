# Pretrained models

The pretrained models we publish live on the Hugging Face Hub, under the
[deepSTRF organisation](https://huggingface.co/deepSTRF). They are the best
models of the [deepSTRF benchmark](benchmark.md), listed with their scores on
the [benchmark page](benchmark.md#published-models). Each repository holds the
weights, a model card (architecture, training data and recipe, test scores,
how to cite), the exact data split and the test score of every neuron; the
training curves of every benchmark run are on
[Weights & Biases](https://wandb.ai/deepstrf-benchmark/benchmark?nw=71un62v7axy).

## Loading a pretrained model

Every `NeuralModel` subclass exposes the same one-liner, regardless of
where the checkpoint lives:

```python
from deepSTRF.models.audio import StateNet

model = StateNet.from_pretrained("deepSTRF/statenet-ns1")
model.eval()
```

The first call resolves the repo, downloads the checkpoint (~few MB),
caches it under `~/.cache/huggingface/hub`, and reconstructs the model
from the saved `config.json`. Subsequent calls hit the cache.

Common kwargs:

```python
model = StateNet.from_pretrained(
    "deepSTRF/statenet-ns1",
    map_location="cuda",            # or a torch.device
    revision="main",                # pin a Hub branch / tag / commit SHA
    return_metadata=True,           # also get the metadata.json blob
)
```

If a model was trained with a non-JSON `__init__` argument (e.g. a custom
`prefiltering` `nn.Module`), re-supply it through `extra_kwargs`:

```python
from deepSTRF.models.prefiltering import make_prefiltering
model = SomeModel.from_pretrained(
    "owner/repo",
    extra_kwargs={"prefiltering": make_prefiltering("adaptrans", 34, dt=5.0)},
)
```

## Publishing your own checkpoint

Same shape as loading, in reverse. After training:

```python
model.push_to_hub(
    "your-username/your-model-name",
    metadata={
        "dataset": "...",            # these four keys fill the model card's
        "dataset_url": "...",        # "Training data" section
        "dataset_license": "...",
        "dataset_citation": "...",
        "test_cc_norm": ...,
    },
)
```

You need to be authenticated with write access — run `hf auth login` once.
The repo is created automatically on first push.

Trained weights are derived from their training data, so check the dataset's
license before you publish them (see
{ref}`Licenses and terms of use <licenses-and-terms-of-use>`).
The CC BY datasets allow it, provided the card credits the data. The CRCNS
terms forbid redistributing the data and say nothing about trained models, so
ask the data contributors before publishing weights trained on a CRCNS dataset.

The library is happy to host community checkpoints; we just don't list
them on this page (which is the curated set we trained ourselves and
maintain). If you'd like yours added, open an issue with the `repo_id`
and a one-liner about the training recipe.

---

## Registry

The published models, their datasets and benchmark scores are listed on the
[benchmark page](benchmark.md#published-models). Each model card gives the
loader call that reproduces the data the model was trained on, so that model
outputs and recorded neurons line up:

```python
import json
from huggingface_hub import hf_hub_download
from deepSTRF.models.audio import StateNet
from deepSTRF.datasets.audio.ns1 import NS1Dataset

repo = "deepSTRF/statenet-ns1"
model = StateNet.from_pretrained(repo).eval()
neurons = json.load(open(hf_hub_download(repo, "neurons.json")))  # output k <-> neurons[k]
split = json.load(open(hf_hub_download(repo, "split.json")))      # train / val / test sounds
ds = NS1Dataset(smooth=True, dt_ms=5.0, download=True)
```

The published models need deepSTRF 0.1.2 or later.
