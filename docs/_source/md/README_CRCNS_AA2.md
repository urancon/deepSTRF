# CRCNS AA2 Dataset

**Dataset Source:** [AA2 Dataset](https://crcns.org/data-sets/aa/aa-2/about)

**Terms of use:** [CRCNS terms](https://crcns.org/terms). Scientific use only; no redistribution (except to direct collaborators or to students in your class). Publications must name the data contributors and CRCNS.org as the source, and cite the paper(s) that first described the data. The AA2 README (`crcns-aa2-README.txt` in the download) also asks that work derived from the data be attributed to the experimenters, Sarah M. N. Woolley and Thane Fremouw, and recommends contacting them before publishing.

**Citation:**
```text
Theunissen, Frederic E.; Gill, Patrick; Noopur, Amin; Zhang, Junli; Woolley, Sarah M. N.; Fremouw, Thane (2011): Single-unit recordings from multiple auditory areas in male zebra finches. CRCNS.org.
https://doi.org/10.6080/K0JW8BSC
```

**Papers Using the Dataset:**
- ["Sound representation methods for spectro-temporal receptive field estimation"](https://doi.org/10.1007/s10827-006-7059-4) (2006) by Patrick Gill, Junli Zhang, Sarah M. N. Woolley, Thane Fremouw and Frédéric E. Theunissen
- ["Role of the Zebra Finch Auditory Thalamus in Generating Complex Representations for Natural Sounds"](https://doi.org/10.1152/jn.00128.2010) (2010) by Noopur Amin, Patrick Gill, Frederic E Theunissen

```{note}
**AA2 contains all of [CRCNS AA1](README_CRCNS_AA1.md).** The 100 AA1 cells
(50 MLd and 50 Field L) are AA2 cells, with byte-identical spike files, and
the 30 AA1 stimuli are AA2 stimuli. Use one dataset or the other, never both
together. See the warning on the AA1 page for details.
```

## Dataset Details

**Population fitting:** ✅

**Description of Stimuli:**
- 60 clips of conspecific vocalizations, 20 clips of flat ripples, and 25 clips of song ripples (105 in all), up to 5 s duration.
- Two cells (`rr3334_2_B`, `pupu0333_1_B`) also file 12 of the song ripples in their `conspecific` folder, with the same responses. The loader lists each wav once, under its class in `stim_data.csv`; versions before 0.1.1 listed these 12 twice (117 stimuli, 72 "conspecific").
- Sample rate @ 32 kHz and 16 bit precision
- Up to 10-20 response trials for a given stimulus

**Description of Neurons:**
- Extracellular single-unit recordings from 57 male zebra finches
- Total Number of Neurons: 494 
  - 143 mld 
  - 59 OV 
  - 189 L
    - 17 L1 
    - 53 L2a
    - 42 L2b
    - 43 L3
    - 31 others ("L")
  - 37 CM
  - 66 others ("None")

**Available data:**
- Full Python preprocessing.
- One very simple .txt file for each cell (unit) response:
  - Spike timestamp relative to stimulus onset
  - Each line corresponds to one response trial

**Processing needed (Dataset class init() method):**
- Transforming the sound waveform (.wav file) into a 32-band spectrogram.
- Choosing neurons based on their recording site, stimulus type, and animal.
- Transforming the spike times of each repeat of each stimulus into PSTHs
  - Remove pre-onset spikes
  - Align trials temporally
  - Pad/cut to the right (present/future time steps) so that trials have the same duration


## Excluded cells

By default (`drop_artifact_cells=True`) the loader drops 11 of the 494 cells,
listed in `deepSTRF.datasets.audio.crcns_aa2.ARTIFACT_CELLS`: `blabla1904_2_A`,
`blabla1904_3_A`, `blabla1904_3_B`, `blabla1904_4_A`, `blabla1904_5_A`,
`blabla1904_5_B`, `blublu0916_3_A`, `blublu4142_5_B`, `pupu1203_1_A`,
`pupu1203_4_A`, `yy2728_7_B`. None of them is in AA1.

Their spike files contain bursts that are not spikes. In single trials, up to
80 spike times fall inside one 5-ms bin, 62.5 µs apart: one per sample of the
16 kHz acquisition clock, i.e. the recorded signal stays above threshold for the
whole bin. The bursts sit at the loudest transients of the stimulus (for
example 575 and 1785 ms into songrip `44F666E0`, in cells recorded on both rigs
of bird `blabla1904`), so they are electrical pickup of the playback signal.
They were found by an inter-spike-interval audit of all 494 cells (criterion:
at least one trial with 10 or more spike times in a 5-ms bin; across all cells,
the median share of inter-spike intervals below 1 ms is 1.1 %). Pass
`drop_artifact_cells=False` to load the archive as released.

## Benchmark results

Top 3 of the [deepSTRF benchmark](benchmark.md): 7 architectures trained with one common recipe, 5 seeds each. Scores are on held-out test sounds: the median over neurons of the noise-corrected correlation (cc_norm) and of the raw correlation, as mean ± SD over the 5 seeds (raw cc: mean). Published models can be loaded in one line (see their Hugging Face page); the training curves and per-neuron scores of every run are on Weights & Biases.

| Rank | Model | cc_norm | raw cc | Parameters | Weights | Training runs |
|:---:|:---|:---:|:---:|---:|:---|:---:|
| 🥇 | StateNet | 0.749 ± 0.004 | 0.591 | 93,833 | [deepSTRF/statenet-aa2](https://huggingface.co/deepSTRF/statenet-aa2) | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/statenet-aa2/workspace) |
| 🥈 | Transformer | 0.735 ± 0.006 | 0.583 | 55,087 | not published | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/transformer-aa2/workspace) |
| 🥉 | WingertCNN | 0.688 ± 0.002 | 0.553 | 75,235 | not published | [W&B](https://wandb.ai/deepstrf-benchmark/benchmark/groups/wingertcnn-aa2/workspace) |


## Setup

**Requirements**: a [CRCNS account](https://crcns.org/register).

Easiest path — auto-download via the CRCNS download server:

```python
from deepSTRF.datasets.audio import CRCNSAA2Dataset

ds = CRCNSAA2Dataset(
    download=True, dt_ms=5,
    username="your_username",
    password="your_password",
)
```

Alternatively set `$CRCNS_USERNAME` / `$CRCNS_PASSWORD`. Default cache dir
is `platformdirs.user_cache_dir('deepSTRF')/CRCNS_AA2`,
overridable via `$DEEPSTRF_DATA_DIR`. `download=True` is idempotent.

If you already have the data laid out manually:
1. Download from [the dataset page](https://crcns.org/data-sets/aa/aa-2/about).
2. Extract `all_stims/` and `all_cells/` into a `data/` folder.
3. `ds = CRCNSAA2Dataset('/path/to/data', dt_ms=5)`.

## Filtering

Each `stim_meta` dict carries `name` (stimulus identifier), `type`
(`"conspecific"` or `"songrip"` — the latter is reversed-song / pitch-shifted
controls), `sample_rate`, `n_samples`, `duration_s` (last three from
`data/stim_data.csv`). Each `nrn_meta` dict carries `cell_id` (the
raw cell name from the dataset), `animal_id`, `area` (`"MLd"`, `"OV"`,
`"L"`, `"CM"`, or one of the smaller secondary areas — see AA1 for the
parsing details), `cell_seq` (within-animal cell index), and `rig` (often
`None` in AA2).

The full selection API from [the data paradigm doc](data_paradigm.md#8-iteration-honours-the-current-selection-bidirectional)
is available on AA2: filter neurons by metadata (`select_pop_by_nrn_attr`)
or by stim coverage (`select_pop_by_stim_attr`), filter stims by metadata
(`select_stims_by_attr`), and rely on the bidirectional rule so that
narrowing the stim space automatically hides cells with no responses
left in it.
