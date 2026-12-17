# Changelog

All notable changes to deepSTRF are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the version is `0.x`, the public API may still change between minor releases.

## [Unreleased]

## [0.1.2] - 2026-12-17

Loads the models of the deepSTRF benchmark, published under the
[deepSTRF](https://huggingface.co/deepSTRF) organization on the Hugging Face
Hub, with `Class.from_pretrained(...)` alone. They need this version or later.

### Added
- **`WingertCNN`** in the audio zoo: the separable population CNN of
  Pennington & David (2023) and Wingert et al. (2026). Strictly causal; its
  `readout` holds the per-neuron output activation, so
  `Fitter(track_per_cell_best=True)` restores each neuron's weights together.
- **Windowed attention for `Transformer`**:
  `Transformer(attention="windowed", temporal_window_size=T)` attends over the
  patches of the last T frames at every step (learned positional embedding,
  mean pooling). The default `attention="sequence"` is unchanged. New
  `dim_feedforward` and `dropout` arguments keep the old defaults.
- **`ICNet(non_negative_output=False)`**: linear output, for signed targets
  (membrane potential, calcium imaging).
- **`fine_dt_ms`** for `Gosselin2025Dataset` (AC, calcium imaging) and
  `Bagur2025Dataset` (2p): the spectrogram is computed at a finer bin than the
  imaging frames; `frame_pool_weights` and `deepSTRF.utils.frame_pool` average
  a fine prediction onto the frames.
- **`audio_fs`** other than 192 kHz for Gosselin 2025 and Bagur 2025 resamples
  the trial waveforms (`return_waveform=True`).

### Changed
- **Hub `config.json`** records `nn.Identity` and the parametric output
  activations and rebuilds them on load, so `extra_kwargs` is no longer needed
  for them. It also records the deepSTRF and torch versions. Configs written by
  0.1.1 still load.
- **Documentation**: a Benchmark page (protocol, results of 7 architectures on
  16 datasets, the 18 published models, links to the training runs on Weights
  & Biases); a benchmark top-3 table on every benchmarked dataset page; the
  pretrained-models page, the README quickstart and the
  `load_pretrained_statenet_ns1` notebook use `deepSTRF/statenet-ns1`; new
  homepage illustration.

### Fixed
- **`save_pretrained` failed for every `ICNet`**: its decoder is registered as
  both `decoder` and `readout`, and safetensors refuses shared tensors. Aliased
  tensors are now saved once and restored under every name.

## [0.1.1] - 2026-12-15

### Added
- **`deepSTRF.models.audio.encoding`**: the encoders (`AudioEncodingModel`,
  Linear, LN, NRF, DNet, ConvNet2D, Transformer, StateNet, ICNet) in one
  namespace, mirroring `deepSTRF.models.audio.decoding`. Same classes as the
  flat `deepSTRF.models.audio`, which keeps working.
- **Decoding API: reconstruct the sound from neural activity.**
  `AudioDecodingModel` (base class: implement `decode()`, mapping `(B, N, T)`
  activity to a `(B, 1, F, T)` spectrogram), `WienerFilter` (lagged linear
  decoder, causal by default, closed-form ridge fit) and `MeanTargetBaseline`
  (a control that ignores the neural input), in `deepSTRF.models.audio.decoding`.
  Decoding metrics `spectrogram_corrcoef` (per-band Pearson r) and
  `mel_cepstral_distortion` in `deepSTRF.metrics`. `Fitter` reads
  `model.direction` and, for a decoder, feeds the responses to the model and
  scores it against the spectrogram (`direction=` overrides it).
- **`Yang2025Dataset`**, the first decoding dataset: single units in the
  vocal-motor anterior arcopallium of four budgerigars and each bird's own
  voice from a piezo skull microphone (Yang & Long, Nature 2025; Zenodo,
  CC BY 4.0). One item per warble bout or call, a fixed per-bird
  train / val / test split, `download=True` (fetches ~3.3 GB of the 15.7 GB
  archive, keeps a ~100 MB cache). New tutorial
  `examples/decoding_tutorial_yang2025.ipynb` and a Decoding docs page.
- **`zip_members_download` / `zenodo_zip_members_download`** in
  `deepSTRF.utils.data_download`: extract selected files of a remote zip over
  HTTP range requests, CRC-checked and resumable.
- **CRCNS-AA5 dataset** (`CRCNSAA5Dataset`) — awake, freely behaving zebra
  finches (Robotka, Gahr & Theunissen; Robotka et al. 2023, *Cell Reports*)
  hearing their full vocal repertoire (110 calls over 10 call types, songs,
  spectrally / temporally filtered songs, ripples). A one-time streaming
  step (`prepare_aa5`) turns the ~163 GB release into a compact cache and
  works on any subset of its 50 recording sites. Playbacks whose sound the
  cage microphone places away from the logged onset, or that overlap the
  next playback, are dropped by default.
- **AA5 unit selection**: `nrn_meta['reliability']` (split-half reliability
  of the responses during the sounds) and `CRCNSAA5Dataset.select_good_units()`
  (`spike_snr > 5` and `reliability > 0.1` by default: 290 of the 838 units).
  `reliability` is computed on 21-ms smoothed responses whatever `smooth` is.
- **Leak-free train / val / test splits** for the datasets whose stimuli share
  audio, so that no test sound is heard in training under another name:
  - `Le2025Dataset.song_split(seed)`: whole songs (all their variants) per
    set, identified across nat8a / nat8b / synth8b (new `stim_meta` keys
    `song_id`, `familiarity_group`).
  - `CRCNSAA4Dataset.group_split(seed, holdout=...)`: keeps shared audio, and
    by default one bird's call type, in one set (`holdout='caller_type'`;
    also `'caller'`, `'call_type'`, `'audio'`). New `stim_meta` keys
    `overlap_group`, `caller`, `call_type`, `identity`, `md5s`.
  - `CRCNSAC1Dataset.group_split(seed)`: Wehr files sharing audio
    (`WEHR_SHARED_AUDIO`, `stim_meta['overlap_group']`) and Asari source
    recordings in one set, consistently across the two subsets.
  - `CRCNSAC1Dataset(asari_level='segment')`: one stimulus per Asari
    fragment, pooling the trials of all its occurrences (`stim_meta` keys
    `segment_file`, `source`, `source_name`, `occurrences`). The default
    `'sequence'` level is unchanged; no leak-free split exists there.
  - `NeuralDataset.stim_to_iter_indices(stim_indices)`: maps the absolute
    stimulus indices these splits return to `Subset` indices.
- **`Gosselin2025Dataset`**: mouse cochlear nucleus, inferior colliculus
  (Neuropixels) and auditory cortex (2-photon) responses to the same 307
  sounds (Gosselin et al. 2025, PLOS Biology; Zenodo, CC BY 4.0). Spectrogram,
  waveform or auditory-nerve-model input, a leak-aware `group_split`, and a
  slim ~1 GB cache.
- **`Bagur2025Dataset`**: mouse inferior colliculus, thalamus and auditory
  cortex, electrophysiology and 2-photon imaging, with waveform and
  cochlear-model input and a leak-aware `group_split`.
- **`Fitter` training options**, all off by default: `min_delta` (smallest
  improvement that resets the patience), `reduce_lr_on_plateau` with
  `lr_factor` / `lr_patience` / `lr_threshold` (one learning-rate drop on a
  plateau), `patience_after_lr_drop`, `ema_decay` (evaluate and checkpoint an
  exponential moving average of the weights), and `state_path` (save the full
  training state every epoch and resume a killed run from it).
- **`StreamingCorrcoef`** (`deepSTRF.metrics`): raw cc and cc_norm
  accumulated batch by batch from per-neuron sums, so scoring a large dataset
  no longer needs one dense `(S, N, R, T)` tensor. The `Fitter` uses it for
  any metric with `reset` / `update` / `compute`.
- **`NeuralDataset.n_selected`**: the number of neurons the dataset returns
  after a selection (`N_neurons` / `get_N()` keep the full count).
- **`NeuralDataset.validate()` rejects NaN inside a real response**, naming
  the offending `(stim, neuron)` pairs.
- **Dataset licenses in the docs**: every dataset page states its license or
  terms of use, with a summary table on the overview page. The default model
  card of `save_pretrained` / `push_to_hub` gains a "Training data" section,
  filled from the optional `dataset`, `dataset_url`, `dataset_license` and
  `dataset_citation` metadata keys.

### Changed
- **DNet output unit is stateful again**, as in Rahman et al. (2019): the
  output activation (default `nn.Sigmoid`) is followed by a learnable
  exponential decay per output neuron (`output_decay=True`). The default STRF
  window is now 5 frames (`temporal_window_size=5`, 25 ms at 5-ms bins), since
  hidden and output units carry their own memory.
- **NRF and DNet normalise their hidden units with `nn.BatchNorm2d`** after the
  STRF layer, instead of a per-timestep `CausalLayerNorm`, consistent with the
  per-neuron BatchNorm of Linear / LinearNonlinear. In eval mode BatchNorm uses
  frozen statistics, so the models stay strictly causal. Checkpoints saved
  with the previous NRF / DNet layout do not load into the new classes.
- **`ParametricDoubleExponential` threshold `s` now starts at 0** (was
  `U(0.5, 1.5)`), the mean of a normalised drive, so inputs start on the rising
  part of the curve instead of its flat floor. On sparse data the old init left
  many neurons stuck in the floor with no gradient (NAT4 StateNet: 282 of 1083
  cells; cc_norm 0.644 → 0.680 with the new init).
- **`SincNet` peak-normalises its band-pass filters** (`normalize=True`, new
  default), as the reference SincNet (Ravanelli & Bengio 2018) and ICNet
  (Drakopoulos et al. 2025) code do. Previously the passband gain was ~1 and
  the peak tap 2(f2 - f1)/fs, so narrow low-frequency bands came out hundreds
  of times weaker than in the references. `normalize=False` restores the old
  filters.
- **`ICNet` defaults: normalisation layers and kernels sized in ms.** Every
  encoder / bottleneck conv is now followed by a `CausalLayerNorm`
  (`norm='layer'`), and the kernel lengths follow from a target receptive
  field (`receptive_field_ms=250`, new helper `icnet_kernel_sizes`) so the
  encoder covers the same duration at any sample rate and stride
  factorisation. With fixed 64-tap kernels it spanned from tens of ms to over
  a second across datasets, and without normalisation training was unstable on
  datasets recorded at unusual waveform levels. The decoder bias now starts the
  prediction at `init_rate` (0.05; pass the mean training response) instead of
  softplus(0) = 0.69. `ICNet(..., norm=None, receptive_field_ms=None,
  init_rate=None)` gives the paper's layer structure and init.
- **Responses are no longer smoothed by default.** NS1, CRCNS-AA1, AA2,
  AA4, AA5, Le 2025 and Downer 2025 now default to `smooth=False`. The
  21-ms Hanning window is centred, so a smoothed bin holds spikes from up to
  ~10 ms later and the target is no longer strictly causal. Pass
  `smooth=True` to smooth (the NS1 pretrained checkpoint was trained with
  smoothing; see the two kernel fixes below).
- **CRCNS-AC1 MGB (cell-attached) responses are spike counts per bin**, one
  spike per threshold crossing with a 1-ms refractory period, unsmoothed.
  They were a Hann-smoothed above-threshold trace in arbitrary units;
  `smooth=True` restores a (unit-area) Hann smoothing. One MGB session whose
  spike detection fails (`20071009-ha1-003`) is now left out by default
  (`ASARI_EXCLUDED_SESSIONS`, `exclude_sessions=`): 13 MGB cells instead
  of 14.
- **CRCNS-AA4 merges duplicate stimulus files** (the same song, ripple or
  call saved under several md5 names) into one stimulus: 594 files become
  539 sounds over the six birds. `merge_duplicates=False` keeps one stimulus
  per file.
- **Response smoothing is now sum-normalised** (`hanning_smooth`,
  `NeuralDataset.smooth_responses`, and every loader's `smooth=True`): the
  Hanning kernel is divided by its sum, so smoothed responses keep their
  units (spike counts per bin). The old kernel was not normalised and scaled
  responses by the kernel sum: x2 at `dt_ms=5`, x10 at `dt_ms=1` (21 ms
  window). Correlation-based metrics (cc, cc_norm) are unchanged; MSE /
  Poisson losses and absolute response values change. The published
  checkpoint `urancon/deepSTRF-statenet-gru-ns1` was trained on the old
  scale (NS1 loads at `dt_ms=5` with `smooth=True`): its predictions are now
  2x the targets; its cc and cc_norm are unchanged.
- **The smoothing window now has the width its name says.** The kernel was
  `np.hanning(K)`, whose two end points are zero, so a "21 ms" window had
  K - 2 non-zero taps: 15 ms at `dt_ms=5`, and `[0, 1, 0]` (no smoothing at
  all) at `dt_ms=10`. It is now MATLAB's `hanning(K)` (`np.hanning(K + 2)`
  without the zero end points), as in the original Theunissen-lab code:
  K non-zero taps, i.e. 21 taps at 1 ms, 25 ms at 5 ms, `[.25, .5, .25]` at
  10 ms. Loaders at `dt_ms=10` with `smooth=True` now smooth. Unlike the
  normalisation, the width changes correlations: the NS1 pretrained
  checkpoint now scores a mean test `cc` of 0.687 instead of the published
  0.659, on the same weights.
- **CRCNS-AA2 drops 11 artifact cells by default** (`drop_artifact_cells=True`,
  list in `crcns_aa2.ARTIFACT_CELLS`). Their spike files contain bursts of
  electrical pickup from the playback signal (up to 80 threshold crossings in
  5 ms within one trial, at the stimulus's loudest transients). See the AA2
  page; `drop_artifact_cells=False` restores the archive as released.
- **`Wingert2026Dataset` has one stimulus per unique sound**, not one per
  (sound, session): A1 goes from 6855 rows to 3706 sounds, and the 6 test
  sequences from 296 rows to 6. `stim_meta['sessions']` (a sorted list)
  replaces `stim_meta['session']`. Single-session loads are unchanged.
- **`Le2025Dataset` computes its gammatone spectrogram on int16 sample
  values**, as the authors do, so `log(P + 1)` actually compresses (it was
  nearly linear on float samples). `Gammatonegram` gains `input_scale`
  (default 32768) to match; `input_scale=1.0` restores the old front-end.
- **`ParametricDoubleExponential` is increasing by construction** (the
  curvature enters as `-exp(k)`, as in Thorson et al. 2015) and its baseline
  and amplitude start near the scale of the responses. Half of the neurons
  used to start anti-tuned, and fits on sparse data collapsed to the mean.
- **`ICNet` factorises the encoder stride evenly** when `encoder_strides` is
  not given (e.g. 441 -> `[7, 7, 3, 3, 1]` instead of `[1, 1, 1, 1, 441]`).
- **`CRCNSAA2Dataset` raises a `ValueError`** on an unknown or miscased area
  name, instead of a `KeyError` deep in loading.

### Deprecated
- **Decoders: `n_neurons` is renamed `in_neurons`**, mirroring the encoders'
  `out_neurons` (`AudioDecodingModel`, `WienerFilter`, `MeanTargetBaseline`).
  `n_neurons=` still works for now, with a `FutureWarning`; a model built
  with it saves and reloads under the new name. Positional calls are
  unaffected.

### Fixed
- **Per-stimulus CCmax half-splits** (`compute_neuron_quality`, `compute_CCmax`).
  The split-half correlation listed every split of the repeats in memory
  (out of memory around 34 repeats) and kept the first 126 in lexicographic
  order, so with more than 10 repeats the estimate depended on the order of
  the trials; odd repeat counts always dropped the last repeat. It now uses
  every split when there are at most `max_iters` of them (unchanged results
  for even R <= 10) and otherwise draws `max_iters` random splits with a
  fixed seed; with odd R the repeat left out varies across splits, and the
  Spearman-Brown step now goes up to all R repeats
  (`CCmax^2 = rho / (rho + (h/R)(1 - rho))`, h = R // 2), as in
  `normalized_corrcoef(method='hsu')`, instead of the 2h repeats in the halves.
  `normalized_corrcoef(method='hsu')` already used random splits and is
  unchanged.
- **CRCNS-AA2 listed 12 song ripples twice** (117 stimuli instead of 105).
  Two cells (`rr3334_2_B`, `pupu0333_1_B`) file these wavs in their
  `conspecific` folder as well as in `songrip`, with the same responses, and
  the loader listed stimuli per class folder. Each wav is now listed once,
  under its class in `stim_data.csv` (60 conspecific, 25 song ripples, 20 flat
  ripples); every other response is unchanged. The response lookup also falls
  back to a cell's other class folders.
- **`normalized_corrcoef` / `StreamingCorrcoef`: three small biases in cc_norm.**
  (1) Schoppe: the per-stimulus signal power is now weighted by `T_b - 1`
  and the between-stimulus term by `W`, both over `W - 1`, the exact split
  of the concatenated variance; weighting by `T_b` biased cc_norm down by
  ~1 % on 10-30-bin clips. (2) Hsu: a generalised Spearman-Brown step
  handles odd repeat counts and single-repeat stimuli (the fixed
  `sqrt(2 rho / (1 + rho))` overestimated cc_norm by +1.8 % at R = 5 and
  +5.5 % at R = 3). (3) A neuron with no stimulus of at least 2 repeats now
  gets the raw cc (CCmax taken as 1) in both methods and in the streaming
  metric, also when other neurons have repeats, and a `UserWarning` says
  how many neurons this applies to. See `metrics_paradigm.md` §6.4.
- **Espejo waveforms of the 3 s sounds are now aligned with their responses**
  (`EspejoDataset(return_waveform=True)`). 93 of the 686 NAT sounds are 3 s
  long and their cochleagrams start with 2.0 s of silence, not 0.5 s; their
  waveforms were inset at 0.5 s, 1.5 s ahead of the responses. The inset is now
  derived per sound from the cochleagram length. Cochleagram mode was not
  affected.
- **NAT4 est and val responses are now in the same units** (spike counts per
  10-ms bin). The est responses used to be divided by the area's maximum count
  (7 in A1, 8 in PEG) while the val responses stayed raw counts, so a model
  trained on est predicted the val responses about 7x too low. Per-cell cc and
  cc_norm were unaffected; MSE and any absolute response level were not.
- **`ParametricDoubleExponential` no longer produces NaN gradients** for very
  negative drive: the inner exponential overflowed (float32) and the backward
  pass computed inf * 0. The exponent is now clamped where the output is
  already exactly zero, so forward values are unchanged.
- **`mse_loss` / `poisson_loss` are NaN-loud**: a neuron that has data but a NaN
  prediction now makes the scalar loss NaN instead of being silently dropped by
  `nanmean`. Neurons with no valid data are still skipped.
- **`CausalGammatone` delayed its output by about `kernel_ms`.** The
  gammatone kernels were applied with `F.conv1d` (a cross-correlation)
  without being time-reversed, so the bank filtered with g(-t): still
  causal, with the right magnitude response, but each channel's envelope
  built up over the whole kernel. A click came out 10-15 ms late at the
  default `kernel_ms=20` (40-45 ms at 50 ms) instead of within the
  gammatone's own group delay. Models fed this front-end saw every sound
  late; on CRCNS-AA2 (StateNet, 50-ms kernel) fixing it doubled the test
  correlation. Results obtained with `make_wav2spec('gammatone', ...)` or
  `CausalGammatone` before this fix should be recomputed.
- **`ResponseSmoothingTransform`** crashed on use (it read an attribute that
  `__init__` never set). It now delegates to `hanning_smooth` and accepts any
  shape.
- **Noise-corrected metrics on silent responses.** Hsu `CCmax` (used by
  `normalized_corrcoef(method='hsu')`, `compute_CCmax` and
  `compute_neuron_quality`) became NaN for a whole cell as soon as one
  stimulus got a constant (e.g. silent) response, because NaN split-half
  correlations entered the average. Such stimuli are now dropped, and a
  split with one silent half counts as `rho = 0`. Schoppe `cc_norm` no longer
  explodes on nearly silent cells whose signal power is a rounding-level
  positive number: new `sp_rel_threshold` argument (default `1e-6`, relative
  to the mean single-trial variance) returns NaN below it.
- **CRCNS-AA2 cell filters.** With `animals=[...]`, the area labels were
  not filtered along with the cells, so `nrn_meta['area']` was attached to
  the wrong cells (18 of 19 wrong for three birds). The stimulus-class filter
  removed cells while iterating over them and skipped the next one, so it
  kept cells that never heard the requested class (119 of 355 with
  `stimuli=('songrip',)`).
- **CRCNS-AA4 silent trials.** The loader dropped every trial without a
  spike after stimulus onset (8.5% of trials; in the h5 files often a lone
  `-999` sentinel) and turned a unit that heard a sound but never fired into
  a NaN "not heard" slot. Silent trials and silent responses are now kept as
  zeros: repeats per unit and stimulus are back to the recorded 9-12 (down
  to 1 before), and PSTHs, SNR and CCmax lose their upward bias.
- **CRCNS auto-download** (`download=True` for CRCNS AA1, AA2, AA4, AC1, and
  the new AA5): CRCNS moved its data to AWS in June 2026 and the old NERSC
  portal no longer serves the files. `crcns_download` now logs in to
  crcns.org and downloads from `download.crcns.org`, following the official
  CRCNS client, and resumes interrupted downloads. New helper:
  `crcns_file_list(dataset)`.
- **`normalized_corrcoef` / `StreamingCorrcoef`: cc_norm over several
  stimuli was inflated.** The correlation runs over the concatenated stimuli,
  but the signal power was computed within each stimulus, so the differences
  in mean response between stimuli entered the numerator and not the
  denominator: a perfect prediction scored up to ~1.5. Both Schoppe and Hsu
  now account for them. cc_norm values computed over several stimuli with
  0.1.0 are too high; raw cc is unchanged.
- **`concat_neural_datasets` (and `ds_a + ds_b`) dropped the selections of
  the pooled datasets**: the neuron selection was reset and the stimulus
  selection lost, so a dataset filtered before pooling came back whole. Each
  source's selection is now carried over.
- **`Wingert2026Dataset` lost neurons when sessions played a sound at
  different lengths** (in the pooled A1 load, 1680 of 2128 neurons lost the
  test sequences and 727 lost every sound). The sound's length is now the
  shortest presentation.
- **`Le2025Dataset(return_waveform=True)` binned the responses at the audio
  sample rate.** They are now binned at `dt_ms`, identical to spectrogram
  mode.
- **`CRCNSAC1Dataset` stimuli have a unique `stim_meta['name']`.**

## [0.1.0] - 2026-06-03

First public release, available on PyPI: `pip install deepSTRF`.

### Added
- **Datasets** — a zoo of auditory neural-recording datasets (NS1, CRCNS
  AA1/AA2/AA4, NAT4, CRCNS-AC1, Espejo, Downer 2025, Wingert 2026, Le 2025,
  Alice EEG) on a common `NeuralDataset` API with shape `(B, N, R, T)`,
  dict-based batches, `download=True` auto-download where data is publicly
  mirrored, and a filter API (`select_pop_by_*`, `select_stims_by_*`).
- **Waveform input** — optional raw-waveform branch on every audio dataset,
  with a `wav2spec` front-end zoo (CausalMel, SincNet, LEAF, gammatone/-gram).
- **Models** — a four-slot encoding template (wav2spec → prefiltering → core →
  readout): Linear/LN, ConvNet2D, Transformer, StateNet (GRU/Mamba/S4/LMU),
  DNet, NetworkReceptiveField. Strictly causal in eval mode; output rank
  `(B, N, R=1, T)`. Pluggable parametric STRF kernels and parametric
  activations.
- **Metrics** — NaN-aware functional metrics (corrcoef, normalized corrcoef,
  FVE, Sahani–Linden SNR, CCmax, coherence) and Poisson/MSE losses.
- **Training** — an opt-in `Fitter` (early stopping + best-checkpoint
  selection, optional per-cell restoration), multi-seed sweeps
  (`fit_multi_seed`), and optional Weights & Biases / TensorBoard loggers.
- **Pretrained weights** — load checkpoints from the Hugging Face Hub via
  `from_pretrained`; save/push via `save_pretrained` / `push_to_hub`.
- **Packaging** — published to PyPI via GitHub Actions Trusted Publishing
  (OIDC); ships inline type hints (PEP 561 `py.typed`).

[Unreleased]: https://github.com/urancon/deepSTRF/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/urancon/deepSTRF/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/urancon/deepSTRF/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/urancon/deepSTRF/releases/tag/v0.1.0
