"""Fast tests for Gosselin2025Dataset on a synthetic mini-release (no real data)."""
from __future__ import annotations

import shutil
import warnings
import zipfile

import numpy as np
import pytest
import torch

from tests.gosselin2025_fake import write_fake_release
from deepSTRF.datasets.audio import _gosselin2025_stims as gs
from deepSTRF.datasets.audio import _gosselin2025_cochlear as gc
from deepSTRF.datasets.audio import _gosselin2025_prepare as gp
from deepSTRF.datasets.audio import _gosselin2025_split as gsp
from deepSTRF.datasets.audio.gosselin2025 import Gosselin2025Dataset


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    root = tmp_path_factory.mktemp("gosselin")
    info = write_fake_release(root)
    with zipfile.ZipFile(root / "Soundset.zip") as z:
        z.extractall(root)
    return root, info


def test_read_sound_table_fills_categories_and_fixes_names(release):
    root, info = release
    rows = gs.read_sound_table(root / "Sound Parameters.csv")
    assert len(rows) == info["S"]
    assert rows[1]["category_raw"] == "PURE TONES"            # filled down
    assert rows[2]["name"] == "Ramps_down7050_16kHz"         # typo fixed
    assert rows[2]["intensity_db"] == [70.0, 50.0]
    assert rows[5]["intensity_db"] == [70.0, 50.0]           # "70-50" separator
    assert rows[3]["frequency_khz"] == []
    assert rows[4]["frequency_khz"] == [6.0, 12.0]
    assert [r["index_cn_ic"] for r in rows] == info["idx_cnic"]


def test_build_stim_table_derived_fields(release):
    root, _ = release
    st = gs.build_stim_table(root / "Sound Parameters.csv", root / "Soundset")
    by = {m["name"]: m for m in st}
    assert by["PT_70dB_8kHz"]["category"] == "pure_tones"
    assert by["PT_70dB_8kHz"]["level_db"] == 70.0
    assert by["Ramps_down7050_16kHz"]["level_db"] is None
    assert by["Ramps_down7050_16kHz"]["direction"] == "down"
    assert by["Chirpup_6kHz_to_12kHz_in_25_ms"]["direction"] == "up"
    assert by["WN_ramps_500_ms_Down_70dB_50dB"]["direction"] == "down"
    assert by["AM_10Hz_WN"]["am_rate_hz"] == 10.0
    assert by["AM_10Hz_WN"]["carrier"] == "white_noise"
    assert by["bird_inverted50dB"]["reversed"] is True
    assert by["bird_inverted50dB"]["source_clip"] == "bird"
    assert by["bird_50dB"]["decomposition_role"] == "original"
    assert by["bird_inverted50dB"]["decomposition_role"] is None
    assert by["bird_reconstructed"]["decomposition_role"] == "reconstructed"
    assert by["bird_Chirp_50to25kHz_0.02s_80dB"]["decomposition_role"] == "component"
    assert by["dassin_50dB"]["decomposition_role"] is None
    assert by["bird_reconstructed"]["duration_ms"] == pytest.approx(480.0)   # from the wav
    assert by["bird_reconstructed"]["duration_ms_csv"] == 460.0


def test_trial_waveform_places_onset_and_pads(release):
    root, _ = release
    wav = gs.load_wav_int16(root / "Soundset", "PT_50dB_8kHz")
    buf = gs.trial_waveform(wav, n_bins=180, hop=960)
    assert buf.shape == (180 * 960,)
    assert np.all(buf[:38400] == 0)
    np.testing.assert_array_equal(buf[38400:38400 + len(wav)], wav.astype(np.float64))
    assert np.all(buf[38400 + len(wav):] == 0)
    ac = gs.trial_waveform(wav, n_bins=24, hop=8352)          # 43.5 ms bins
    assert ac.shape == (24 * 8352,)


def test_logspec_keeps_absolute_level_and_floor(release):
    root, _ = release
    lo = gs.logspec_trial(gs.load_wav_int16(root / "Soundset", "PT_50dB_8kHz"),
                          n_bins=180, dt_ms=5.0, fmin=2000.0, fmax=64000.0, bins_per_octave=6)
    hi = gs.logspec_trial(gs.load_wav_int16(root / "Soundset", "PT_70dB_8kHz"),
                          n_bins=180, dt_ms=5.0, fmin=2000.0, fmax=64000.0, bins_per_octave=6)
    assert lo.shape == (31, 180) and lo.dtype == np.float32
    band = int(np.argmax(hi[:, 100]))                         # the 8 kHz band, mid-sound
    assert hi[band, 100] - lo[band, 100] == pytest.approx(20.0, abs=0.1)
    floor = gs.spec_floor_db(10.0)                            # window = 2 * dt
    assert lo[:, :30].min() == pytest.approx(floor) and lo[:, :30].max() == pytest.approx(floor)


def test_find_gain_copies_on_fake(release):
    root, _ = release
    names = [m["name"] for m in gs.build_stim_table(root / "Sound Parameters.csv", root / "Soundset")]
    groups = gs.find_gain_copies(root / "Soundset", names)
    assert groups == [["PT_50dB_8kHz", "PT_70dB_8kHz"], ["bird_50dB", "bird_70dB"]]


def test_shipped_gain_copies_json():
    groups = gs.load_gain_copies()
    assert len(groups) == 44 and all(len(g) == 2 for g in groups)
    assert ["PT_50dB_2kHz", "PT_70dB_2kHz"] in groups
    assert ["bird_inverted50dB", "bird_inverted70dB"] in groups


def test_ihc_groups_from_spont_resets():
    spont = np.array([1, 5, 20, 1, 5, 20, 0.5, 3, 2, 9])
    np.testing.assert_array_equal(gc.ihc_groups_from_spont(spont), [0, 0, 0, 1, 1, 1, 2, 2, 3, 3])


def test_approx_cf():
    cf = gc.approx_cf_khz(51)
    assert cf[0] == pytest.approx(5.0) and cf[-1] == pytest.approx(50.0)
    assert np.allclose(np.diff(np.log(cf)), np.log(10) / 50)


def test_rebin_integer_and_fractional_with_spont_pad():
    x = np.zeros((1, 900))
    x[0, :200] = 2.0                  # spontaneous
    x[0, 200:700] = 10.0
    x[0, 700:] = 2.0
    r5 = gc.rebin_cochlear(x, 5.0, 180)
    assert r5.shape == (1, 180) and r5[0, 39] == 2.0 and r5[0, 40] == 10.0
    rac = gc.rebin_cochlear(x, 43.5, 24)
    assert rac.shape == (1, 24)
    assert rac[0, 0] == pytest.approx(2.0)
    assert rac[0, 4] == pytest.approx((26.0 * 2 + 17.5 * 10) / 43.5)   # bin 4 = 174..217.5 ms
    assert rac[0, 23] == pytest.approx(2.0)                           # 1000.5..1044 ms: padded


def test_overlap_weights_rows_sum_to_one():
    W = gc.overlap_weights(1044, 43.5, 24)
    np.testing.assert_allclose(W.sum(1), 1.0)


def test_prepare_and_load_ephys_reorders_and_rebins(release, tmp_path):
    root, info = release
    for area in ("CN", "IC"):
        gp.prepare_area(root, tmp_path, area)
        assert gp.is_prepared(tmp_path, area)
        x = gp.load_ephys(tmp_path, area, 5)
        n_units = 3 if area == "CN" else 2
        assert x.shape == (n_units, info["S"], 12, 180)
        for s in range(info["S"]):
            for n in range(n_units):
                reps = range(11) if (area == "CN" and n == 0) else range(12)
                for r in reps:
                    assert x[n, s, r].sum() == 1 and x[n, s, r].argmax() == 40 + s
        if area == "CN":
            assert x[0, :, 11].sum() == 0
        x1 = gp.load_ephys(tmp_path, area, 1)
        assert x1.sum() == x.sum()                         # counts conserved


def test_prepare_and_load_ac(release, tmp_path):
    root, info = release
    gp.prepare_area(root, tmp_path, "AC")
    a = gp.load_ac(tmp_path)
    assert a.shape == (3, info["S"], 12, 24) and a.dtype == np.float32
    for s in range(info["S"]):
        assert a[1, s, 0, 6] == pytest.approx(s + 0.01, abs=1e-2)
    assert np.isnan(a[:, :, 10:]).all() and np.isnan(a[2, 0, 9]).all()


def test_prepare_cochlear(release, tmp_path):
    root, info = release
    gp.prepare_cochlear(root, tmp_path)
    ihc, groups = gp.load_cochlear_ihc(tmp_path)
    assert ihc.shape == (4, 900, info["S"])
    np.testing.assert_array_equal(groups, np.repeat(np.arange(4), 3))
    assert ihc[2, 300, 0] == pytest.approx(np.mean([1.0, 5.0, 20.0]) + 300.0)


def test_required_files():
    f = gp.required_files(["IC"], cochlear=False, fibres=False)
    assert set(f) == {"Sound Parameters.csv", "Soundset.zip", "Info_IC.csv", "Dataset_IC.npy"}
    assert "Dataset_CC.npy" in gp.required_files(["AC"], cochlear=True, fibres=False)


@pytest.fixture(scope="module")
def ds_ephys(release, tmp_path_factory):
    root, _ = release
    return Gosselin2025Dataset(str(root), areas=("CN", "IC"), dt_ms=5,
                               cache_dir=str(tmp_path_factory.mktemp("c1")))


def test_ephys_shapes_and_order(ds_ephys, release):
    _, info = release
    ds = ds_ephys
    assert ds.N_neurons == 5 and len(ds.stim_meta) == info["S"]
    assert [m["area"] for m in ds.nrn_meta] == ["CN"] * 3 + ["IC"] * 2
    assert ds.nrn_meta[3]["cell_id"] == "IC_0000" and ds.nrn_meta[4]["session_id"] == "IC-s2"
    for s in range(info["S"]):
        r = ds.responses[s][1]                         # CN neuron 1
        assert r.shape == (12, 180) and r.dtype == torch.float32
        assert int(r[0].argmax()) == 40 + s
    assert ds.responses[0][0][11].sum() == 0           # faded repeat kept as zeros
    assert ds.stims[0].shape == (1, 31, 180)
    assert ds.F == 31 and ds.dt == 5.0


def test_waveform_mode_levels(release, tmp_path):
    root, _ = release
    ds = Gosselin2025Dataset(str(root), areas=("IC",), dt_ms=5, return_waveform=True,
                             cache_dir=str(tmp_path))
    assert ds.audio_fs == 192000 and ds.hop == 960
    w50, w70 = ds.stims[0], ds.stims[1]                # PT_50dB_8kHz, PT_70dB_8kHz
    assert w50.shape == (1, 180 * 960)
    ratio = w70.pow(2).sum().sqrt() / w50.pow(2).sum().sqrt()
    assert float(20 * torch.log10(ratio)) == pytest.approx(20.0, abs=0.05)


def test_ac_drops_nan_repeats(release, tmp_path):
    root, info = release
    ds = Gosselin2025Dataset(str(root), areas=("AC",), cache_dir=str(tmp_path))
    assert ds.dt == 43.5 and ds.recording_type == "2p-calcium" and ds.indicator == "GCaMP6s"
    assert ds.responses[3][1].shape == (10, 24)
    assert ds.responses[0][2].shape == (9, 24)
    assert not any(torch.isnan(r).any() for row in ds.responses for r in row
                   if tuple(r.shape) != (1, 1))                  # real responses carry no NaN
    assert ds.stims[0].shape[-1] == 24


def test_ac_sentinel_and_non_prefix_repeats(release, tmp_path):
    root, _ = release
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)              # no "Mean of empty slice"
        ds = Gosselin2025Dataset(str(root), areas=("AC",), cache_dir=str(tmp_path))
    r = ds.responses[1][0]                                         # no valid repeat
    assert r.shape == (1, 1) and bool(r.isnan().all())
    r = ds.responses[2][0]                                         # repeat 0 missing
    assert r.shape == (9, 24)
    assert torch.allclose(r[:, 6], torch.full((9,), 2.0), atol=1e-2)
    assert ds[1] is not None                                       # sentinel survives __getitem__


def test_ac_spont_rate_is_none(release, tmp_path):
    """AC traces are baseline-subtracted per trial: their pre-stimulus mean carries no rate."""
    root, _ = release
    ds = Gosselin2025Dataset(str(root), areas=("AC",), cache_dir=str(tmp_path))
    assert all(m["spont_rate"] is None for m in ds.nrn_meta)


def test_areas_accepts_a_plain_string(release, tmp_path):
    root, _ = release
    ds = Gosselin2025Dataset(str(root), areas="IC", dt_ms=5, cache_dir=str(tmp_path))
    assert ds.areas == ("IC",) and ds.N_neurons == 2


def test_cache_replaces_the_release_arrays(release, tmp_path):
    """The docs say the original arrays can be deleted once the cache is built."""
    src, _ = release
    root = tmp_path / "rel"
    shutil.copytree(src, root)
    kw = dict(areas=("IC",), dt_ms=5, cache_dir=str(tmp_path / "c"))
    a = Gosselin2025Dataset(str(root), spec_backend="cochlear_model", **kw)
    for f in ("Dataset_IC.npy", "Dataset_CC.npy", "Soundset.zip"):
        (root / f).unlink()
    b = Gosselin2025Dataset(str(root), spec_backend="cochlear_model", **kw)
    assert torch.equal(a.responses[3][1], b.responses[3][1])
    assert torch.equal(a.stims[3], b.stims[3])
    with pytest.raises(FileNotFoundError, match="Dataset_CC.npy"):   # fibres still read it
        Gosselin2025Dataset(str(root), spec_backend="cochlear_model",
                            cochlear_channels="fibres", **kw)


def test_download_skips_cached_and_refetches_corrupt(release, tmp_path, monkeypatch):
    """Intact files are hashed once (a stamp records it); a corrupt file is fetched again;
    arrays whose cache is built are not downloaded."""
    src, _ = release
    root = tmp_path / "rel"
    shutil.copytree(src, root)
    md5 = {f: gp._md5(root / f) for f in gp.MD5 if (root / f).exists()}
    monkeypatch.setattr(gp, "MD5", md5)
    good = (root / "Info_IC.csv").read_bytes()
    fetched, hashed = [], []
    real_md5 = gp._md5

    def fake_download(record, name, dest):
        fetched.append(name)
        dest.write_bytes((src / name).read_bytes())

    monkeypatch.setattr(gp, "zenodo_download", fake_download)
    monkeypatch.setattr(gp, "_md5", lambda p: hashed.append(p.name) or real_md5(p))
    gp.download_gosselin2025(root, ("IC",), cochlear=False)
    assert fetched == []
    hashed.clear()
    gp.download_gosselin2025(root, ("IC",), cochlear=False)
    assert hashed == []                                            # stamped: not re-hashed
    (root / "Info_IC.csv").write_bytes(b"corrupt")
    gp.download_gosselin2025(root, ("IC",), cochlear=False)
    assert fetched == ["Info_IC.csv"] and (root / "Info_IC.csv").read_bytes() == good
    fetched.clear()
    (root / "Dataset_IC.npy").unlink()
    gp.download_gosselin2025(root, ("IC",), cochlear=False, prepared=("IC",))
    assert fetched == []                                           # cache built: array not needed


@pytest.mark.parametrize("kw, msg", [
    (dict(areas=("CN", "AC")), "AC"),
    (dict(areas=("XX",)), "unknown area"),
    (dict(areas="CN", dt_ms=3), "dt_ms"),
    (dict(areas=("AC",), dt_ms=5.0), "43.5"),
    (dict(areas="IC", audio_fs=48000), "audio_fs"),          # resampling: waveform input only
    (dict(areas="IC", fine_dt_ms=5.0), "fine_dt_ms"),          # fine input: AC only
    (dict(areas=("AC",), fine_dt_ms=5.0, return_waveform=True), "fine_dt_ms"),
    (dict(areas="IC", spec_backend="mel"), "spec_backend"),
    (dict(areas=("AC",), smooth=True), "already smoothed"),
])
def test_bad_arguments(release, tmp_path, kw, msg):
    root, _ = release
    with pytest.raises(ValueError, match=msg):
        Gosselin2025Dataset(str(root), cache_dir=str(tmp_path), **kw)


def test_areas_is_required(release, tmp_path):
    """No default: CN + IC at 1 ms would need ~26 GB; the area also picks the time base."""
    root, _ = release
    with pytest.raises(TypeError, match="areas"):
        Gosselin2025Dataset(str(root), cache_dir=str(tmp_path))


def test_missing_files_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset_IC.npy"):
        Gosselin2025Dataset(str(tmp_path), areas=("IC",))


def test_derived_neuron_meta(ds_ephys):
    m = ds_ephys.nrn_meta[0]
    assert set(m) >= {"cell_id", "area", "session", "session_id", "index_in_release",
                      "best_freq_khz", "spont_rate"}
    assert m["best_freq_khz"] == 8.0                   # only one 70 dB tone in the fake set


def test_cochlear_ihc_mode(release, tmp_path):
    root, info = release
    ds = Gosselin2025Dataset(str(root), areas=("IC",), dt_ms=5, spec_backend="cochlear_model",
                             cache_dir=str(tmp_path))
    assert ds.F == 4 and ds.stims[0].shape == (1, 4, 180)
    x = ds.stims[0][0]
    assert float(x[2, 39]) == pytest.approx(np.mean([1.0, 5.0, 20.0]))      # spont, pre-onset
    assert float(x[2, 40]) == pytest.approx(np.mean([1.0, 5.0, 20.0]) + 300.0)
    assert len(ds.cochlear_cf_khz) == 4


def test_cochlear_fibres_log1p_and_ac_padding(release, tmp_path):
    root, _ = release
    ds = Gosselin2025Dataset(str(root), areas=("AC",), spec_backend="cochlear_model",
                             cochlear_channels="fibres", cochlear_transform="log1p",
                             cache_dir=str(tmp_path))
    assert ds.stims[0].shape == (1, 12, 24)
    assert float(ds.stims[0][0, 0, 23]) == pytest.approx(np.log1p(1.0))       # padded spont
    np.testing.assert_array_equal(ds.cochlear_ihc_of_fibre, np.repeat(np.arange(4), 3))


def test_cochlear_rejects_waveform(release, tmp_path):
    root, _ = release
    with pytest.raises(ValueError, match="exclude"):
        Gosselin2025Dataset(str(root), areas="IC", spec_backend="cochlear_model",
                            return_waveform=True, cache_dir=str(tmp_path))


def test_split_units_on_fake(release):
    root, _ = release
    st = gs.build_stim_table(root / "Sound Parameters.csv", root / "Soundset")
    units, strata = gsp.split_units(st, [["PT_50dB_8kHz", "PT_70dB_8kHz"], ["bird_50dB", "bird_70dB"]])
    u = dict(zip([m["name"] for m in st], units))
    assert u["PT_50dB_8kHz"] == u["PT_70dB_8kHz"]
    # the reconstruction is built from its components' audio: one unit
    assert u["bird_reconstructed"] == u["bird_Chirp_50to25kHz_0.02s_80dB"] == "decomp:bird"
    # the original clip shares no audio with them: it goes with its own level copy only
    assert u["bird_50dB"] == u["bird_70dB"] != u["bird_reconstructed"]
    assert u["bird_inverted50dB"] != u["bird_50dB"]
    stratum = dict(zip(units, strata))
    assert stratum["decomp:bird"] == "decomposition"
    assert stratum[u["bird_50dB"]] == "complex_sounds"


@pytest.mark.parametrize("seed", range(20))
def test_draw_split_invariants(release, seed):
    root, _ = release
    st = gs.build_stim_table(root / "Sound Parameters.csv", root / "Soundset")
    units, strata = gsp.split_units(st, [["PT_50dB_8kHz", "PT_70dB_8kHz"], ["bird_50dB", "bird_70dB"]])
    sp = gsp.draw_split(units, strata, seed, (0.7, 0.1, 0.2))
    allidx = sorted(sp["train"] + sp["val"] + sp["test"])
    assert allidx == list(range(len(st)))                          # a partition
    where = {i: k for k, v in sp.items() for i in v}
    for u in set(units):
        assert len({where[i] for i, x in enumerate(units) if x == u}) == 1
    assert gsp.draw_split(units, strata, seed, (0.7, 0.1, 0.2)) == sp   # deterministic


def test_group_split_same_across_areas(release, tmp_path):
    root, _ = release
    a = Gosselin2025Dataset(str(root), areas=("IC",), cache_dir=str(tmp_path)).group_split(seed=3)
    b = Gosselin2025Dataset(str(root), areas=("AC",), cache_dir=str(tmp_path)).group_split(seed=3)
    assert a == b


def test_best_freq_none_without_excitatory_tone_response():
    from deepSTRF.datasets.audio.gosselin2025 import _best_freq
    freqs = [2.0, 4.0, 8.0]
    assert _best_freq(np.array([0.1, 0.5, 0.2]), freqs) == 4.0
    assert _best_freq(np.array([0.0, 0.0, 0.0]), freqs) is None      # silent: no argmax default
    assert _best_freq(np.array([-0.2, -0.1, np.nan]), freqs) is None  # only suppression
    assert _best_freq(np.array([np.nan, 0.3, np.nan]), freqs) == 4.0


def test_default_dt_is_native_1ms_for_spikes(release, tmp_path):
    root, info = release
    ds = Gosselin2025Dataset(str(root), areas=("IC",), cache_dir=str(tmp_path))
    assert ds.dt == 1.0 and ds.responses[0][0].shape == (12, 900)
    assert ds.stims[0].shape == (1, 31, 900)
    assert int(ds.responses[2][1][0].argmax()) == 200 + 5 * 2 + 1     # the planted spike, in ms


def test_smooth_is_opt_in_for_spikes(release, tmp_path):
    root, _ = release
    raw = Gosselin2025Dataset(str(root), areas=("IC",), dt_ms=5, cache_dir=str(tmp_path))
    sm = Gosselin2025Dataset(str(root), areas=("IC",), dt_ms=5, smooth=True, cache_dir=str(tmp_path))
    r, q = raw.responses[0][0], sm.responses[0][0]
    assert q.shape == r.shape and not torch.equal(q, r)
    assert q[0].max() < r[0].max()                         # the single spike is spread out


# ------------------------------------------------- 0.1.2: fine input (AC), resampling
def test_ac_fine_input(release, tmp_path):
    import math
    from deepSTRF.datasets.audio import _trial_audio as ta
    root, _ = release
    ds = Gosselin2025Dataset(str(root), areas=("AC",), fine_dt_ms=5.0, cache_dir=str(tmp_path))
    T_fr = gs.AC_BINS
    n_fine = math.ceil(T_fr * gs.AC_DT_MS / 5.0 - 1e-9)
    assert ds.dt == gs.AC_DT_MS and ds.fine_dt == 5.0
    assert ds.stims[0].shape[-1] == n_fine
    ref = ta.logspec_trial(gs.load_wav_int16(gp.wav_dir(root), ds.stim_meta[0]["name"]), n_fine,
                           5.0, 2000.0, 64000.0, 6, gs.ONSET_SAMPLES)
    assert np.array_equal(ds.stims[0][0].numpy(), ref)
    W = ds.frame_pool_weights
    assert W.shape == (T_fr, n_fine) and W.dtype == torch.float32
    assert torch.allclose(W.sum(1), torch.ones(T_fr))
    for k in range(T_fr):                    # no fine bin starting at or after frame k's end (lookahead < one fine bin)
        late = torch.arange(n_fine) * 5.0 >= (k + 1) * gs.AC_DT_MS
        assert (W[k, late] == 0).all()


def test_waveform_resampled(release, tmp_path):
    import torchaudio
    root, _ = release
    nat = Gosselin2025Dataset(str(root), areas="IC", dt_ms=5, return_waveform=True,
                              cache_dir=str(tmp_path))
    res = Gosselin2025Dataset(str(root), areas="IC", dt_ms=5, return_waveform=True,
                              audio_fs=128000, cache_dir=str(tmp_path))
    assert res.audio_fs == 128000
    assert torch.equal(res.stims[0], torchaudio.functional.resample(nat.stims[0], 192000, 128000))
