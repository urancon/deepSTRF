"""CRCNS-AA2 loader: cell filters and artifact-cell exclusion.

The data tests need the unpacked AA2 archive: ``$AA2_DATA`` (the folder holding
``all_cells/``, ``all_stims/`` and the csv files) or the deepSTRF cache; they skip
otherwise.
"""
from __future__ import annotations

import csv
import inspect
import os

import pytest
import torch

from deepSTRF.datasets.audio.crcns_aa2 import ARTIFACT_CELLS, CRCNSAA2Dataset

ARTIFACT_BIRDS = sorted({c.split("_")[0] for c in ARTIFACT_CELLS})


def _aa2_path():
    p = os.environ.get("AA2_DATA")
    if p is None:
        from deepSTRF.utils.data_download import default_cache_dir
        p = str(default_cache_dir("AA2"))
    if not os.path.isdir(os.path.join(p, "all_cells")):
        pytest.skip("CRCNS-AA2 data missing (set $AA2_DATA)")
    return p


def test_artifact_cells_listed_and_dropped_by_default():
    assert len(ARTIFACT_CELLS) == len(set(ARTIFACT_CELLS)) == 11
    sig = inspect.signature(CRCNSAA2Dataset.__init__)
    assert sig.parameters["drop_artifact_cells"].default is True


def test_stim_class_filter_keeps_only_cells_with_that_class():
    # regression: the old filter removed cells while iterating and kept 119 cells
    # that never heard a songrip
    p = _aa2_path()
    ds = CRCNSAA2Dataset(path=p, areas="all", stimuli=("songrip",), dt_ms=10, smooth=False)
    assert all(os.path.isdir(os.path.join(p, "all_cells", m["cell_id"], "songrip")) for m in ds.nrn_meta)


def test_area_labels_follow_cells_under_animal_filter():
    # regression: the animal filter did not filter the area list (18/19 labels wrong)
    p = _aa2_path()
    region = {r[0]: r[1] for r in csv.reader(open(os.path.join(p, "cell_regions.csv")))}
    ds = CRCNSAA2Dataset(path=p, areas=("Field_L", "mld"), stimuli=("conspecific",),
                         animals=["blabla1904", "pupu1203", "oo1220"], dt_ms=10, smooth=False)
    assert len(ds.nrn_meta) > 0
    assert all(m["area"] == region[m["cell_id"]] for m in ds.nrn_meta)


def test_artifact_cells_excluded_and_no_bursts_left():
    p = _aa2_path()
    kw = dict(path=p, areas="all", animals=ARTIFACT_BIRDS, dt_ms=5, smooth=False)
    raw = CRCNSAA2Dataset(drop_artifact_cells=False, **kw)
    assert set(ARTIFACT_CELLS) <= {m["cell_id"] for m in raw.nrn_meta}
    ds = CRCNSAA2Dataset(**kw)
    assert not set(ARTIFACT_CELLS) & {m["cell_id"] for m in ds.nrn_meta}
    assert len(ds.nrn_meta) == len(raw.nrn_meta) - len(ARTIFACT_CELLS)
    peak = max(float(torch.nan_to_num(r, nan=0.0).max()) for row in ds.responses for r in row)
    assert peak < 10, f"a remaining cell still has {peak} spikes in one 5-ms bin"


def _toy_cells(root, layout):
    """``layout``: {cell: {class: [wav, ...]}} -> all_cells/<cell>/<class>/stimK files."""
    for cell, classes in layout.items():
        for cls, wavs in classes.items():
            d = root / cell / cls
            d.mkdir(parents=True)
            for k, w in enumerate(wavs, 1):
                (d / f"stim{k}").write_text(w + "\n")
    return str(root) + "/"


def test_stim_ids_one_class_per_wav(tmp_path):
    """A wav filed under two class folders (as in rr3334_2_B / pupu0333_1_B) is listed once,
    under its class in stim_data.csv; a wav the csv does not class keeps its folder."""
    from deepSTRF.datasets.audio.crcns_aa2 import get_stim_ids_from_folders
    cells = _toy_cells(tmp_path, {
        "a_1_A": {"songrip": ["r1.wav", "r2.wav"], "conspecific": ["s1.wav", "s2.wav"]},
        "b_1_B": {"songrip": ["r1.wav", "r2.wav"], "conspecific": ["s1.wav", "r1.wav", "r2.wav"]},
        "c_1_A": {"conspecific": ["x.wav"]},
    })
    classes = {"r1.wav": "songrip", "r2.wav": "songrip", "s1.wav": "conspecific",
               "s2.wav": "conspecific", "x.wav": "unknown"}
    d = get_stim_ids_from_folders(cells, wav_classes=classes)
    assert d["songrip"] == ["r1.wav", "r2.wav"]
    assert d["conspecific"] == ["s1.wav", "s2.wav", "x.wav"]
    assert d["flatrip"] == []
    # a wav found only in the wrong folder still goes to its csv class
    cells2 = _toy_cells(tmp_path / "two", {"d_1_A": {"conspecific": ["r9.wav"]}})
    d2 = get_stim_ids_from_folders(cells2, wav_classes={"r9.wav": "songrip"})
    assert d2 == {"songrip": ["r9.wav"], "flatrip": [], "conspecific": []}


def test_no_duplicate_stimuli():
    """Every wav appears once (12 song ripples used to be listed twice, see README)."""
    ds = CRCNSAA2Dataset(path=_aa2_path(), areas=("Field_L", "mld", "OV", "CM", "None"))
    names = [m["name"] for m in ds.stim_meta]
    assert len(names) == len(set(names)) == 105
    types = [m["type"] for m in ds.stim_meta]
    assert (types.count("conspecific"), types.count("songrip"), types.count("flatrip")) == (60, 25, 20)
