"""``deepSTRF.utils`` — cross-cutting helpers.

For dataset-side helpers (``concat_neural_datasets``, ``neural_collate``,
``hanning_smooth``, ...) see :mod:`deepSTRF.utils.data`. For training
utilities (``Fitter``, ``set_random_seed``) see :mod:`deepSTRF.training`.
For shared notebook plotting (stim+response panels, PSTH-vs-prediction
overlays) see :mod:`deepSTRF.utils.plotting`.
"""

from .data import (
    concat_neural_datasets,
    frame_pool,
    hanning_smooth,
    neural_collate,
    ResponseSmoothingTransform,
)
from .plotting import (
    compare_wav2spec_to_groundtruth,
    plot_psth_vs_pred,
    plot_stim_with_response,
    plot_strf_grid,
)

__all__ = [
    "compare_wav2spec_to_groundtruth",
    "concat_neural_datasets",
    "frame_pool",
    "hanning_smooth",
    "neural_collate",
    "ResponseSmoothingTransform",
    "plot_psth_vs_pred",
    "plot_stim_with_response",
    "plot_strf_grid",
]
