"""Performance metrics for deepSTRF: NaN-aware, eval-only, reduction over neurons.

See ``docs/_source/md/metrics_paradigm.md`` for the design rationale, shape
conventions, NaN handling, and per-metric formulas.
"""

from __future__ import annotations

import itertools
import math
import warnings
from typing import Optional, Tuple

import numpy as np
import scipy.signal
import torch

from deepSTRF.metrics._masking import (
    collapse_to_psth_if_needed,
    reduce_over_neurons,
    resolve_mask,
)

_EPS = 1e-12


# -----------------------------------------------------------------------------
# Shape and helper utilities
# -----------------------------------------------------------------------------


def _check_pred_gt(pred: torch.Tensor, gt: torch.Tensor) -> None:
    if pred.shape != gt.shape:
        raise ValueError(
            f"pred shape {tuple(pred.shape)} must equal gt shape {tuple(gt.shape)}"
        )
    if pred.dim() != 4:
        raise ValueError(
            f"expected 4-D tensors (B, N, R, T), got {pred.dim()}"
        )


def _check_responses(responses: torch.Tensor) -> None:
    if responses.dim() != 4:
        raise ValueError(
            f"expected responses with 4 dims (B, N, R, T), got {responses.dim()}"
        )


def _pearson_1d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pearson correlation between two 1-D tensors. NaN if either has zero variance."""
    x_c = x - x.mean()
    y_c = y - y.mean()
    num = (x_c * y_c).sum()
    den = torch.sqrt((x_c * x_c).sum() * (y_c * y_c).sum())
    if den.item() < _EPS:
        return x.new_full((), float("nan"))
    return num / den


def _all_half_splits(R: int):
    """Every split of ``range(R)`` into two halves of ``R // 2``, each unordered pair once.

    With odd ``R`` each split leaves one repeat out, and every repeat takes its turn.
    """
    h = R // 2
    for j in (range(R) if R % 2 else [None]):
        rest = [i for i in range(R) if i != j]
        for others in itertools.combinations(rest[1:], h - 1):
            a = (rest[0],) + others
            yield a, tuple(i for i in rest if i not in a)


def _split_half_rho(sub: torch.Tensor, max_iters: int, seed: int = 0) -> Optional[torch.Tensor]:
    """Mean split-half correlation of one ``(R_v, T_v)`` block (``R_v >= 2``).

    Each split puts ``R_v // 2`` repeats in each half (odd ``R_v``: one repeat left out).
    When there are at most ``max_iters`` distinct splits, all of them are used, so the
    result does not depend on the order of the repeats. Otherwise ``max_iters`` random
    splits are drawn (seeded, so the result is reproducible); the splits are never
    enumerated, so memory stays ``O(max_iters * R_v * T_v)`` whatever ``R_v``.

    Returns None when the block is constant (e.g. a stimulus to which the cell
    never fired): no split carries information, so the caller drops the block
    from its average. A split whose half-average is constant while the block is
    not (one half fired, the other never did) counts as ``rho = 0``: it is
    evidence of unreliability, so leaving it out would overestimate CCmax.
    """
    if bool((sub == sub.reshape(-1)[0]).all()):
        return None
    R_v = sub.shape[0]
    h = R_v // 2
    if h == 0 or max_iters < 1:
        return None
    n_all = math.comb(R_v, h) // 2 if R_v % 2 == 0 else R_v * (math.comb(2 * h, h) // 2)
    if n_all <= max_iters:
        pairs = list(_all_half_splits(R_v))
        idx_a = torch.tensor([a for a, _ in pairs], device=sub.device)
        idx_b = torch.tensor([b for _, b in pairs], device=sub.device)
    else:
        g = torch.Generator().manual_seed(seed)
        perm = torch.rand(max_iters, R_v, generator=g).argsort(dim=1).to(sub.device)
        idx_a, idx_b = perm[:, :h], perm[:, h:2 * h]
    first = sub[idx_a].mean(dim=1)                                  # (n_splits, T_v)
    second = sub[idx_b].mean(dim=1)
    fc = first - first.mean(dim=1, keepdim=True)
    sc = second - second.mean(dim=1, keepdim=True)
    num = (fc * sc).sum(dim=1)
    den = torch.sqrt((fc * fc).sum(dim=1) * (sc * sc).sum(dim=1))
    r = torch.where(den < _EPS, torch.zeros_like(num), num / den.clamp(min=_EPS))
    return torch.nan_to_num(r, nan=0.0).mean()


def _spearman_brown_ccmax(rho_half: torch.Tensor, R: int) -> torch.Tensor:
    """CCmax of the ``R``-repeat PSTH from the mean correlation of two ``R // 2``-repeat halves.

    Generalised Spearman-Brown: the half PSTHs carry noise ``NP / h`` and the full PSTH
    ``NP / R``, so ``CCmax^2 = rho / (rho + (h / R) (1 - rho))``. Even ``R`` gives the usual
    ``sqrt(2 rho / (1 + rho))``; odd ``R`` credits the repeat each split leaves out.
    """
    c = (R // 2) / R
    return torch.sqrt(rho_half / (rho_half + c * (1 - rho_half)))


# -----------------------------------------------------------------------------
# Public: prediction-vs-PSTH metrics
# -----------------------------------------------------------------------------


@torch.no_grad()
def corrcoef(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Pearson correlation per neuron over flattened valid (B, T) positions.

    See ``metrics_paradigm.md`` §6.3.

    Parameters
    ----------
    pred : torch.Tensor
        Prediction of shape ``(B, N, 1, T)``.
    gt : torch.Tensor
        Pre-computed PSTH ``(B, N, 1, T)`` or raw responses ``(B, N, R, T)``
        with ``R > 1`` (collapsed to PSTH via ``nanmean(dim=2, keepdim=True)``
        first). May contain NaN.
    mask : torch.Tensor, optional
        Bool tensor broadcastable to ``(B, N, 1, T)``. If None, defaults to
        ``~gt.isnan()``; if provided, REPLACES the NaN-derived mask.
    reduction : {'none', 'mean', 'sum'}, default 'mean'
        Reduction over the neuron axis.

    Returns
    -------
    torch.Tensor
        Shape ``(N,)`` if ``reduction='none'``, otherwise a scalar. Neurons
        with fewer than 2 valid positions or zero variance yield NaN.
    """
    gt = collapse_to_psth_if_needed(gt)
    _check_pred_gt(pred, gt)
    valid = resolve_mask(gt, mask)
    N = pred.shape[1]
    nan = pred.new_full((), float("nan"))
    out = []
    for n in range(N):
        v_n = valid[:, n, ...]
        if int(v_n.sum().item()) < 2:
            out.append(nan)
            continue
        p_n = pred[:, n, ...][v_n]
        g_n = gt[:, n, ...][v_n]
        out.append(_pearson_1d(p_n, g_n))
    return reduce_over_neurons(torch.stack(out), reduction)


@torch.no_grad()
def fve(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Fraction of variance explained (R²) per neuron, over flattened valid positions.

    ``FVE_n = 1 - SS_res / SS_tot`` where ``SS_tot`` is the variance of ``gt``
    only. Negative when the prediction is worse than predicting the mean.

    Parameters
    ----------
    pred : torch.Tensor
        Prediction of shape ``(B, N, 1, T)``.
    gt : torch.Tensor
        Pre-computed PSTH ``(B, N, 1, T)`` or raw responses ``(B, N, R, T)``
        with ``R > 1`` (collapsed to PSTH via ``nanmean(dim=2, keepdim=True)``
        first). May contain NaN.
    mask : torch.Tensor, optional
        Bool tensor broadcastable to ``(B, N, 1, T)``. If None, defaults to
        ``~gt.isnan()``; if provided, REPLACES the NaN-derived mask.
    reduction : {'none', 'mean', 'sum'}, default 'mean'
        Reduction over the neuron axis.

    Returns
    -------
    torch.Tensor
        Shape ``(N,)`` if ``reduction='none'``, otherwise a scalar. Neurons
        with fewer than 2 valid positions or zero target variance yield NaN.
    """
    gt = collapse_to_psth_if_needed(gt)
    _check_pred_gt(pred, gt)
    valid = resolve_mask(gt, mask)
    N = pred.shape[1]
    nan = pred.new_full((), float("nan"))
    out = []
    for n in range(N):
        v_n = valid[:, n, ...]
        if int(v_n.sum().item()) < 2:
            out.append(nan)
            continue
        p_n = pred[:, n, ...][v_n]
        g_n = gt[:, n, ...][v_n]
        ss_res = ((p_n - g_n) ** 2).sum()
        ss_tot = ((g_n - g_n.mean()) ** 2).sum()
        if ss_tot.item() < _EPS:
            out.append(nan)
            continue
        out.append(1.0 - ss_res / ss_tot)
    return reduce_over_neurons(torch.stack(out), reduction)


# -----------------------------------------------------------------------------
# Public: Sahani–Linden signal/noise/SNR (responses-only)
# -----------------------------------------------------------------------------


def _per_stim_sp_np(
    responses_b: torch.Tensor,
    valid_b: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-stim SP, NP, and valid-time-count, all shape ``(N,)``.

    Behaviour-preserving extraction of the inner per-``(stim, neuron)`` loop
    from :func:`_sahani_linden_per_neuron` — exposes a stim-streaming entry
    point so callers can accumulate length-weighted partial sums without
    pre-building an ``(S, N, R_max, T_max)`` padded tensor (see
    :meth:`NeuralDataset.compute_neuron_quality`).

    Parameters
    ----------
    responses_b : torch.Tensor
        Per-stim responses, shape ``(N, R, T)``. Invalid entries flagged via
        ``valid_b`` (NaN sentinels or an explicit mask).
    valid_b : torch.Tensor
        Bool mask of the same shape as ``responses_b``.

    Returns
    -------
    sp_b, np_b : torch.Tensor
        ``(N,)`` per-neuron SP / NP for this stim. ``NaN`` for neurons that
        don't qualify (``R_v < 2`` or ``T_v < 2``).
    Tv_b : torch.Tensor
        ``(N,)`` per-neuron valid-time-bin count. ``0`` for non-qualifying
        neurons — used as the weight in length-weighted aggregation.
    """
    if responses_b.dim() != 3:
        raise ValueError(
            f"_per_stim_sp_np expects (N, R, T), got {tuple(responses_b.shape)}"
        )
    N, _, _ = responses_b.shape
    nan = responses_b.new_full((), float("nan"))
    zero = responses_b.new_zeros(())
    sp_out = []
    np_out = []
    tv_out = []
    for n in range(N):
        v_n = valid_b[n]                              # (R, T)
        valid_repeats = v_n.any(dim=-1)               # (R,)
        valid_time = v_n.any(dim=0)                   # (T,)
        R_v = int(valid_repeats.sum().item())
        T_v = int(valid_time.sum().item())
        if R_v < 2 or T_v < 2:
            sp_out.append(nan)
            np_out.append(nan)
            tv_out.append(zero)
            continue
        sub = responses_b[n][valid_repeats][:, valid_time]   # (R_v, T_v)
        psth = sub.mean(dim=0)                                # (T_v,)
        var_psth = psth.var(unbiased=True)                    # scalar
        tp = sub.var(dim=-1, unbiased=True).mean()            # scalar
        sp = (R_v * var_psth - tp) / (R_v - 1)
        sp_out.append(sp)
        np_out.append(tp - sp)
        tv_out.append(responses_b.new_tensor(float(T_v)))
    return torch.stack(sp_out), torch.stack(np_out), torch.stack(tv_out)


@torch.no_grad()
def _between_stim_sums(responses: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    """Per-neuron running sums for the between-stimulus signal power, over a batch.

    ``responses`` ``(B, N, R, T)``, NaN = invalid. For each qualifying ``(stim, neuron)``
    cell (same rule as :func:`_per_stim_sp_np`: >= 2 valid repeats and >= 2 valid bins),
    with ``T_b`` valid bins, ``m_b`` the mean of its PSTH and ``v_b`` the noise variance of
    ``m_b`` (variance of the per-repeat means over the stim's own ``R_b`` repeats, / ``R_b``),
    returns the float64 ``(N,)`` sums ``(sum T_b, sum T_b m_b, sum T_b m_b^2, sum T_b v_b,
    sum T_b^2 v_b)``. Repeat counts may differ between stimuli.
    """
    v = ~responses.isnan()
    vr = v.any(dim=-1)                                     # (B, N, R)
    vt = v.any(dim=-2)                                     # (B, N, T)
    Rv, Tv = vr.sum(-1).double(), vt.sum(-1).double()      # (B, N)
    ok = (Rv >= 2) & (Tv >= 2)
    x = responses.double()
    m = torch.nanmean(torch.nanmean(x, dim=-2), dim=-1)    # PSTH mean over valid bins
    mr = torch.nanmean(x, dim=-1)                          # (B, N, R) per-repeat means
    mr_c = torch.where(vr, mr - torch.nanmean(mr, dim=-1, keepdim=True), torch.zeros_like(mr))
    var_m = (mr_c ** 2).sum(-1) / (Rv - 1).clamp(min=1) / Rv.clamp(min=1)
    zero = torch.zeros_like(Tv)
    T = torch.where(ok, Tv, zero)
    m = torch.where(ok, m, zero)
    var_m = torch.where(ok, var_m, zero)
    return T.sum(0), (T * m).sum(0), (T * m * m).sum(0), (T * var_m).sum(0), (T * T * var_m).sum(0)


def _between_stim_sp(W, S1, S2, Sv, Sv2) -> torch.Tensor:
    """Noise-corrected, length-weighted variance of the per-stimulus means (``(N,)``).

    With ``w_b = T_b / W``: ``sum_b w_b (m_b - m)^2 - sum_b w_b (1 - w_b) v_b``, where ``m``
    is the length-weighted mean of the ``m_b``. The first term is the between-stimulus part of
    the PSTH variance over the concatenated stimuli; the second removes its expected noise.
    Added to the length-weighted per-stimulus SP, it gives the signal power of the
    concatenated series, the one ``cov(pred, psth)`` and ``var(pred)`` are computed on.
    """
    Wc = W.clamp(min=1)
    mean = S1 / Wc
    return torch.where(W > 0, S2 / Wc - mean ** 2 - (Sv / Wc - Sv2 / Wc ** 2),
                       torch.zeros_like(W))


def _concat_sp(sum_w: torch.Tensor, sum_w_sp: torch.Tensor, sum_sp: torch.Tensor,
               btw: Tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Signal power of the concatenated stimuli, ``(N,)``, ddof = 1 over all ``W`` valid bins.

    ``sum_w = sum_b T_b``, ``sum_w_sp = sum_b T_b SP_b`` and ``sum_sp = sum_b SP_b`` over the
    qualifying (stim, neuron) cells; ``btw`` the :func:`_between_stim_sums`. The ddof = 1
    variance over the concatenation splits exactly as
    ``(W - 1) var = sum_b (T_b - 1) var_b + sum_b T_b (m_b - m)^2``, so the per-stimulus SP
    (computed with ddof = 1 over its own ``T_b`` bins) is weighted by ``T_b - 1``, and the
    between-stimulus term by ``W``, both over ``W - 1``. With equal repeats this matches
    Schoppe et al. 2016 on the concatenated responses in expectation (weighting by ``T_b``
    instead biases cc_norm down by about ``(1 - between share) / (2 T)``, ~1 % on 20-bin clips).
    """
    W = sum_w.double()
    within = sum_w_sp.double() - sum_sp.double()                    # sum_b (T_b - 1) SP_b
    sp = (within + W * _between_stim_sp(*btw)) / (W - 1).clamp(min=1)
    return torch.where(W > 1, sp, torch.full_like(sp, float("nan")))


def _sahani_linden_per_neuron(
    responses: torch.Tensor,
    valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (SP, NP) per neuron, both shape ``(N,)``.

    Per-stimulus computation, then **length-weighted** average across stims:

        SP_n = sum_b ( T_b · SP_{b,n} ) / sum_b T_b

    where ``T_b`` is the number of valid time bins for stim ``b``. This matches
    the natural sample-count weighting of ``cov`` and ``var`` over the
    concatenated ``(b, t)`` time series in ``corrcoef`` / ``normalized_corrcoef``,
    so long stims drive the SP estimate proportionally to their information
    content (the BLUE estimator under the assumption that each per-stim
    ``SP_{b,n}`` is unbiased — see ``metrics_paradigm.md`` §6.5).

    A given ``(b, n)`` cell is included iff it has ≥ 2 valid repeats and ≥ 2
    valid time bins. Cells that have no qualifying stim get NaN.

    Thin wrapper over :func:`_per_stim_sp_np`: loops over the batch axis and
    accumulates per-neuron length-weighted partial sums. The streaming-friendly
    helper is the underscore-prefixed per-stim variant — callers handling
    large datasets should use it directly to avoid pre-padding ``(S, N,
    R_max, T_max)`` in memory.
    """
    B, N, _, _ = responses.shape
    nan = responses.new_full((), float("nan"))
    sum_w = responses.new_zeros(N)
    sum_w_sp = responses.new_zeros(N)
    sum_w_np = responses.new_zeros(N)
    for b in range(B):
        sp_b, np_b, tv_b = _per_stim_sp_np(responses[b], valid[b])
        contrib = tv_b > 0
        if not bool(contrib.any()):
            continue
        # tv_b is 0 for non-qualifying neurons → masked multiplications stay 0
        # whether sp_b/np_b are NaN there or not; explicit `where` avoids the
        # 0 * NaN = NaN trap.
        sum_w = sum_w + tv_b
        sum_w_sp = sum_w_sp + torch.where(contrib, tv_b * sp_b, sum_w_sp.new_zeros(()))
        sum_w_np = sum_w_np + torch.where(contrib, tv_b * np_b, sum_w_np.new_zeros(()))
    qualifying = sum_w > 0
    sp_out = torch.where(qualifying, sum_w_sp / sum_w.clamp(min=1), nan.expand(N))
    np_out = torch.where(qualifying, sum_w_np / sum_w.clamp(min=1), nan.expand(N))
    return sp_out, np_out


@torch.no_grad()
def signal_power(
    responses: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Sahani-Linden signal power per neuron.

    Computed per-stimulus (with the per-stim valid repeat count) then
    length-weighted across stimuli. Cells without any qualifying stim —
    needs ≥ 2 valid repeats and ≥ 2 valid time bins — return NaN.

    Parameters
    ----------
    responses : torch.Tensor
        Raw responses of shape ``(B, N, R, T)``. NaN marks missing repeats /
        time bins.
    mask : torch.Tensor, optional
        Bool tensor broadcastable to ``responses``. If None, defaults to
        ``~responses.isnan()``; if provided, REPLACES the NaN-derived mask.
    reduction : {'none', 'mean', 'sum'}, default 'mean'
        Reduction over the neuron axis.

    Returns
    -------
    torch.Tensor
        Shape ``(N,)`` if ``reduction='none'``, otherwise a scalar.
    """
    _check_responses(responses)
    valid = resolve_mask(responses, mask)
    sp, _ = _sahani_linden_per_neuron(responses, valid)
    return reduce_over_neurons(sp, reduction)


@torch.no_grad()
def noise_power(
    responses: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Sahani-Linden noise power per neuron (``NP = TP - SP``).

    Parameters
    ----------
    responses : torch.Tensor
        Raw responses of shape ``(B, N, R, T)``. NaN marks missing repeats /
        time bins.
    mask : torch.Tensor, optional
        Bool tensor broadcastable to ``responses``. If None, defaults to
        ``~responses.isnan()``; if provided, REPLACES the NaN-derived mask.
    reduction : {'none', 'mean', 'sum'}, default 'mean'
        Reduction over the neuron axis.

    Returns
    -------
    torch.Tensor
        Shape ``(N,)`` if ``reduction='none'``, otherwise a scalar.
    """
    _check_responses(responses)
    valid = resolve_mask(responses, mask)
    _, np_ = _sahani_linden_per_neuron(responses, valid)
    return reduce_over_neurons(np_, reduction)


@torch.no_grad()
def snr(
    responses: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Signal-to-noise ratio per neuron (``SNR = SP / NP``).

    Parameters
    ----------
    responses : torch.Tensor
        Raw responses of shape ``(B, N, R, T)``. NaN marks missing repeats /
        time bins.
    mask : torch.Tensor, optional
        Bool tensor broadcastable to ``responses``. If None, defaults to
        ``~responses.isnan()``; if provided, REPLACES the NaN-derived mask.
    reduction : {'none', 'mean', 'sum'}, default 'mean'
        Reduction over the neuron axis.

    Returns
    -------
    torch.Tensor
        Shape ``(N,)`` if ``reduction='none'``, otherwise a scalar. Noiseless
        cells (``NP ≈ 0``) yield ``+inf``; the caller decides whether to filter.
    """
    _check_responses(responses)
    valid = resolve_mask(responses, mask)
    sp, np_ = _sahani_linden_per_neuron(responses, valid)
    out = sp / np_.clamp(min=_EPS)
    return reduce_over_neurons(out, reduction)


# -----------------------------------------------------------------------------
# Public: noise-corrected prediction correlation
# -----------------------------------------------------------------------------


def _per_stim_ccmax(
    responses_b: torch.Tensor,
    valid_b: torch.Tensor,
    max_iters: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-stim CCmax + valid-time-count, both shape ``(N,)``.

    Behaviour-preserving extraction of the inner per-``(stim, neuron)`` loop
    from :func:`_ccmax_per_neuron`. Returns ``T_v = 0`` for any neuron that
    doesn't contribute on this stim — both the ``R_v < 2 / T_v < 2``
    structural skip and the ``ρ_half ≤ 0`` "too noisy to estimate" skip
    collapse to zero weight in the streaming aggregator.

    Parameters
    ----------
    responses_b : torch.Tensor
        Per-stim responses, shape ``(N, R, T)``.
    valid_b : torch.Tensor
        Bool mask of the same shape as ``responses_b``.
    max_iters : int
        Cap on random half-splits per neuron (``C(R, R/2)`` blows up
        quickly).

    Returns
    -------
    ccmax_b : torch.Tensor
        ``(N,)`` per-neuron CCmax for this stim. ``NaN`` for neurons that
        don't qualify or where ``ρ_half ≤ 0``.
    Tv_b : torch.Tensor
        ``(N,)`` per-neuron valid-time-bin count. ``0`` for non-contributing
        neurons — use as the streaming weight.
    """
    if responses_b.dim() != 3:
        raise ValueError(
            f"_per_stim_ccmax expects (N, R, T), got {tuple(responses_b.shape)}"
        )
    N, _, _ = responses_b.shape
    nan = responses_b.new_full((), float("nan"))
    zero = responses_b.new_zeros(())
    cc_out = []
    tv_out = []
    for n in range(N):
        v_n = valid_b[n]
        valid_repeats = v_n.any(dim=-1)
        valid_time = v_n.any(dim=0)
        R_v = int(valid_repeats.sum().item())
        T_v = int(valid_time.sum().item())
        if R_v < 2 or T_v < 2:
            cc_out.append(nan)
            tv_out.append(zero)
            continue
        sub = responses_b[n][valid_repeats][:, valid_time]
        rho_half = _split_half_rho(sub, max_iters)
        if rho_half is None:
            # constant block (e.g. silent stimulus): CCmax undefined, drop from the average
            cc_out.append(nan)
            tv_out.append(zero)
            continue
        if rho_half.item() <= 0:
            # too noisy to estimate ceiling; drop this stim from the weighted avg
            cc_out.append(nan)
            tv_out.append(zero)
            continue
        cc_out.append(_spearman_brown_ccmax(rho_half, R_v))
        tv_out.append(responses_b.new_tensor(float(T_v)))
    return torch.stack(cc_out), torch.stack(tv_out)


def _ccmax_per_neuron(
    responses: torch.Tensor,
    valid: torch.Tensor,
    max_iters: int,
) -> torch.Tensor:
    """Per-neuron CCmax (Hsu / Spearman-Brown), length-weighted across stims.

    Same length-weighting convention as ``_sahani_linden_per_neuron``: each
    per-stim CCmax_{b,n} is weighted by ``T_b`` (its valid time count) so that
    long stims drive the ceiling estimate more than short ones, matching the
    natural sample weighting of ``corrcoef`` over the concatenated time axis.
    Per-stim cells with ``ρ_half ≤ 0`` are dropped (NaN-skip in the weighted
    average). Cells with no qualifying stim get NaN.

    Thin wrapper over :func:`_per_stim_ccmax`. See
    :func:`_sahani_linden_per_neuron` for the equivalent SP/NP streaming
    rationale.
    """
    B, N, _, _ = responses.shape
    nan = responses.new_full((), float("nan"))
    sum_w = responses.new_zeros(N)
    sum_w_cc = responses.new_zeros(N)
    for b in range(B):
        cc_b, tv_b = _per_stim_ccmax(responses[b], valid[b], max_iters=max_iters)
        contrib = tv_b > 0
        if not bool(contrib.any()):
            continue
        sum_w = sum_w + tv_b
        sum_w_cc = sum_w_cc + torch.where(contrib, tv_b * cc_b, sum_w_cc.new_zeros(()))
    qualifying = sum_w > 0
    return torch.where(qualifying, sum_w_cc / sum_w.clamp(min=1), nan.expand(N))


@torch.no_grad()
def _pooled_ccmax_per_neuron(
    responses: torch.Tensor,
    max_iters: int,
    seed: int = 0,
) -> torch.Tensor:
    """Per-neuron CCmax (Hsu / Spearman-Brown) over the concatenated stimuli, ``(N,)``.

    Each iteration splits every stimulus's own valid repeats at random into two halves of
    ``R_b // 2`` repeats (one repeat left out when ``R_b`` is odd), builds the two half
    PSTHs, and correlates them over all valid ``(stim, time)`` bins, as ``corrcoef`` does
    for the prediction. ``CCmax = sqrt(2 rho / (1 + rho))`` with ``rho`` the mean over
    iterations, stepped up to the full PSTH with a generalised Spearman-Brown (each stimulus
    with its own repeat count, odd counts and single-repeat stimuli included; assumes the
    per-trial noise variance is the same across stimuli). Stimuli with fewer than 2 valid repeats or bins are
    left out. A split with one constant half counts as ``rho = 0``; a neuron whose halves
    are always both constant (silent), or with ``rho <= 0``, gets NaN.

    ``responses`` ``(B, N, R, T)``, NaN = invalid. Deterministic (``seed``).
    """
    B, N, R, T = responses.shape
    g = torch.Generator().manual_seed(seed)
    x = responses.double()
    v = ~x.isnan()
    vr = v.any(dim=-1)                                                # (B, N, R)
    Rv = vr.sum(-1)                                                   # (B, N)
    ok_bt = (Rv >= 2) & (v.any(dim=-2).sum(-1) >= 2)                  # (B, N)
    xz = torch.nan_to_num(x, nan=0.0)
    half = (Rv // 2).unsqueeze(-1)                                    # (B, N, 1)
    acc = torch.zeros(max_iters, 6, N, dtype=torch.float64)          # n, a, b, aa, bb, ab
    for i in range(max_iters):
        keys = torch.rand(B, N, R, generator=g, dtype=torch.float64) + 2.0 * (~vr)
        rank = keys.argsort(dim=-1).argsort(dim=-1)                   # valid repeats first
        m1 = (rank < half).unsqueeze(-1) & v
        m2 = ((rank >= half) & (rank < 2 * half)).unsqueeze(-1) & v
        c1, c2 = m1.sum(-2), m2.sum(-2)                               # (B, N, T)
        a = (xz * m1).sum(-2) / c1.clamp(min=1)
        b = (xz * m2).sum(-2) / c2.clamp(min=1)
        use = (c1 > 0) & (c2 > 0) & ok_bt.unsqueeze(-1)
        a, b, u = a * use, b * use, use.double()
        for k, s in enumerate((u, a, b, a * a, b * b, a * b)):
            acc[i, k] = s.sum(dim=(0, 2))
    n, sa, sb, saa, sbb, sab = acc.unbind(1)                         # (iters, N)
    n1 = n.clamp(min=1)
    va, vb = saa - sa ** 2 / n1, sbb - sb ** 2 / n1
    cov = sab - sa * sb / n1
    const_a, const_b = va <= _EPS * n1, vb <= _EPS * n1
    rho_i = torch.where(const_a | const_b, torch.zeros_like(cov),
                        cov / torch.sqrt((va * vb).clamp(min=_EPS)))
    informative = (n >= 2) & ~(const_a & const_b)
    k = informative.sum(0)
    rho = torch.where(k > 0, (rho_i * informative).sum(0) / k.clamp(min=1),
                      torch.full((N,), float("nan"), dtype=torch.float64))
    # Generalised Spearman-Brown. The half PSTHs hold h_b = R_b // 2 repeats of each split
    # stimulus, the PSTH the prediction is scored against holds all R_b (odd R_b: one more
    # than 2 h_b; R_b = 1 stimuli: not split at all). With the noise variance per trial the
    # same across stimuli, rho = SP / (SP + NP_half) and the PSTH noise is NP = c * NP_half,
    # c = mean over PSTH bins of 1 / R_b divided by mean over split bins of 1 / h_b, so
    # CCmax^2 = SP / (SP + NP) = rho / (rho + c (1 - rho)). Even R_b everywhere: c = 1/2,
    # the usual sqrt(2 rho / (1 + rho)).
    Tv = v.any(dim=-2).sum(-1).double()                               # (B, N)
    Rd = Rv.double()
    in_psth = (Rv >= 1) & (Tv >= 1)
    inv_full = torch.where(in_psth, Tv / Rd.clamp(min=1), torch.zeros_like(Tv)).sum(0) / \
        torch.where(in_psth, Tv, torch.zeros_like(Tv)).sum(0).clamp(min=1)
    hb = (Rv // 2).double()
    inv_half = torch.where(ok_bt, Tv / hb.clamp(min=1), torch.zeros_like(Tv)).sum(0) / \
        torch.where(ok_bt, Tv, torch.zeros_like(Tv)).sum(0).clamp(min=1)
    c = inv_full / inv_half.clamp(min=_EPS)
    ccmax = torch.where(rho > 0, torch.sqrt(rho / (rho + c * (1 - rho)).clamp(min=_EPS)),
                        torch.full_like(rho, float("nan")))
    return ccmax.to(responses.dtype)


def _warn_raw_fallback(n_single: int, n_total: int) -> None:
    """Warn that ``n_single`` neurons got the raw cc because no noise ceiling can be estimated."""
    if n_single > 0:
        warnings.warn(
            f"cc_norm: {n_single} of {n_total} neurons have no stimulus with >= 2 repeats, so no "
            f"noise ceiling can be estimated; their value is the raw cc (CCmax taken as 1).",
            UserWarning, stacklevel=4)   # helper -> metric -> torch.no_grad wrapper -> caller


@torch.no_grad()
def normalized_corrcoef(
    pred: torch.Tensor,
    responses: torch.Tensor,
    method: str = "schoppe",
    mask: Optional[torch.Tensor] = None,
    reduction: str = "mean",
    ccmax_iters: int = 126,
    sp_rel_threshold: float = 1e-6,
) -> torch.Tensor:
    """Noise-corrected correlation coefficient per neuron.

    See ``metrics_paradigm.md`` §6.4.

    Parameters
    ----------
    pred : torch.Tensor
        Prediction of shape ``(B, N, 1, T)`` (the model-output convention;
        the R-axis must be 1).
    responses : torch.Tensor
        Raw responses ``(B, N, R, T)``. The PSTH is formed internally via
        ``nanmean(dim=2, keepdim=True)``; the noise ceiling uses the full
        repeat axis. May contain NaN.
    method : {'schoppe', 'hsu'}, default 'schoppe'
        ``'schoppe'`` divides by ``sqrt(var(pred) · SP)`` (Schoppe et al.
        2016), with SP the signal power of the concatenated stimuli: the
        length-weighted per-stimulus SP plus the noise-corrected variance of
        the stimuli's mean responses (``metrics_paradigm.md`` §6.4); ``'hsu'`` divides the raw Pearson by ``CCmax``
        (Hsu/Spearman-Brown).
    mask : torch.Tensor, optional
        Bool tensor broadcastable to the PSTH ``(B, N, 1, T)``. If None,
        defaults to ``~psth.isnan()``; if provided, REPLACES the NaN-derived
        mask.
    reduction : {'none', 'mean', 'sum'}, default 'mean'
        Reduction over the neuron axis.
    ccmax_iters : int, default 126
        Number of random half-splits for the ``'hsu'`` CCmax. Each split
        halves every stimulus's own repeats, and the half PSTHs are
        correlated over the concatenated stimuli, like the raw cc. A split
        whose half-average is constant while the other half is not counts
        as ``rho = 0``; a neuron that never fired gets NaN.
    sp_rel_threshold : float, default 1e-6
        ``'schoppe'`` only. The signal power is a difference of two nearly
        equal terms, so for a (nearly) silent neuron rounding can leave a
        tiny positive SP and the division by ``sqrt(SP)`` explodes. A neuron
        whose SP is at most ``sp_rel_threshold * (SP + NP)`` (``SP + NP`` =
        the mean single-trial variance) is treated as having no signal and
        gets NaN. Set to 0 for the plain ``SP > 0`` test.

    Returns
    -------
    torch.Tensor
        Shape ``(N,)`` if ``reduction='none'``, otherwise a scalar. In the
        A neuron with no stimulus of at least 2 repeats has no noise-ceiling
        estimate: it gets the raw ``corrcoef(pred, psth)`` (CCmax taken as 1,
        the conservative choice), and a ``UserWarning`` gives how many neurons
        this applies to. The single-trial case (``R = 1`` everywhere) is the
        extreme of this.

    Raises
    ------
    ValueError
        If ``method`` is not ``'schoppe'`` or ``'hsu'``, or if the input
        shapes are inconsistent.
    """
    if pred.dim() != 4 or responses.dim() != 4:
        raise ValueError(
            f"pred and responses must be 4-D, got {pred.dim()} and "
            f"{responses.dim()}"
        )
    if pred.shape[2] != 1:
        raise ValueError(
            f"pred R-axis must be 1 (model output convention), got "
            f"{pred.shape[2]}"
        )
    if (
        pred.shape[0] != responses.shape[0]
        or pred.shape[1] != responses.shape[1]
        or pred.shape[3] != responses.shape[3]
    ):
        raise ValueError(
            f"pred and responses must agree on B, N, T axes; got "
            f"pred {tuple(pred.shape)} vs responses {tuple(responses.shape)}"
        )

    psth = torch.nanmean(responses, dim=2, keepdim=True)             # (B, N, 1, T)
    valid_psth = resolve_mask(psth, mask)
    valid_resp = resolve_mask(responses, None)

    # Single-trial degenerate case: the noise correction is undefined.
    if responses.shape[2] == 1:
        has_data = valid_psth.flatten(2).any(-1).any(0)                  # (N,)
        _warn_raw_fallback(int(has_data.sum()), pred.shape[1])
        return corrcoef(pred, psth, mask=mask, reduction=reduction)

    if method == "schoppe":
        # cov and var below run over the concatenated stimuli: the signal power is that of
        # the concatenation (per-stimulus SP + the between-stimulus part, Bessel-consistent)
        r = torch.where(valid_resp, responses, responses.new_full((), float("nan")))
        N = pred.shape[1]
        sum_w = torch.zeros(N, dtype=torch.float64)
        sum_w_sp = torch.zeros(N, dtype=torch.float64)
        sum_w_np = torch.zeros(N, dtype=torch.float64)
        sum_sp = torch.zeros(N, dtype=torch.float64)
        for b in range(r.shape[0]):
            sp_b, np_b, tv_b = _per_stim_sp_np(r[b], valid_resp[b])
            ok = tv_b > 0
            z = torch.zeros((), dtype=torch.float64)
            sum_w += tv_b.double()
            sum_w_sp += torch.where(ok, tv_b * sp_b, z.to(sp_b.dtype)).double()
            sum_w_np += torch.where(ok, tv_b * np_b, z.to(np_b.dtype)).double()
            sum_sp += torch.where(ok, sp_b, z.to(sp_b.dtype)).double()
        sp = _concat_sp(sum_w, sum_w_sp, sum_sp, _between_stim_sums(r)).to(pred.dtype)
        np_ = (sum_w_np / sum_w.clamp(min=1)).to(pred.dtype)
        # no stimulus with >= 2 repeats: no ceiling can be estimated, CCmax taken as 1
        # (conservative), i.e. the raw correlation
        single = sum_w == 0
        has_data = valid_psth.flatten(2).any(-1).any(0)                  # (N,)
        _warn_raw_fallback(int((single & has_data).sum()), N)
        cc_raw = corrcoef(pred, psth, mask=mask, reduction="none") if bool(single.any()) else None
        nan = pred.new_full((), float("nan"))
        out = []
        for n in range(N):
            if bool(single[n]):
                out.append(cc_raw[n])
                continue
            v_n = valid_psth[:, n, ...]
            if int(v_n.sum().item()) < 2:
                out.append(nan)
                continue
            p_n = pred[:, n, ...][v_n]
            g_n = psth[:, n, ...][v_n]
            T_eff = p_n.numel()
            # Bessel-correct cov to match var(unbiased=True) and SP.
            cov_pg = ((p_n - p_n.mean()) * (g_n - g_n.mean())).sum() / max(T_eff - 1, 1)
            var_p = p_n.var(unbiased=True)
            sp_n = sp[n]
            no_signal = sp_n.item() <= sp_rel_threshold * (sp_n + np_[n]).item()
            if not torch.isfinite(sp_n) or sp_n.item() <= 0 or no_signal or var_p.item() < _EPS:
                out.append(nan)
                continue
            out.append(cov_pg / torch.sqrt(var_p * sp_n))
        return reduce_over_neurons(torch.stack(out), reduction)

    if method == "hsu":
        # split halves correlated over the concatenated stimuli, like cc_raw below
        r = torch.where(valid_resp, responses, responses.new_full((), float("nan")))
        ccmax = _pooled_ccmax_per_neuron(r, ccmax_iters)                # (N,)
        cc_raw = corrcoef(pred, psth, mask=mask, reduction="none")     # (N,)
        cc_norm = cc_raw / ccmax
        # no stimulus with >= 2 repeats: CCmax taken as 1 (conservative), i.e. the raw cc
        vr = valid_resp.any(dim=-1)
        multi = ((vr.sum(-1) >= 2) & (valid_resp.any(dim=-2).sum(-1) >= 2)).any(dim=0)
        has_data = valid_psth.flatten(2).any(-1).any(0)                  # (N,)
        _warn_raw_fallback(int((~multi & has_data).sum()), multi.numel())
        cc_norm = torch.where(multi, cc_norm, cc_raw)
        return reduce_over_neurons(cc_norm, reduction)

    raise ValueError(
        f"method must be 'schoppe' or 'hsu', got {method!r}"
    )


# -----------------------------------------------------------------------------
# Public: coherence (eval-only, NaN-intolerant)
# -----------------------------------------------------------------------------


@torch.no_grad()
def coherence(
    pred: torch.Tensor,
    gt: torch.Tensor,
    dt_ms: float,
    reduction: str = "mean",
) -> torch.Tensor:
    """Magnitude-squared coherence per neuron (mean over frequency bins).

    Eval-only: uses ``scipy.signal.coherence``, no gradient.

    Parameters
    ----------
    pred : torch.Tensor
        Prediction of shape ``(B, N, 1, T)``.
    gt : torch.Tensor
        Ground-truth PSTH of shape ``(B, N, 1, T)``.
    dt_ms : float
        Time-bin width in milliseconds; sets the sampling rate
        ``fs = 1 / (dt_ms · 1e-3)`` passed to ``scipy.signal.coherence``.
    reduction : {'none', 'mean', 'sum'}, default 'mean'
        Reduction over the neuron axis.

    Returns
    -------
    torch.Tensor
        Shape ``(N,)`` if ``reduction='none'``, otherwise a scalar.

    Raises
    ------
    ValueError
        If any element of ``pred`` or ``gt`` is NaN (this metric does not
        tolerate NaN; pre-flatten to a NaN-free subset first).
    """
    _check_pred_gt(pred, gt)
    if torch.isnan(pred).any() or torch.isnan(gt).any():
        raise ValueError(
            "coherence does not tolerate NaN; pre-flatten to a NaN-free subset."
        )
    fs = 1.0 / (dt_ms * 1e-3)
    p = pred.squeeze(2).cpu().numpy()                                # (B, N, T)
    g = gt.squeeze(2).cpu().numpy()                                  # (B, N, T)
    _, coh = scipy.signal.coherence(p, g, fs=fs)                     # (B, N, F)
    coh_t = torch.from_numpy(coh).to(pred.device).to(pred.dtype)
    per_neuron = coh_t.mean(dim=(0, -1))                             # (N,)
    return reduce_over_neurons(per_neuron, reduction)


# -----------------------------------------------------------------------------
# Internal helpers (importable from audio loaders)
# -----------------------------------------------------------------------------


@torch.no_grad()
def compute_CCmax(
    responses: torch.Tensor,
    max_iters: int = 126,
) -> torch.Tensor:
    """CCmax (Hsu / Spearman-Brown) per ``(B,)`` cell.

    Internal helper kept importable for the audio loaders (legacy CCmax /
    TTRC pipeline). Prefer :func:`compute_neuron_quality` on the dataset
    itself.

    Parameters
    ----------
    responses : torch.Tensor
        Responses of shape ``(B, R, T)``. NaN marks invalid repeats / time
        bins (dropped per ``(b,)``).
    max_iters : int, default 126
        Cap on random half-splits per cell.

    Returns
    -------
    torch.Tensor
        Shape ``(B,)``. ``1.0`` for cells with ``R = 1``; NaN for cells with
        ``ρ_half ≤ 0``.
    """
    if responses.dim() != 3:
        raise ValueError(
            f"compute_CCmax expects (B, R, T), got {tuple(responses.shape)}"
        )
    valid = ~responses.isnan()
    B, R, T = responses.shape
    nan = responses.new_full((), float("nan"))
    out = []
    for b in range(B):
        v_b = valid[b]
        valid_repeats = v_b.any(dim=-1)
        valid_time = v_b.any(dim=0)
        R_v = int(valid_repeats.sum().item())
        T_v = int(valid_time.sum().item())
        if R_v < 2 or T_v < 2:
            out.append(responses.new_ones(()) if R_v == 1 else nan)
            continue
        sub = responses[b][valid_repeats][:, valid_time]
        rho_half = _split_half_rho(sub, max_iters)
        if rho_half is None:                        # constant block: CCmax undefined
            out.append(nan)
            continue
        if rho_half.item() <= 0:
            out.append(nan)
            continue
        out.append(_spearman_brown_ccmax(rho_half, R_v))
    return torch.stack(out)


@torch.no_grad()
def compute_TTRC(responses: torch.Tensor) -> torch.Tensor:
    """Trial-to-trial response correlation per ``(B,)`` cell.

    Internal helper kept importable for the audio loaders (legacy CCmax /
    TTRC pipeline). Prefer :func:`compute_neuron_quality` on the dataset
    itself.

    Parameters
    ----------
    responses : torch.Tensor
        Responses of shape ``(B, R, T)``. NaN-aware.

    Returns
    -------
    torch.Tensor
        Shape ``(B,)``. ``1.0`` for cells with ``R = 1``; NaN for cells with
        no valid trial pair.
    """
    if responses.dim() != 3:
        raise ValueError(
            f"compute_TTRC expects (B, R, T), got {tuple(responses.shape)}"
        )
    valid = ~responses.isnan()
    B, R, T = responses.shape
    nan = responses.new_full((), float("nan"))
    out = []
    for b in range(B):
        v_b = valid[b]
        valid_repeats = v_b.any(dim=-1)
        valid_time = v_b.any(dim=0)
        R_v = int(valid_repeats.sum().item())
        T_v = int(valid_time.sum().item())
        if R_v < 2 or T_v < 2:
            out.append(responses.new_ones(()) if R_v == 1 else nan)
            continue
        sub = responses[b][valid_repeats][:, valid_time]
        cc_pairs = []
        for i in range(R_v):
            for j in range(i + 1, R_v):
                cc_pairs.append(_pearson_1d(sub[i], sub[j]))
        if not cc_pairs:
            out.append(nan)
            continue
        out.append(torch.stack(cc_pairs).mean())
    return torch.stack(out)
