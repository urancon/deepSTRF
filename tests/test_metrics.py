"""Tests for the deepSTRF.metrics functional API.

Covers shape contracts, NaN handling (default + mask= override), reduction
semantics, and analytic correctness checks. Mirrors the contract in
``docs/_source/md/metrics_paradigm.md``.
"""

from __future__ import annotations

import math

import pytest
import torch

from deepSTRF.metrics import (
    coherence,
    corrcoef,
    fve,
    mse_loss,
    noise_power,
    normalized_corrcoef,
    poisson_loss,
    signal_power,
    snr,
)
from deepSTRF.metrics.performance import compute_CCmax, compute_TTRC


# -------------------------------------------------------------------------
# mse_loss
# -------------------------------------------------------------------------


def _toy_psth(B=2, N=3, T=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    pred = torch.randn(B, N, 1, T, generator=g)
    gt = torch.randn(B, N, 1, T, generator=g)
    return pred, gt


def test_mse_loss_zero_when_pred_equals_gt():
    pred, _ = _toy_psth()
    out = mse_loss(pred, pred.clone())
    assert torch.allclose(out, torch.tensor(0.0))


def test_mse_loss_reduction_none_returns_per_neuron():
    pred, gt = _toy_psth(B=2, N=4, T=10)
    per_neuron = mse_loss(pred, gt, reduction="none")
    assert per_neuron.shape == (4,)


def test_mse_loss_reduction_mean_is_nanmean_of_none():
    pred, gt = _toy_psth(B=2, N=4, T=10)
    per_neuron = mse_loss(pred, gt, reduction="none")
    scalar = mse_loss(pred, gt, reduction="mean")
    assert torch.allclose(scalar, torch.nanmean(per_neuron))


def test_mse_loss_reduction_sum_is_nansum_of_none():
    pred, gt = _toy_psth(B=2, N=4, T=10)
    per_neuron = mse_loss(pred, gt, reduction="none")
    scalar = mse_loss(pred, gt, reduction="sum")
    assert torch.allclose(scalar, torch.nansum(per_neuron))


def test_mse_loss_invalid_reduction_raises():
    pred, gt = _toy_psth()
    with pytest.raises(ValueError, match="reduction"):
        mse_loss(pred, gt, reduction="MEAN")


def test_mse_loss_shape_mismatch_raises():
    pred = torch.randn(2, 3, 1, 10)
    gt = torch.randn(2, 4, 1, 10)
    with pytest.raises(ValueError, match="shape"):
        mse_loss(pred, gt)


def test_mse_loss_drops_nan_positions_by_default():
    pred = torch.zeros(1, 2, 1, 4)
    gt = torch.tensor([[[[1.0, 1.0, math.nan, math.nan]],
                       [[2.0, 2.0, 2.0,        2.0]]]])
    per_neuron = mse_loss(pred, gt, reduction="none")
    # neuron 0: only first 2 positions valid; (0-1)^2 mean = 1
    # neuron 1: all 4 positions valid; (0-2)^2 mean = 4
    assert torch.allclose(per_neuron, torch.tensor([1.0, 4.0]))


def test_mse_loss_neuron_with_no_valid_positions_is_nan():
    pred = torch.zeros(1, 2, 1, 4)
    gt = torch.full((1, 2, 1, 4), math.nan)
    gt[0, 1, 0, :] = 2.0  # neuron 1 has data; neuron 0 is fully NaN
    per_neuron = mse_loss(pred, gt, reduction="none")
    assert torch.isnan(per_neuron[0])
    assert torch.allclose(per_neuron[1], torch.tensor(4.0))
    # mean reduction nan-skips
    assert torch.allclose(mse_loss(pred, gt, reduction="mean"), torch.tensor(4.0))


def test_mse_loss_does_not_propagate_nan_through_gradient():
    """Regression: NaN positions in gt must not contaminate gradients on pred.

    The forward sum drops NaN positions via the per-neuron mask, but a naive
    ``(pred - gt)**2`` first computes NaN intermediates, and the autograd path
    ``2*(pred - gt) * 0`` evaluates to NaN under IEEE 754. Surfaced
    end-to-end on AA1 + Transformer — the loss was finite at every step but
    parameter gradients were NaN, causing the model to diverge to NaN within
    one optimizer step.
    """
    pred = torch.full((1, 3, 1, 4), 0.5, requires_grad=True)
    gt = torch.full((1, 3, 1, 4), math.nan)
    gt[0, 0, 0, :] = 1.0           # neuron 0 fully valid
    gt[0, 1, 0, :2] = 2.0          # neuron 1 partial
    # neuron 2 fully NaN
    loss = mse_loss(pred, gt, reduction="mean")
    assert torch.isfinite(loss).all()
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all(), (
        f"NaN leaked into gradient: {pred.grad}"
    )
    # Gradient at NaN positions should be zero (mask zeros them out)
    assert torch.allclose(pred.grad[0, 2], torch.zeros_like(pred.grad[0, 2]))


def test_poisson_loss_does_not_propagate_nan_through_gradient():
    """Same regression as for mse_loss, applied to poisson_loss
    (both branches: log_input=True and =False)."""
    for log_input in (False, True):
        pred = torch.full((1, 2, 1, 4), 0.3, requires_grad=True)
        gt = torch.full((1, 2, 1, 4), math.nan)
        gt[0, 0, 0, :] = 1.0
        loss = poisson_loss(pred, gt, log_input=log_input, reduction="mean")
        assert torch.isfinite(loss).all(), f"loss non-finite (log_input={log_input})"
        loss.backward()
        assert torch.isfinite(pred.grad).all(), (
            f"NaN in gradient (log_input={log_input}): {pred.grad}"
        )
        # Gradient at fully-NaN-cell positions should be zero
        assert torch.allclose(pred.grad[0, 1], torch.zeros_like(pred.grad[0, 1]))
        pred.grad.zero_()


def test_mse_loss_mask_override_replaces_nan_mask():
    pred = torch.zeros(1, 1, 1, 4)
    gt = torch.tensor([[[[1.0, 1.0, 1.0, 1.0]]]])
    # restrict to first 2 positions only
    mask = torch.tensor([[[[True, True, False, False]]]])
    per_neuron = mse_loss(pred, gt, mask=mask, reduction="none")
    # all 4 gt are real & equal to 1; the user's mask drops the last 2.
    # mse over kept positions = (0-1)^2 = 1
    assert torch.allclose(per_neuron, torch.tensor([1.0]))


@pytest.mark.parametrize("loss_fn", [mse_loss, poisson_loss])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_loss_nan_prediction_on_valid_data_is_loud(loss_fn, reduction):
    """A NaN PREDICTION where the neuron has data (e.g. diverged parameters) must make the
    scalar loss NaN, not be dropped like a neuron that has no data at all."""
    pred = torch.full((1, 3, 1, 5), 0.5)
    gt = torch.full((1, 3, 1, 5), 0.2)
    pred[0, 1, 0, 2] = math.nan                     # neuron 1 diverged
    assert torch.isnan(loss_fn(pred, gt, reduction=reduction))


@pytest.mark.parametrize("loss_fn", [mse_loss, poisson_loss])
def test_loss_neuron_without_data_is_still_dropped(loss_fn):
    """Neurons with no valid data (all-NaN gt) are skipped by the scalar reduction."""
    pred = torch.full((1, 3, 1, 5), 0.5)
    gt = torch.full((1, 3, 1, 5), 0.2)
    gt[0, 2] = math.nan                             # neuron 2 has no data in this batch
    out = loss_fn(pred, gt, reduction="mean")
    ref = loss_fn(pred[:, :2], gt[:, :2], reduction="mean")
    assert torch.isfinite(out) and torch.allclose(out, ref)


def test_mse_loss_mask_override_does_not_protect_against_nan():
    """If user passes a mask that includes NaN positions, NaN propagates."""
    pred = torch.zeros(1, 1, 1, 4)
    gt = torch.tensor([[[[1.0, 1.0, math.nan, 1.0]]]])
    # mask says ALL positions are valid (incl. the NaN one)
    mask = torch.ones(1, 1, 1, 4, dtype=torch.bool)
    per_neuron = mse_loss(pred, gt, mask=mask, reduction="none")
    assert torch.isnan(per_neuron[0])


def test_mse_loss_is_differentiable():
    pred = torch.randn(2, 3, 1, 10, requires_grad=True)
    gt = torch.randn(2, 3, 1, 10)
    loss = mse_loss(pred, gt)
    loss.backward()
    assert pred.grad is not None
    assert pred.grad.shape == pred.shape


def test_mse_loss_grad_zero_at_pred_equal_gt():
    gt = torch.randn(1, 2, 1, 5)
    pred = gt.clone().detach().requires_grad_(True)
    mse_loss(pred, gt).backward()
    assert torch.allclose(pred.grad, torch.zeros_like(pred))


def test_mse_loss_bad_mask_dtype_raises():
    pred, gt = _toy_psth(B=1, N=1, T=4)
    bad_mask = torch.ones_like(gt)  # float, not bool
    with pytest.raises(TypeError, match="bool"):
        mse_loss(pred, gt, mask=bad_mask)


# -------------------------------------------------------------------------
# poisson_loss
# -------------------------------------------------------------------------


def test_poisson_loss_shape_contract():
    pred = torch.full((2, 3, 1, 10), 0.5)
    gt = torch.full((2, 3, 1, 10), 1.0)
    per_neuron = poisson_loss(pred, gt, reduction="none")
    assert per_neuron.shape == (3,)


def test_poisson_loss_negative_pred_raises_under_validate_input():
    pred = torch.tensor([[[[-0.1, 0.5, 1.0]]]])
    gt = torch.tensor([[[[1.0, 1.0, 1.0]]]])
    with pytest.raises(ValueError, match="negative values"):
        poisson_loss(pred, gt, validate_input=True)


def test_poisson_loss_default_silently_clamps_negative_pred():
    """Under the default (validate_input=False), negative pred should NOT raise.

    The implementation clamps inside log to avoid NaN; the linear pred term
    keeps its sign so the gradient still pushes pred toward positive values.
    """
    pred = torch.tensor([[[[-0.1, 0.5, 1.0]]]])
    gt = torch.tensor([[[[1.0, 1.0, 1.0]]]])
    out = poisson_loss(pred, gt, reduction="none")
    assert torch.isfinite(out).all(), "negative pred under default should produce a finite loss"


def test_poisson_loss_negative_pred_outside_mask_is_ok_under_validate_input():
    """A negative pred at a masked-out position should NOT raise even with validate_input=True."""
    pred = torch.tensor([[[[-0.1, 0.5, 1.0, 0.5]]]])
    gt = torch.tensor([[[[math.nan, 1.0, 1.0, 1.0]]]])
    per_neuron = poisson_loss(pred, gt, reduction="none", validate_input=True)
    assert per_neuron.shape == (1,)
    assert not torch.isnan(per_neuron).item()


def test_poisson_loss_log_input_matches_explicit_formula():
    """log_input=True: loss = exp(pred) - gt * pred."""
    pred = torch.tensor([[[[0.0, 1.0, -2.0, 3.0]]]])     # any reals OK
    gt = torch.tensor([[[[1.0, 0.5, 2.0, 1.0]]]])
    out = poisson_loss(pred, gt, log_input=True, reduction="none")
    expected = (torch.exp(pred) - gt * pred).mean()
    assert torch.allclose(out, expected.unsqueeze(0), atol=1e-6)


def test_poisson_loss_log_input_handles_arbitrary_pred_signs():
    """log_input=True should be finite for any real pred — that's the point."""
    g = torch.Generator().manual_seed(0)
    pred = torch.randn(1, 2, 1, 20, generator=g) * 5.0   # large negative + positive values
    gt = torch.full((1, 2, 1, 20), 1.0)
    out = poisson_loss(pred, gt, log_input=True)
    assert torch.isfinite(out).all()


def test_poisson_loss_log_input_minimised_at_pred_eq_log_gt():
    """Sanity: with log_input=True, the loss is minimised at pred = log(gt)."""
    gt = torch.full((1, 1, 1, 100), 2.0)                 # rate = 2
    pred_optimal = torch.log(gt)                         # log-rate
    pred_offset = pred_optimal + 0.5
    loss_optimal = poisson_loss(pred_optimal, gt, log_input=True)
    loss_offset = poisson_loss(pred_offset, gt, log_input=True)
    assert loss_optimal.item() < loss_offset.item()


def test_poisson_loss_drops_nan_positions_by_default():
    pred = torch.tensor([[[[0.5, 0.5, 0.5, 0.5]]]])
    gt = torch.tensor([[[[1.0, 1.0, math.nan, math.nan]]]])
    per_neuron = poisson_loss(pred, gt, reduction="none")
    # NLL = pred - gt * log(pred + eps) = 0.5 - 1 * log(0.5 + 1e-8) ≈ 0.5 + 0.6931
    expected = 0.5 - 1.0 * math.log(0.5 + 1e-8)
    assert torch.allclose(per_neuron, torch.tensor([expected]), atol=1e-5)


def test_poisson_loss_is_differentiable():
    pred = torch.full((1, 2, 1, 5), 0.5, requires_grad=True)
    gt = torch.full((1, 2, 1, 5), 1.0)
    poisson_loss(pred, gt).backward()
    assert pred.grad is not None


def test_poisson_loss_invalid_reduction_raises():
    pred = torch.full((1, 1, 1, 4), 0.5)
    gt = torch.full((1, 1, 1, 4), 1.0)
    with pytest.raises(ValueError, match="reduction"):
        poisson_loss(pred, gt, reduction="None")  # capitalized typo from old API


# -------------------------------------------------------------------------
# corrcoef
# -------------------------------------------------------------------------


def test_corrcoef_self_is_one():
    g = torch.Generator().manual_seed(0)
    pred = torch.randn(2, 3, 1, 50, generator=g)
    cc = corrcoef(pred, pred.clone(), reduction="none")
    assert torch.allclose(cc, torch.ones(3), atol=1e-5)


def test_corrcoef_anti_correlation_is_minus_one():
    g = torch.Generator().manual_seed(0)
    gt = torch.randn(1, 1, 1, 100, generator=g)
    cc = corrcoef(-gt, gt, reduction="none")
    assert torch.allclose(cc, torch.tensor([-1.0]), atol=1e-5)


def test_corrcoef_constant_input_returns_nan():
    pred = torch.zeros(1, 1, 1, 10)               # constant -> zero variance
    gt = torch.randn(1, 1, 1, 10)
    cc = corrcoef(pred, gt, reduction="none")
    assert torch.isnan(cc[0])


def test_corrcoef_drops_nan_positions():
    g = torch.Generator().manual_seed(0)
    gt = torch.randn(1, 1, 1, 100, generator=g)
    gt_with_nan = gt.clone()
    gt_with_nan[..., 50:] = float("nan")
    pred = gt.clone()
    cc = corrcoef(pred, gt_with_nan, reduction="none")
    # corrcoef only over the 50 valid positions, where pred==gt → 1
    assert torch.allclose(cc, torch.ones(1), atol=1e-5)


def test_corrcoef_reduction_shape():
    pred = torch.randn(1, 5, 1, 30)
    gt = torch.randn(1, 5, 1, 30)
    assert corrcoef(pred, gt, reduction="none").shape == (5,)
    assert corrcoef(pred, gt, reduction="mean").dim() == 0
    assert corrcoef(pred, gt, reduction="sum").dim() == 0


# -------------------------------------------------------------------------
# fve
# -------------------------------------------------------------------------


def test_fve_self_is_one():
    g = torch.Generator().manual_seed(0)
    gt = torch.randn(1, 3, 1, 50, generator=g)
    out = fve(gt.clone(), gt, reduction="none")
    assert torch.allclose(out, torch.ones(3), atol=1e-5)


def test_fve_zero_pred_against_zero_mean_gt_is_zero():
    """If pred is the mean of gt (i.e. 0 for zero-mean gt), FVE = 0."""
    g = torch.Generator().manual_seed(0)
    gt = torch.randn(1, 1, 1, 200, generator=g)
    gt = gt - gt.mean()
    pred = torch.zeros_like(gt)
    out = fve(pred, gt, reduction="none")
    assert torch.allclose(out, torch.zeros(1), atol=1e-5)


def test_fve_can_be_negative_for_bad_pred():
    g = torch.Generator().manual_seed(0)
    gt = torch.randn(1, 1, 1, 200, generator=g)
    pred = -gt * 5.0                         # wildly worse than predicting the mean
    out = fve(pred, gt, reduction="none")
    assert (out < 0).all()


# -------------------------------------------------------------------------
# Auto-PSTH collapse for prediction-vs-PSTH metrics
# (mse_loss, poisson_loss, corrcoef, fve all accept either gt shape)
# -------------------------------------------------------------------------


def _pred_and_responses(B=2, N=3, R=4, T=20, seed=0, with_nan_pads=False):
    g = torch.Generator().manual_seed(seed)
    pred = torch.randn(B, N, 1, T, generator=g)
    responses = torch.randn(B, N, R, T, generator=g).abs()  # poisson-friendly
    if with_nan_pads:
        # Mark a couple of (b, n, r) trial slabs as missing.
        responses[0, 0, 1, :] = float("nan")
        responses[1, 2, 3, :] = float("nan")
    psth = responses.nanmean(dim=2, keepdim=True)
    return pred, responses, psth


@pytest.mark.parametrize("with_nan_pads", [False, True])
def test_mse_loss_auto_psth_collapse(with_nan_pads):
    pred, responses, psth = _pred_and_responses(with_nan_pads=with_nan_pads)
    out_responses = mse_loss(pred, responses, reduction="none")
    out_psth = mse_loss(pred, psth, reduction="none")
    assert torch.allclose(out_responses, out_psth, equal_nan=True, atol=1e-6)


@pytest.mark.parametrize("with_nan_pads", [False, True])
@pytest.mark.parametrize("log_input", [False, True])
def test_poisson_loss_auto_psth_collapse(with_nan_pads, log_input):
    pred, responses, psth = _pred_and_responses(with_nan_pads=with_nan_pads)
    out_responses = poisson_loss(pred, responses, reduction="none",
                                 log_input=log_input)
    out_psth = poisson_loss(pred, psth, reduction="none",
                            log_input=log_input)
    assert torch.allclose(out_responses, out_psth, equal_nan=True, atol=1e-6)


@pytest.mark.parametrize("with_nan_pads", [False, True])
def test_corrcoef_auto_psth_collapse(with_nan_pads):
    pred, responses, psth = _pred_and_responses(with_nan_pads=with_nan_pads)
    out_responses = corrcoef(pred, responses, reduction="none")
    out_psth = corrcoef(pred, psth, reduction="none")
    assert torch.allclose(out_responses, out_psth, equal_nan=True, atol=1e-6)


@pytest.mark.parametrize("with_nan_pads", [False, True])
def test_fve_auto_psth_collapse(with_nan_pads):
    pred, responses, psth = _pred_and_responses(with_nan_pads=with_nan_pads)
    out_responses = fve(pred, responses, reduction="none")
    out_psth = fve(pred, psth, reduction="none")
    assert torch.allclose(out_responses, out_psth, equal_nan=True, atol=1e-6)


def test_auto_psth_collapse_passes_through_R1():
    """Single-trial gt (R=1) is used as-is; no collapse."""
    pred, _, psth = _pred_and_responses()
    # A custom (B, N, 1, T) target that is NOT the PSTH — must not be collapsed.
    custom_target = torch.zeros_like(psth)
    out = mse_loss(pred, custom_target, reduction="none")
    expected = (pred ** 2).mean(dim=(0, 2, 3))           # (N,)
    assert torch.allclose(out, expected, atol=1e-6)


# -------------------------------------------------------------------------
# signal_power / noise_power / snr (Sahani–Linden)
# -------------------------------------------------------------------------


def _two_repeat_signal_plus_noise(B=1, N=1, T=200, seed=0, sig_scale=1.0, noise_scale=0.0):
    g = torch.Generator().manual_seed(seed)
    signal = torch.randn(B, N, 1, T, generator=g) * sig_scale
    noise = torch.randn(B, N, 2, T, generator=g) * noise_scale
    return signal.expand(B, N, 2, T) + noise


def test_signal_power_noiseless_is_signal_variance():
    """With zero noise, SP should equal the signal variance."""
    g = torch.Generator().manual_seed(0)
    signal = torch.randn(1, 1, 1, 500, generator=g)
    responses = signal.expand(1, 1, 4, 500)        # 4 identical repeats: noise = 0
    sp = signal_power(responses, reduction="none")
    expected = signal.var(unbiased=True)
    assert torch.allclose(sp[0], expected, atol=1e-4)


def test_noise_power_zero_for_identical_repeats():
    g = torch.Generator().manual_seed(0)
    signal = torch.randn(1, 1, 1, 500, generator=g)
    responses = signal.expand(1, 1, 4, 500)
    np_ = noise_power(responses, reduction="none")
    assert torch.allclose(np_[0], torch.tensor(0.0), atol=1e-5)


def test_signal_power_single_trial_returns_nan():
    responses = torch.randn(2, 3, 1, 100)          # R = 1: undefined
    sp = signal_power(responses, reduction="none")
    assert torch.isnan(sp).all()


def test_signal_power_handles_nan_padded_repeats():
    """A cell with NaN in some repeats should still get a sensible SP."""
    g = torch.Generator().manual_seed(0)
    signal = torch.randn(1, 1, 1, 200, generator=g)
    responses = signal.expand(1, 1, 4, 200).clone()
    responses[0, 0, 2:, :] = float("nan")          # only 2 valid repeats
    sp = signal_power(responses, reduction="none")
    assert not torch.isnan(sp).any()


def test_signal_power_long_stim_dominates_short_stim():
    """Length-weighted SP: a long high-variance stim should dominate a short low-variance stim."""
    g = torch.Generator().manual_seed(0)
    # Stim 0: long (T=400), high signal variance ≈ 4
    sig0 = torch.randn(400, generator=g) * 2.0
    # Stim 1: short (T=20), low signal variance ≈ 0.01, NaN-padded to T=400
    sig1 = torch.randn(20, generator=g) * 0.1
    sig1_padded = torch.cat([sig1, torch.full((380,), float("nan"))])

    R = 4
    responses = torch.stack(
        [sig0.unsqueeze(0).expand(R, 400),                            # (R, 400)
         sig1_padded.unsqueeze(0).expand(R, 400)],                    # (R, 400)
        dim=0,
    ).unsqueeze(1)                                                    # (B=2, N=1, R, T=400)

    sp = signal_power(responses, reduction="none")[0].item()

    # Length-weighted: w0=400, w1=20. SP_n ≈ (400 * Var(sig0) + 20 * Var(sig1)) / 420
    sp_long = sig0.var(unbiased=True).item()
    sp_short = sig1.var(unbiased=True).item()
    expected_lw = (400 * sp_long + 20 * sp_short) / 420.0
    expected_eqavg = 0.5 * (sp_long + sp_short)

    # The length-weighted answer is much closer to sp_long; the equal-mean version
    # would give the average of the two stims (factor of ~2 different here).
    assert abs(sp - expected_lw) < 0.1
    assert abs(sp - expected_eqavg) > 1.0


def test_snr_high_when_clean():
    g = torch.Generator().manual_seed(0)
    signal = torch.randn(1, 1, 1, 500, generator=g)
    noise = torch.randn(1, 1, 4, 500, generator=g) * 0.05
    responses = signal.expand(1, 1, 4, 500) + noise
    out = snr(responses, reduction="none")
    assert out[0].item() > 50.0


# -------------------------------------------------------------------------
# normalized_corrcoef
# -------------------------------------------------------------------------


def test_normalized_corrcoef_single_trial_falls_back_to_raw():
    g = torch.Generator().manual_seed(0)
    gt = torch.randn(1, 2, 1, 100, generator=g)        # R = 1
    pred = gt.clone()                                   # perfect prediction
    with pytest.warns(UserWarning, match="2 of 2 neurons") as rec:
        out = normalized_corrcoef(pred, gt, method="schoppe", reduction="none")
    assert torch.allclose(out, torch.ones(2), atol=1e-5)
    assert rec[0].filename == __file__                  # points at the caller, not torch


def test_normalized_corrcoef_invalid_method_raises():
    pred = torch.randn(1, 1, 1, 50)
    resp = torch.randn(1, 1, 4, 50)
    with pytest.raises(ValueError, match="schoppe"):
        normalized_corrcoef(pred, resp, method="bogus")


def test_normalized_corrcoef_pred_R_must_be_one():
    pred = torch.randn(1, 1, 2, 50)                    # bad: R=2 on pred
    resp = torch.randn(1, 1, 4, 50)
    with pytest.raises(ValueError, match="R-axis"):
        normalized_corrcoef(pred, resp)


def test_normalized_corrcoef_schoppe_perfect_pred():
    """Noiseless responses + perfect prediction → CCnorm ≈ 1."""
    g = torch.Generator().manual_seed(0)
    signal = torch.randn(1, 1, 1, 500, generator=g)
    responses = signal.expand(1, 1, 4, 500).clone()
    pred = signal.clone()                               # (1, 1, 1, 500)
    out = normalized_corrcoef(pred, responses, method="schoppe", reduction="none")
    assert torch.isclose(out[0], torch.tensor(1.0), atol=1e-3)


def _multi_stim_poisson(reps, seed=0, N=300):
    """Poisson trials around a known rate on several stimuli whose MEAN rates differ a lot
    (most of the rate variance is between stimuli), with unequal lengths and, when ``reps``
    differ, unequal repeat counts. Returns ``(rate, responses)`` as (S, N, 1, T_max) and
    (S, N, R_max, T_max), NaN-padded; the rate is the perfect prediction."""
    g = torch.Generator().manual_seed(seed)
    S, T_max, R_max = len(reps), 40 + 20 * (len(reps) - 1), max(reps)
    rate = torch.full((S, N, 1, T_max), float("nan"))
    resp = torch.full((S, N, R_max, T_max), float("nan"))
    for s, R in enumerate(reps):
        T = 40 + 20 * s
        level = 0.5 + 4.5 * torch.rand(1, N, 1, 1, generator=g)            # per stim and neuron
        shape = 1 + 0.5 * torch.sin(torch.linspace(0, 6.28, T) * (1 + s) +
                                    6.28 * torch.rand(1, N, 1, 1, generator=g))
        r = level * shape                                                  # (1, N, 1, T)
        rate[s:s + 1, :, :, :T] = r
        resp[s:s + 1, :, :R, :T] = torch.poisson(r.expand(1, N, R, T).contiguous(), generator=g)
    return rate, resp


def _schoppe_concatenated(pred, resp):
    """Schoppe et al. 2016 Eq. 28-29 on the stimuli concatenated in time (equal R only)."""
    out = []
    for n in range(pred.shape[1]):
        v = ~pred[:, n, 0].isnan()                                         # (S, T)
        p = pred[:, n, 0][v]
        R = resp[:, n].transpose(0, 1)[:, v]                               # (R, sum T)
        N_tr = R.shape[0]
        sp = (R.sum(0).var() - R.var(dim=1).sum()) / (N_tr * (N_tr - 1))
        y = R.mean(0)
        cov = ((p - p.mean()) * (y - y.mean())).sum() / (p.numel() - 1)
        out.append(cov / torch.sqrt(p.var() * sp))
    return torch.stack(out)


@pytest.mark.parametrize("reps", [(10, 10, 10, 10, 10, 10), (3, 12, 5, 8, 2, 20)],
                         ids=["equal-reps", "unequal-reps"])
@pytest.mark.parametrize("streaming", [False, True], ids=["full-set", "streaming"])
def test_normalized_corrcoef_schoppe_unbiased_across_stimuli(reps, streaming):
    """A perfect prediction scores ~1 on average when the stimuli differ in mean response.
    Signal power must include the between-stimulus variance that cov(pred, psth) and
    var(pred) see over the concatenated stimuli (per-stimulus SP alone gives ~1.3 here)."""
    rate, resp = _multi_stim_poisson(reps)
    if streaming:
        from deepSTRF.metrics import StreamingCorrcoef
        m = StreamingCorrcoef("schoppe")
        for s in range(0, rate.shape[0], 2):                               # 2 stimuli per batch
            m.update(rate[s:s + 2], resp[s:s + 2])
        out = m.compute()
    else:
        out = normalized_corrcoef(rate, resp, method="schoppe", reduction="none")
    assert abs(out.mean().item() - 1.0) < 0.02


@pytest.mark.parametrize("reps", [(10, 10, 10, 10, 10, 10), (2, 12, 4, 8, 2, 20)],
                         ids=["equal-reps", "unequal-reps"])
def test_normalized_corrcoef_hsu_unbiased_across_stimuli(reps):
    """Same as the Schoppe test for the split-half CCmax: the halves must be correlated over
    the concatenated stimuli, as the raw cc is (per-stimulus CCmax gives ~1.1 here). Even
    repeat counts: each half holds half of its stimulus's repeats, so Spearman-Brown is exact."""
    rate, resp = _multi_stim_poisson(reps, N=150)
    out = normalized_corrcoef(rate, resp, method="hsu", reduction="none")
    assert abs(out.mean().item() - 1.0) < 0.02


def test_normalized_corrcoef_schoppe_matches_concatenated_formula():
    """With equal repeats on every stimulus, the metric is Schoppe's on the concatenated
    responses (up to finite-sample terms), noisy prediction included."""
    rate, resp = _multi_stim_poisson((10,) * 6, seed=1, N=100)
    g = torch.Generator().manual_seed(2)
    pred = rate + 0.8 * torch.randn(rate.shape, generator=g)
    ours = normalized_corrcoef(pred, resp, method="schoppe", reduction="none")
    ref = _schoppe_concatenated(pred, resp)
    assert (ours - ref).abs().max().item() < 0.01


def _short_clip_gauss(reps, T=12, N=400, seed=0, share=0.3):
    """Gaussian toy: S short clips, clip-mean offsets + white signal, per-clip repeat counts."""
    g = torch.Generator().manual_seed(seed)
    S, R_max = len(reps), max(reps)
    sig = (share ** 0.5) * torch.randn(S, N, 1, 1, generator=g) + \
        ((1 - share) ** 0.5) * torch.randn(S, N, 1, T, generator=g)
    resp = sig + torch.randn(S, N, R_max, T, generator=g)              # SNR 1
    for s, R in enumerate(reps):
        resp[s, :, R:] = float("nan")
    return sig.double(), resp.double()


@pytest.mark.parametrize("streaming", [False, True], ids=["full-set", "streaming"])
def test_normalized_corrcoef_schoppe_unbiased_on_short_clips(streaming):
    """Per-stimulus SP must be weighted by T_b - 1 (ddof = 1 within each clip): weighting by
    T_b biased a perfect prediction to ~0.97 on 12-bin clips."""
    sig, resp = _short_clip_gauss((6,) * 20)
    if streaming:
        from deepSTRF.metrics import StreamingCorrcoef
        m = StreamingCorrcoef("schoppe")
        for s in range(0, sig.shape[0], 5):
            m.update(sig[s:s + 5], resp[s:s + 5])
        out = m.compute()
    else:
        out = normalized_corrcoef(sig, resp, method="schoppe", reduction="none")
    assert abs(out.double().mean().item() - 1.0) < 0.005
    ref = _schoppe_concatenated(sig, resp)
    assert (out.double() - ref).abs().mean().item() < 0.003


@pytest.mark.parametrize("reps", [(3,) * 20, (5,) * 20, tuple([2, 3, 5, 7, 1] * 4)],
                         ids=["R3", "R5", "mixed-with-R1"])
def test_normalized_corrcoef_hsu_unbiased_with_odd_repeats(reps):
    """Odd repeat counts (one trial left out of the halves but kept in the PSTH) and
    single-repeat clips (in the PSTH, not split) are handled by the generalised
    Spearman-Brown step: the old sqrt(2 rho / (1 + rho)) gave ~1.055 at R = 3."""
    sig, resp = _short_clip_gauss(reps, T=60, N=300)
    out = normalized_corrcoef(sig, resp, method="hsu", reduction="none")
    assert abs(out.mean().item() - 1.0) < 0.01


@pytest.mark.parametrize("method", ["schoppe", "hsu", "streaming"])
def test_normalized_corrcoef_single_trial_neuron_falls_back_to_raw(method):
    """A neuron with a single repeat on every stimulus has no ceiling estimate: CCmax is taken
    as 1 (conservative), so it gets the raw cc, even when other neurons have repeats."""
    sig, resp = _short_clip_gauss((6,) * 10, T=50, N=4)
    resp[:, 0, 1:] = float("nan")                                      # neuron 0: R = 1
    psth = torch.nanmean(resp, dim=2, keepdim=True)
    raw = corrcoef(sig, psth, reduction="none")
    if method == "streaming":
        from deepSTRF.metrics import StreamingCorrcoef
        m = StreamingCorrcoef("schoppe")
        m.update(sig, resp)
        with pytest.warns(UserWarning, match="1 of 4 neurons"):
            out = m.compute().double()
    else:
        with pytest.warns(UserWarning, match="1 of 4 neurons have no stimulus with >= 2 repeats"):
            out = normalized_corrcoef(sig, resp, method=method, reduction="none")
    assert torch.isclose(out[0], raw[0], atol=1e-5)
    assert torch.isfinite(out[1:]).all() and (out[1:] > raw[1:]).all()


def test_normalized_corrcoef_hsu_perfect_pred():
    g = torch.Generator().manual_seed(0)
    signal = torch.randn(1, 1, 1, 500, generator=g)
    responses = signal.expand(1, 1, 4, 500).clone()
    pred = signal.clone()
    out = normalized_corrcoef(pred, responses, method="hsu", reduction="none")
    assert torch.isclose(out[0], torch.tensor(1.0), atol=1e-3)


# -------------------------------------------------------------------------
# coherence
# -------------------------------------------------------------------------


def test_coherence_rejects_nan_input():
    pred = torch.randn(1, 1, 1, 256)
    gt = torch.randn(1, 1, 1, 256)
    gt[..., 0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        coherence(pred, gt, dt_ms=5.0)


def test_coherence_returns_per_neuron_scalar():
    pred = torch.randn(1, 4, 1, 256)
    gt = torch.randn(1, 4, 1, 256)
    out = coherence(pred, gt, dt_ms=5.0, reduction="none")
    assert out.shape == (4,)


def test_coherence_self_is_high():
    g = torch.Generator().manual_seed(0)
    gt = torch.randn(1, 1, 1, 1024, generator=g)
    out = coherence(gt.clone(), gt, dt_ms=5.0, reduction="none")
    # mean MSC should be near 1 for identical signals
    assert out[0].item() > 0.95


# -------------------------------------------------------------------------
# compute_CCmax / compute_TTRC (internal Wehr helpers)
# -------------------------------------------------------------------------


def test_compute_CCmax_R_one_returns_one():
    responses = torch.randn(2, 1, 100)
    out = compute_CCmax(responses)
    assert torch.allclose(out, torch.ones(2))


def test_compute_CCmax_shape_contract():
    responses = torch.randn(3, 4, 100)
    out = compute_CCmax(responses)
    assert out.shape == (3,)


def test_compute_CCmax_rejects_wrong_rank():
    with pytest.raises(ValueError, match="\\(B, R, T\\)"):
        compute_CCmax(torch.randn(1, 1, 1, 100))


def test_compute_TTRC_R_one_returns_one():
    out = compute_TTRC(torch.randn(2, 1, 50))
    assert torch.allclose(out, torch.ones(2))


def test_compute_TTRC_perfect_repeats():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(1, 1, 200, generator=g)
    responses = base.expand(1, 4, 200)              # 4 identical repeats
    out = compute_TTRC(responses)
    assert torch.allclose(out, torch.ones(1), atol=1e-5)


def test_normalized_corrcoef_no_warning_when_every_neuron_has_repeats():
    """The raw-cc fallback warning fires only for neurons without a repeated stimulus."""
    import warnings
    sig, resp = _short_clip_gauss((6,) * 10, T=50, N=4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        normalized_corrcoef(sig, resp, method="schoppe", reduction="none")
        normalized_corrcoef(sig, resp, method="hsu", reduction="none")
