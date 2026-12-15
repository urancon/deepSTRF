"""CausalGammatone latency: the bank must filter with g(t), not the time-reversed g(-t)."""
import math

import pytest
import torch

from deepSTRF.models.wav2spec import CausalGammatone


def _click_peaks(kernel_ms, fs=24000, hop_ms=5.0):
    g = CausalGammatone(audio_fs=fs, n_filters=16, hop_ms=hop_ms, f_min=250.0, f_max=8000.0,
                        kernel_ms=kernel_ms, compression="none")
    x = torch.zeros(1, 1, fs)
    at = fs // 2                                    # click on a frame boundary
    x[..., at] = 1.0
    y = g(x)[0, 0]                                  # (F, T)
    return (y.argmax(-1) - at // g.hop).float() * hop_ms, g


@pytest.mark.parametrize("kernel_ms", [20.0, 50.0])
def test_click_peaks_within_group_delay(kernel_ms):
    lag_ms, g = _click_peaks(kernel_ms)
    assert (lag_ms >= 0).all()
    # 4th-order gammatone envelope peaks at (n-1) / (2 pi b), b = 1.019 ERB(fc): ~9 ms at 250 Hz.
    # One 5-ms frame plus the 10-ms envelope window on top; independent of kernel_ms.
    assert lag_ms.max() <= 15.0, lag_ms
    assert lag_ms[-1] <= 5.0, lag_ms                # highest channel: sub-ms group delay


def test_kernel_is_time_reversed_gammatone():
    g = CausalGammatone(audio_fs=16000, n_filters=8, hop_ms=5.0, kernel_ms=20.0, compression="none")
    k = g._kernels[:, 0]                            # (F, K) as stored for conv1d
    # the stored kernel ends with the onset of g(t) (t = 0 -> 0 for order > 1) and its
    # envelope maximum lies in the last (n-1)/(2 pi b) seconds, i.e. near the right edge
    assert torch.all(k[:, -1].abs() < 1e-6)
    peak_from_end = (k.shape[-1] - 1 - k.abs().argmax(-1)).float() / g.audio_fs
    b = 1.019 * 24.7 * (4.37 * g._fc / 1000 + 1)
    assert torch.all(peak_from_end < 2 * 3 / (2 * math.pi * b) + 1e-3)
