"""Công cụ tính chỉ số độ trễ dịch đồng thời chuẩn quốc tế LAAL & DAL (Papi et al., 2022; SimulEval)."""
from typing import Sequence
import numpy as np


def compute_laal_ms(
    word_delays_ms: Sequence[float],
    source_duration_ms: float,
    pred_word_count: int,
    ref_word_count: int,
) -> float:
    """Length-Adaptive Average Lagging (LAAL - Papi et al., 2022 Eq. 5) chống thiên lệch khi sinh câu dài."""
    if not word_delays_ms or pred_word_count <= 0:
        return 0.0
    denom = float(max(pred_word_count, ref_word_count, 1))
    tau = len(word_delays_ms)
    for i, d in enumerate(word_delays_ms):
        if d >= source_duration_ms:
            tau = i + 1
            break
    lags = [float(word_delays_ms[i]) - i * (float(source_duration_ms) / denom) for i in range(tau)]
    return round(float(np.mean(lags)), 2)


def compute_dal_ms(
    word_delays_ms: Sequence[float],
    source_duration_ms: float,
    pred_word_count: int,
    ref_word_count: int,
) -> float:
    """Differentiable Average Lagging (DAL)."""
    if not word_delays_ms or pred_word_count <= 0:
        return 0.0
    gamma = float(source_duration_ms) / float(max(pred_word_count, ref_word_count, 1))
    g_prime = []
    for t, d in enumerate(word_delays_ms):
        if t == 0:
            g_prime.append(float(d))
        else:
            g_prime.append(max(float(d), g_prime[-1] + gamma))
    lags = [g_prime[t] - t * gamma for t in range(len(g_prime))]
    return round(float(np.mean(lags)), 2)
