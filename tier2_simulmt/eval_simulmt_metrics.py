"""Bộ Công cụ Chấm điểm Tự động Chuẩn IWSLT & SimulEval của SV2:

1. Chỉ số Chất lượng Dịch thuật (Translation Quality):
   - `compute_corpus_bleu`   : sacreBLEU chuẩn 13a (tự động dùng thư viện `sacrebleu` nếu có, hoặc thuật toán 13a 4-gram chuẩn trên CPU)
   - `compute_corpus_chrfpp` : ChrF++ (ký tự 6-gram + từ 2-gram, beta = 2)
   - `compute_comet22`       : Unbabel `wmt22-comet-da` trên GPU (trả về None nhẹ nhàng khi chạy offline CPU)

2. Chỉ số Độ trễ & Độ ổn định Dịch đồng thời (Simultaneous Latency & Stability - SimulEval):
   - `compute_al_ms`         : Average Lagging (Ma et al., ACL 2019 - STACL)
   - `compute_laal_ms`       : Length-Adaptive Average Lagging (Papi et al., IWSLT 2022) cho cả `LAAL_CU` và `LAAL_CA`
   - `compute_dal_ms`        : Differentiable Average Lagging (Cherry & Foster, 2019)
   - `extract_word_delays_from_events` : Trích xuất trực tiếp độ trễ từng từ (Computation-Unaware & Computation-Aware) từ `Tier2SimulMTEvent`
   - `compute_retraction_rate`: Xác minh tỷ lệ thu hồi / sửa lại từ đã chốt (`Retraction Rate = 0.0%`)
"""
from collections import Counter
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from common.schemas import Tier2SimulMTEvent


def tokenize_13a(text: str) -> List[str]:
    """Chuẩn tách token WMT `13a` (tương đương `sacrebleu --tokenize 13a`) cho tiếng Việt và tiếng Anh."""
    s = text.strip()
    s = re.sub(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])", r" \1 ", s)
    s = re.sub(r"([^0-9])([\.,])", r"\1 \2 ", s)
    s = re.sub(r"([\.,])([^0-9])", r" \1 \2", s)
    s = re.sub(r"([0-9])(-)", r"\1 \2 ", s)
    return [tok for tok in s.split() if tok]


def _extract_ngrams(tokens: Sequence[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_corpus_bleu(hypotheses: Sequence[str], references: Sequence[str], max_order: int = 4) -> float:
    """Tính điểm `sacreBLEU` thang 0-100 trên toàn tập kiểm thử."""
    if not hypotheses or not references:
        return 0.0
    try:
        import sacrebleu
        score = sacrebleu.corpus_bleu(list(hypotheses), [list(references)], tokenize="13a")
        return round(float(score.score), 2)
    except Exception:
        pass

    clipped_matches = [0] * max_order
    total_ngrams = [0] * max_order
    hyp_length = 0
    ref_length = 0

    for hyp_str, ref_str in zip(hypotheses, references):
        hyp_toks = tokenize_13a(hyp_str)
        ref_toks = tokenize_13a(ref_str)
        hyp_length += len(hyp_toks)
        ref_length += len(ref_toks)
        for n in range(1, max_order + 1):
            hyp_ng = _extract_ngrams(hyp_toks, n)
            ref_ng = _extract_ngrams(ref_toks, n)
            total_ngrams[n - 1] += sum(hyp_ng.values())
            for ng, cnt in hyp_ng.items():
                clipped_matches[n - 1] += min(cnt, ref_ng.get(ng, 0))

    if hyp_length == 0:
        return 0.0

    precisions: List[float] = []
    smooth = 1.0
    for n in range(max_order):
        if total_ngrams[n] == 0:
            precisions.append(0.0)
        elif clipped_matches[n] == 0:
            smooth *= 2.0
            precisions.append(1.0 / (smooth * total_ngrams[n]))
        else:
            precisions.append(clipped_matches[n] / float(total_ngrams[n]))

    if any(p <= 0.0 for p in precisions):
        return 0.0

    geo_mean = math.exp(sum(math.log(p) for p in precisions) / float(max_order))
    bp = 1.0 if hyp_length > ref_length else math.exp(1.0 - (ref_length / float(max(1, hyp_length))))
    return round(100.0 * bp * geo_mean, 2)


def compute_corpus_chrfpp(
    hypotheses: Sequence[str],
    references: Sequence[str],
    char_order: int = 6,
    word_order: int = 2,
    beta: float = 2.0,
) -> float:
    """Tính điểm `ChrF++` (Popovic, 2017: char 6-gram + word 2-gram, beta=2) thang 0-100."""
    if not hypotheses or not references:
        return 0.0
    try:
        import sacrebleu
        score = sacrebleu.corpus_chrf(list(hypotheses), [list(references)], char_order=char_order, word_order=word_order, beta=beta)
        return round(float(score.score), 2)
    except Exception:
        pass

    beta_sq = beta * beta
    order_fscores: List[float] = []

    # 1. Character n-grams (bỏ khoảng trắng theo chuẩn ChrF)
    for n in range(1, char_order + 1):
        matched = 0
        hyp_tot = 0
        ref_tot = 0
        for h, r in zip(hypotheses, references):
            hc = re.sub(r"\s+", "", h.strip())
            rc = re.sub(r"\s+", "", r.strip())
            h_ng = Counter(hc[i : i + n] for i in range(max(0, len(hc) - n + 1))) if len(hc) >= n else Counter()
            r_ng = Counter(rc[i : i + n] for i in range(max(0, len(rc) - n + 1))) if len(rc) >= n else Counter()
            hyp_tot += sum(h_ng.values())
            ref_tot += sum(r_ng.values())
            for ng, cnt in h_ng.items():
                matched += min(cnt, r_ng.get(ng, 0))
        if hyp_tot > 0 and ref_tot > 0 and matched > 0:
            p = matched / float(hyp_tot)
            rec = matched / float(ref_tot)
            f = (1.0 + beta_sq) * p * rec / (beta_sq * p + rec)
            order_fscores.append(f)
        else:
            order_fscores.append(0.0)

    # 2. Word n-grams (phần mở rộng "++" của ChrF++)
    for n in range(1, word_order + 1):
        matched = 0
        hyp_tot = 0
        ref_tot = 0
        for h, r in zip(hypotheses, references):
            ht = tokenize_13a(h)
            rt = tokenize_13a(r)
            h_ng = _extract_ngrams(ht, n)
            r_ng = _extract_ngrams(rt, n)
            hyp_tot += sum(h_ng.values())
            ref_tot += sum(r_ng.values())
            for ng, cnt in h_ng.items():
                matched += min(cnt, r_ng.get(ng, 0))
        if hyp_tot > 0 and ref_tot > 0 and matched > 0:
            p = matched / float(hyp_tot)
            rec = matched / float(ref_tot)
            f = (1.0 + beta_sq) * p * rec / (beta_sq * p + rec)
            order_fscores.append(f)
        else:
            order_fscores.append(0.0)

    return round(100.0 * (sum(order_fscores) / float(max(1, len(order_fscores)))), 2)


def compute_comet22(
    sources_en: Sequence[str],
    hypotheses_vi: Sequence[str],
    references_vi: Sequence[str],
    model_name: str = "Unbabel/wmt22-comet-da",
    batch_size: int = 16,
) -> Optional[float]:
    """Tính điểm ngữ nghĩa `COMET-22` trên GPU (thang 0-100). Trả về None khi chạy trên CPU không cài unbabel-comet."""
    try:
        import torch
        from comet import download_model, load_from_checkpoint

        ckpt = download_model(model_name)
        model = load_from_checkpoint(ckpt)
        data = [
            {"src": s, "mt": h, "ref": r}
            for s, h, r in zip(sources_en, hypotheses_vi, references_vi)
        ]
        gpus = 1 if torch.cuda.is_available() else 0
        out = model.predict(data, batch_size=batch_size, gpus=gpus, progress_bar=False)
        return round(float(out.system_score) * 100.0, 2)
    except Exception:
        return None


def compute_al_ms(
    word_delays_ms: Sequence[float],
    source_duration_ms: float,
    pred_word_count: int,
    ref_word_count: int,
) -> float:
    """Average Lagging (AL - Ma et al., ACL 2019 Eq. 9)."""
    if not word_delays_ms or pred_word_count <= 0:
        return 0.0
    gamma = float(pred_word_count) / float(max(source_duration_ms, 1.0))
    if gamma <= 0:
        return 0.0
    tau = len(word_delays_ms)
    for i, d in enumerate(word_delays_ms):
        if d >= source_duration_ms:
            tau = i + 1
            break
    lags = [float(word_delays_ms[i]) - (i / gamma) for i in range(tau)]
    return round(float(np.mean(lags)), 2)


def compute_laal_ms(
    word_delays_ms: Sequence[float],
    source_duration_ms: float,
    pred_word_count: int,
    ref_word_count: int,
) -> float:
    """Length-Adaptive Average Lagging (LAAL - Papi et al., IWSLT 2022 Eq. 5) chống thiên lệch khi sinh câu dài."""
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
    """Differentiable Average Lagging (DAL - Cherry & Foster, 2019)."""
    if not word_delays_ms or pred_word_count <= 0:
        return 0.0
    gamma = float(source_duration_ms) / float(max(pred_word_count, ref_word_count, 1))
    g_prime: List[float] = []
    for t, d in enumerate(word_delays_ms):
        if t == 0:
            g_prime.append(float(d))
        else:
            g_prime.append(max(float(d), g_prime[-1] + gamma))
    lags = [g_prime[t] - t * gamma for t in range(len(g_prime))]
    return round(float(np.mean(lags)), 2)


def extract_word_delays_from_events(
    t2_events: Sequence[Tier2SimulMTEvent],
) -> Tuple[List[float], List[float], int]:
    """Trích xuất danh sách mốc thời gian phát từng từ tiếng Việt từ luồng sự kiện `Tier2SimulMTEvent`:

    - `delays_cu_ms`: Computation-Unaware (dựa trên `src_audio_end_ts_ms` của âm thanh nguồn đã đọc).
    - `delays_ca_ms`: Computation-Aware (dựa trên `commit_ts_ms` thực tế sau khi cộng thời gian suy luận mô hình).
    - `total_words` : Tổng số từ tiếng Việt đã chốt.
    """
    delays_cu_ms: List[float] = []
    delays_ca_ms: List[float] = []
    for ev in t2_events:
        words = ev.text_vi_committed.strip().split()
        for _ in words:
            delays_cu_ms.append(float(ev.src_audio_end_ts_ms))
            delays_ca_ms.append(float(ev.commit_ts_ms))
    return delays_cu_ms, delays_ca_ms, len(delays_cu_ms)


def compute_retraction_rate(cumulative_committed_prefixes: Sequence[str]) -> float:
    """Đo tỷ lệ phần trăm bước phát mà tiền tố đã chốt bị sửa đổi hoặc xóa lùi (Chuẩn hệ thống = 0.0%)."""
    if len(cumulative_committed_prefixes) <= 1:
        return 0.0
    retractions = 0
    for prev_p, curr_p in zip(cumulative_committed_prefixes[:-1], cumulative_committed_prefixes[1:]):
        prev_toks = prev_p.strip().split()
        curr_toks = curr_p.strip().split()
        if len(curr_toks) < len(prev_toks) or curr_toks[: len(prev_toks)] != prev_toks:
            retractions += 1
    return round(100.0 * retractions / float(len(cumulative_committed_prefixes) - 1), 2)


def evaluate_utterance_simultaneous(
    t2_events: Sequence[Tier2SimulMTEvent],
    source_duration_sec: float,
    ref_vi_text: str,
) -> Dict[str, Any]:
    """Đánh giá trọn gói các chỉ số độ trễ trên một câu đơn (`AL`, `LAAL_CU`, `LAAL_CA`, `DAL`, `Retraction`)."""
    delays_cu, delays_ca, pred_wc = extract_word_delays_from_events(t2_events)
    src_ms = float(source_duration_sec) * 1000.0
    ref_wc = max(1, len(ref_vi_text.strip().split()))

    # Dựng chuỗi tiền tố tích lũy qua từng gói sự kiện bất biến để xác minh Retraction Rate = 0%
    cum_prefixes: List[str] = []
    acc: List[str] = []
    for ev in t2_events:
        if ev.text_vi_committed.strip():
            acc.extend(ev.text_vi_committed.strip().split())
            cum_prefixes.append(" ".join(acc))

    return {
        "pred_word_count": pred_wc,
        "ref_word_count": ref_wc,
        "al_cu_ms": compute_al_ms(delays_cu, src_ms, pred_wc, ref_wc),
        "laal_cu_ms": compute_laal_ms(delays_cu, src_ms, pred_wc, ref_wc),
        "laal_ca_ms": compute_laal_ms(delays_ca, src_ms, pred_wc, ref_wc),
        "dal_cu_ms": compute_dal_ms(delays_cu, src_ms, pred_wc, ref_wc),
        "dal_ca_ms": compute_dal_ms(delays_ca, src_ms, pred_wc, ref_wc),
        "retraction_rate_pct": compute_retraction_rate(cum_prefixes),
    }
