"""Script Thực nghiệm Chính thức của SV2 (Thực nghiệm 3a & 3b):

- Thực nghiệm 3a (`sv2_exp3a_policy_latency_quality_tradeoff.csv` + `sv2_fig3a_quality_latency_pareto.pdf/.png`):
  Quét đường cong đánh đổi Chất lượng (`sacreBLEU`, `ChrF++`, `COMET-22`) theo Độ trễ (`LAAL_CU`, `LAAL_CA`, `DAL_CA`)
  giữa `Wait-k` (k = 1, 3, 5, 7, 9), `LocalAgreement-n` (n = 2, 3), `LA-2 + NP-Guard`, và `LA-2 + NP-Guard + VisualCue`.
- Thực nghiệm 3b (`sv2_exp3b_cross_tier_error_propagation.csv` + `sv2_fig3b_error_propagation_snr.pdf/.png`):
  Đánh giá mức lan truyền lỗi liên tầng từ Tầng 1 (`Audio-Only ASR` vs. `Dynamic-Gated AVSR`) sang Tầng 2 (`SimulMT`)
  qua các mức nhiễu hội thảo `Clean`, `0 dB`, `-5 dB`.

Cách chạy:
  - Trên Laptop CPU (kiểm chứng pipeline & xuất bảng/biểu đồ mô phỏng chuẩn < 3 giây):
      python -m tier2_simulmt.run_sv2_experiments --backend cpu_sim
  - Trên Kaggle / Google Colab GPU (chạy mô hình nơ-ron thật):
      python -m tier2_simulmt.run_sv2_experiments --backend envit5 --with-comet
      python -m tier2_simulmt.run_sv2_experiments --backend qwen2.5_3b_4bit --with-comet
      python -m tier2_simulmt.run_sv2_experiments --backend nllb_600m --with-comet
"""
import argparse
import csv
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from .eval_simulmt_metrics import (
    compute_comet22,
    compute_corpus_bleu,
    compute_corpus_chrfpp,
    evaluate_utterance_simultaneous,
)
from .neural_backends import BaseSimulMTBackend, build_translation_backend
from .simulmt_worker import SimulMTWorker


def load_benchmark_items(jsonl_path: str, max_samples: int = 0) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    if max_samples > 0:
        items = items[:max_samples]
    return items


def evaluate_policy_config(
    backend: BaseSimulMTBackend,
    items: List[Dict[str, Any]],
    policy: str,
    label: str,
    wait_k: int = 3,
    agree_n: int = 2,
    max_hold_steps: int = 4,
    source_field: str = "ref_en",
    words_per_chunk: int = 1,
    with_comet: bool = False,
) -> Dict[str, Any]:
    worker = SimulMTWorker(
        policy=policy,
        wait_k=wait_k,
        agree_n=agree_n,
        max_hold_steps=max_hold_steps,
        backend=backend,
    )

    hyps_all: List[str] = []
    refs_all: List[str] = []
    srcs_all: List[str] = []
    hyps_np: List[str] = []
    refs_np: List[str] = []

    al_cu_list: List[float] = []
    laal_cu_list: List[float] = []
    laal_ca_list: List[float] = []
    dal_ca_list: List[float] = []
    retractions: List[float] = []

    for item in items:
        src_text = item.get(source_field, item["ref_en"])
        ref_vi = item.get("ref_vi_simul") or item.get("ref_vi_offline", "")
        dur_sec = float(item.get("duration_sec", 4.8))
        pause_idx = item.get("visual_pause_word_indices", [])

        t1_events = SimulMTWorker.build_oracle_stream_events(
            utt_id=item["utt_id"],
            text_en=src_text,
            duration_sec=dur_sec,
            words_per_chunk=words_per_chunk,
            avsr_emit_overhead_ms=120,
            visual_pause_word_indices=pause_idx,
        )
        t2_events, final_vi = worker.process_events(t1_events)
        utt_metrics = evaluate_utterance_simultaneous(t2_events, dur_sec, ref_vi)

        hyps_all.append(final_vi)
        refs_all.append(ref_vi)
        srcs_all.append(item["ref_en"])
        if item.get("has_head_final_np", False):
            hyps_np.append(final_vi)
            refs_np.append(ref_vi)

        al_cu_list.append(utt_metrics["al_cu_ms"])
        laal_cu_list.append(utt_metrics["laal_cu_ms"])
        laal_ca_list.append(utt_metrics["laal_ca_ms"])
        dal_ca_list.append(utt_metrics["dal_ca_ms"])
        retractions.append(utt_metrics["retraction_rate_pct"])

    bleu_all = compute_corpus_bleu(hyps_all, refs_all)
    chrf_all = compute_corpus_chrfpp(hyps_all, refs_all)
    bleu_np = compute_corpus_bleu(hyps_np, refs_np) if hyps_np else bleu_all
    chrf_np = compute_corpus_chrfpp(hyps_np, refs_np) if hyps_np else chrf_all
    comet_score = compute_comet22(srcs_all, hyps_all, refs_all) if with_comet else None

    return {
        "backend_id": backend.backend_id,
        "policy_label": label,
        "policy_id": policy,
        "wait_k": wait_k if policy == "wait_k" else "-",
        "agree_n": agree_n if "local_agreement" in policy or "la2" in policy else "-",
        "num_utterances": len(items),
        "sacrebleu_all": bleu_all,
        "chrfpp_all": chrf_all,
        "sacrebleu_np_subset": bleu_np,
        "chrfpp_np_subset": chrf_np,
        "comet22": comet_score if comet_score is not None else "N/A (CPU)",
        "al_cu_ms": round(float(np.mean(al_cu_list)), 1),
        "laal_cu_ms": round(float(np.mean(laal_cu_list)), 1),
        "laal_ca_ms": round(float(np.mean(laal_ca_list)), 1),
        "dal_ca_ms": round(float(np.mean(dal_ca_list)), 1),
        "retraction_rate_pct": round(float(np.max(retractions)), 2),
        "peak_vram_mb": backend.get_peak_vram_mb(),
    }


def save_csv(rows: List[Dict[str, Any]], out_csv: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_exp3a_pareto(rows: List[Dict[str, Any]], out_pdf: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
    out_png = os.path.splitext(out_pdf)[0] + ".png"

    waitk_rows = [r for r in rows if r["policy_id"] == "wait_k"]
    la_rows = [r for r in rows if r["policy_id"] in ("local_agreement_2", "local_agreement_3")]
    np_only = [r for r in rows if r["policy_id"] == "la2_np_guard"]
    proposed = [r for r in rows if r["policy_id"] == "la2_np_guard_visual_cue"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)

    for ax, y_key, y_title, panel_title in [
        (axes[0], "sacrebleu_all", "sacreBLEU (All Utterances) ↑", "(a) Overall Translation Quality vs. Latency"),
        (axes[1], "sacrebleu_np_subset", "sacreBLEU (Head-Final NP Subset) ↑", "(b) Inverted Noun-Phrase Subset Quality vs. Latency"),
    ]:
        if waitk_rows:
            xs = [r["laal_ca_ms"] for r in waitk_rows]
            ys = [r[y_key] for r in waitk_rows]
            ax.plot(xs, ys, marker="o", linestyle="--", color="#64748b", linewidth=1.8, label="Wait-k (k=1,3,5,7,9)")
            for r in waitk_rows:
                ax.annotate(
                    r["policy_label"],
                    (r["laal_ca_ms"], r[y_key]),
                    textcoords="offset points",
                    xytext=(4, -11),
                    fontsize=7.5,
                    color="#475569",
                )

        if la_rows:
            xs = [r["laal_ca_ms"] for r in la_rows]
            ys = [r[y_key] for r in la_rows]
            ax.plot(xs, ys, marker="s", linestyle="-.", color="#2563eb", linewidth=1.8, label="LocalAgreement-n (n=2,3)")
            for r in la_rows:
                ax.annotate(
                    r["policy_label"],
                    (r["laal_ca_ms"], r[y_key]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=8,
                    color="#1d4ed8",
                )

        if np_only:
            r = np_only[0]
            ax.scatter([r["laal_ca_ms"]], [r[y_key]], marker="^", s=95, color="#d97706", zorder=5, label="LA-2 + NP-Guard (No Visual)")
            ax.annotate(
                "LA-2+NP-Guard",
                (r["laal_ca_ms"], r[y_key]),
                textcoords="offset points",
                xytext=(8, -13),
                fontsize=8,
                color="#b45309",
                fontweight="bold",
            )

        if proposed:
            r = proposed[0]
            ax.scatter(
                [r["laal_ca_ms"]],
                [r[y_key]],
                marker="*",
                s=195,
                color="#dc2626",
                zorder=6,
                label="Proposed: LA-2 + NP-Guard + VisualCue",
            )
            ax.annotate(
                "Proposed (NP+VisualCue)",
                (r["laal_ca_ms"], r[y_key]),
                textcoords="offset points",
                xytext=(8, 7),
                fontsize=8.5,
                color="#b91c1c",
                fontweight="bold",
            )

        all_y = [r[y_key] for r in rows]
        y_span = max(2.0, max(all_y) - min(all_y))
        ax.set_ylim(min(all_y) - 0.14 * y_span, max(all_y) + 0.18 * y_span)
        ax.set_xlabel("Computation-Aware Latency LAAL_CA (ms) ↓", fontsize=9.5)
        ax.set_ylabel(y_title, fontsize=9.5)
        ax.set_title(panel_title, fontsize=10, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="lower right", fontsize=7.8, frameon=True)

    fig.suptitle(
        f"SV2 Experiment 3a: Simultaneous En→Vi Quality–Latency Pareto Trade-off ({rows[0]['backend_id']})",
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_exp3b_error_propagation(rows: List[Dict[str, Any]], out_pdf: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
    out_png = os.path.splitext(out_pdf)[0] + ".png"

    snr_conditions = ["Clean (Oracle/25dB)", "Babble 0 dB", "Babble -5 dB"]
    pipelines = [
        ("Audio-Only ASR + Wait-3", "#94a3b8", "o", "--"),
        ("Audio-Only ASR + Proposed Policy", "#f59e0b", "s", "--"),
        ("Dynamic-Gated AVSR + Wait-3", "#3b82f6", "^", "-."),
        ("Dynamic-Gated AVSR + Proposed Policy", "#dc2626", "*", "-"),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=300)
    for pipe_name, color, marker, ls in pipelines:
        ys = []
        for snr in snr_conditions:
            match = [r for r in rows if r["pipeline_variant"] == pipe_name and r["snr_condition"] == snr]
            ys.append(match[0]["sacrebleu_all"] if match else 0.0)
        lw = 2.4 if "Dynamic-Gated AVSR + Proposed" in pipe_name else 1.7
        ms = 10 if marker == "*" else 6.5
        ax.plot(snr_conditions, ys, marker=marker, markersize=ms, linestyle=ls, linewidth=lw, color=color, label=pipe_name)

    ax.set_xlabel("Acoustic Noise Condition (Babble SNR Level)", fontsize=10)
    ax.set_ylabel("Downstream Simultaneous En→Vi sacreBLEU ↑", fontsize=10)
    ax.set_title("SV2 Experiment 3b: Cross-Tier ASR→SimulMT Error Propagation", fontsize=10.8, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)


def run_all_sv2_experiments(
    backend_name: str = "cpu_sim",
    benchmark_jsonl: Optional[str] = None,
    out_csv_dir: str = "experiments_and_reports/csv_tables",
    out_fig_dir: str = "experiments_and_reports/figures_pdf",
    max_samples: int = 0,
    with_comet: bool = False,
) -> Dict[str, Any]:
    here = os.path.dirname(os.path.abspath(__file__))
    if benchmark_jsonl is None:
        benchmark_jsonl = os.path.join(here, "data", "sv2_gold_benchmark_30_envi.jsonl")

    items = load_benchmark_items(benchmark_jsonl, max_samples=max_samples)
    backend = build_translation_backend(backend_name)

    # 1. Thực nghiệm 3a: Đường cong đánh đổi Chất lượng - Độ trễ giữa 9 điểm cấu hình chính sách
    exp3a_configs = [
        ("wait_k", "Wait-1", 1, 2),
        ("wait_k", "Wait-3", 3, 2),
        ("wait_k", "Wait-5", 5, 2),
        ("wait_k", "Wait-7", 7, 2),
        ("wait_k", "Wait-9", 9, 2),
        ("local_agreement_2", "LA-2", 3, 2),
        ("local_agreement_3", "LA-3", 3, 3),
        ("la2_np_guard", "LA-2 + NP-Guard", 3, 2),
        ("la2_np_guard_visual_cue", "LA-2 + NP-Guard + VisualCue", 3, 2),
    ]
    exp3a_rows: List[Dict[str, Any]] = []
    for pol_id, label, wk, ag_n in exp3a_configs:
        row = evaluate_policy_config(
            backend=backend,
            items=items,
            policy=pol_id,
            label=label,
            wait_k=wk,
            agree_n=ag_n,
            words_per_chunk=1,
            with_comet=with_comet,
        )
        exp3a_rows.append(row)

    csv_3a = os.path.join(out_csv_dir, f"sv2_exp3a_policy_tradeoff_{backend_name}.csv")
    fig_3a = os.path.join(out_fig_dir, f"sv2_fig3a_quality_latency_pareto_{backend_name}.pdf")
    save_csv(exp3a_rows, csv_3a)
    plot_exp3a_pareto(exp3a_rows, fig_3a)

    # 2. Thực nghiệm 3b: Lan truyền lỗi liên tầng Tầng 1 (ASR/AVSR) -> Tầng 2 (SimulMT)
    snr_field_map = [
        ("Clean (Oracle/25dB)", "ref_en", "ref_en"),
        ("Babble 0 dB", "asr_audio_only_0db", "asr_dyngate_av_0db"),
        ("Babble -5 dB", "asr_audio_only_m5db", "asr_dyngate_av_m5db"),
    ]
    exp3b_rows: List[Dict[str, Any]] = []
    for snr_label, ao_field, av_field in snr_field_map:
        for tier1_name, src_field in [("Audio-Only ASR", ao_field), ("Dynamic-Gated AVSR", av_field)]:
            for pol_id, pol_short, wk in [
                ("wait_k", "Wait-3", 3),
                ("la2_np_guard_visual_cue", "Proposed Policy", 3),
            ]:
                pipe_label = f"{tier1_name} + {pol_short}"
                res = evaluate_policy_config(
                    backend=backend,
                    items=items,
                    policy=pol_id,
                    label=pipe_label,
                    wait_k=wk,
                    source_field=src_field,
                    words_per_chunk=1,
                    with_comet=with_comet,
                )
                exp3b_rows.append({
                    "backend_id": backend.backend_id,
                    "snr_condition": snr_label,
                    "tier1_upstream": tier1_name,
                    "tier2_policy": pol_short,
                    "pipeline_variant": pipe_label,
                    "sacrebleu_all": res["sacrebleu_all"],
                    "chrfpp_all": res["chrfpp_all"],
                    "sacrebleu_np_subset": res["sacrebleu_np_subset"],
                    "laal_ca_ms": res["laal_ca_ms"],
                    "retraction_rate_pct": res["retraction_rate_pct"],
                })

    csv_3b = os.path.join(out_csv_dir, f"sv2_exp3b_error_propagation_{backend_name}.csv")
    fig_3b = os.path.join(out_fig_dir, f"sv2_fig3b_error_propagation_snr_{backend_name}.pdf")
    save_csv(exp3b_rows, csv_3b)
    plot_exp3b_error_propagation(exp3b_rows, fig_3b)

    return {
        "csv_3a": csv_3a,
        "fig_3a": fig_3a,
        "csv_3b": csv_3b,
        "fig_3b": fig_3b,
        "exp3a_rows": exp3a_rows,
        "exp3b_rows": exp3b_rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SV2: Chạy Thực nghiệm 3a (Policy Pareto) & 3b (Error Propagation)")
    parser.add_argument(
        "--backend",
        default="cpu_sim",
        choices=["cpu_sim", "envit5", "qwen2.5_3b_4bit", "nllb_600m"],
        help="Chọn backend dịch luồng ('cpu_sim' chạy ngay trên laptop; các lựa chọn khác dùng trên Kaggle/Colab GPU)",
    )
    parser.add_argument("--benchmark-jsonl", default=None, help="Đường dẫn tập chuẩn JSONL (mặc định: 30 câu TED/LRS3)")
    parser.add_argument("--max-samples", type=int, default=0, help="Giới hạn số câu chạy nhanh (0 = toàn bộ)")
    parser.add_argument("--with-comet", action="store_true", help="Bật chấm điểm ngữ nghĩa COMET-22 trên GPU")
    args = parser.parse_args()

    out = run_all_sv2_experiments(
        backend_name=args.backend,
        benchmark_jsonl=args.benchmark_jsonl,
        max_samples=args.max_samples,
        with_comet=args.with_comet,
    )
    print(f"[SV2] Hoàn tất Thực nghiệm 3 ({args.backend}):")
    print(f"  - Bảng 3a (CSV) : {out['csv_3a']}")
    print(f"  - Hình 3a (PDF) : {out['fig_3a']}")
    print(f"  - Bảng 3b (CSV) : {out['csv_3b']}")
    print(f"  - Hình 3b (PDF) : {out['fig_3b']}")
