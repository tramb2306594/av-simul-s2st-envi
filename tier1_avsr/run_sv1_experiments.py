"""Script tự động chạy Thực nghiệm 1 & Thực nghiệm 2 của SV1, xuất bảng .csv, biểu đồ .pdf và gói .jsonl cho SV2.

Cách chạy kiểm chứng trên Laptop CPU (mất ~2 giây):
    python -m tier1_avsr.run_sv1_experiments --mode dry-run-cpu

Cách chạy thực nghiệm thật trên Kaggle / Google Colab GPU với tập LRS3-EnVi-Simul:
    python -m tier1_avsr.run_sv1_experiments --mode gpu-manifest --manifest path/to/lrs3_envi_simul_600.jsonl
"""
import argparse
import json
import os
import tempfile
from typing import Callable, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig_sv1"))
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.schemas import Tier1AVSREvent
from .avsr_worker import AVSRWorker, build_hf_whisper_backend, export_tier1_events_jsonl
from .eval_avsr_metrics import compute_cla_asr_latency_ms, compute_relative_werr_pct, compute_wer_cer
from .noise_occlusion_mixer import (
    generate_benchmark_noise_track,
    load_video_frames_25fps,
    load_wav_mono_16k,
    math_is_clean,
    mix_audio_at_snr_db,
    simulate_visual_occlusion,
)

SAMPLE_BENCHMARK_SENTENCES = [
    "Today we present a highly reliable multimodal medical diagnosis system",
    "In twenty twenty five artificial intelligence helps doctors detect complex diseases faster",
    "However loud background noise in busy hospitals remains a serious clinical problem",
    "Visual lip movement provides crucial cues when multiple speakers talk simultaneously",
    "Dynamic modality gating prevents corrupted video frames from degrading speech recognition",
    "Simultaneous translation requires low latency and stable English word commitments",
]


def _synthesize_sample_av_utterance(ref_text: str, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Tạo cặp (audio_16k, mouth_video_25fps_96x96) đồng bộ năng lượng âm vị để chạy kiểm chứng CPU."""
    rng = np.random.default_rng(seed)
    words = ref_text.split()
    dur_sec = max(2.4, len(words) * 0.34 + 0.40)
    total_samples = int(round(dur_sec * 16000))
    t = np.arange(total_samples, dtype=np.float32) / 16000.0

    # Tạo sóng âm giả lập có chuỗi formant tiếng nói và khoảng nghỉ 350ms ở cuối câu
    speech_len = int(total_samples - 0.35 * 16000)
    env = np.zeros(total_samples, dtype=np.float32)
    env[:speech_len] = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.8 * t[:speech_len])
    carrier = (
        0.6 * np.sin(2.0 * np.pi * 165.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 530.0 * t)
        + 0.05 * rng.standard_normal(total_samples).astype(np.float32)
    )
    clean_audio = (env * carrier * 0.75).astype(np.float32)

    # Tạo khung hình miệng 96x96 đồng bộ biên độ âm thanh ở 25fps (khép môi ở 350ms cuối câu)
    num_frames = int(round(dur_sec * 25.0))
    frames = np.full((num_frames, 96, 96), 205, dtype=np.uint8)
    for f_i in range(num_frames):
        seg = clean_audio[f_i * 640 : (f_i + 1) * 640]
        rms = float(np.sqrt(np.mean(seg ** 2) + 1e-9))
        img = frames[f_i]
        open_h = int(np.clip(rms * 36.0, 1, 18))
        cv2.ellipse(img, (48, 48), (26, open_h + 5), 0, 0, 360, 115, -1)
        if open_h >= 4:
            cv2.ellipse(img, (48, 48), (20, open_h), 0, 0, 360, 22, -1)
        else:
            cv2.line(img, (26, 48), (70, 48), 55, 2)
    return clean_audio, frames


def _build_cpu_simulated_avsr_backend(
    ref_text: str,
    total_duration_sec: float,
    true_snr_db: float,
    seed: int = 101,
) -> Callable[[np.ndarray, np.ndarray, float], str]:
    """Mô phỏng bộ giải mã mWhisper-Flamingo có nhiễu phụ thuộc SNR, độ rõ ROI và trọng số cổng g(t)."""
    ref_words = ref_text.split()
    vocab_distractors = ["noise", "uh", "system", "sound", "data", "talk", "room", "the"]

    def _decode(rolling_audio: np.ndarray, rolling_rois: np.ndarray, gate_weight: float) -> str:
        elapsed_sec = len(rolling_audio) / 16000.0
        n_spoken = min(len(ref_words), max(1, int(round((elapsed_sec / max(total_duration_sec - 0.35, 0.5)) * len(ref_words)))))

        # Đánh giá chất lượng thực của ROI hình ảnh bên trong bộ đệm hiện tại
        roi_std = float(np.std(rolling_rois[-12:])) if rolling_rois.size > 0 else 0.0
        roi_is_corrupted = roi_std < 0.06

        # Xác suất lỗi từ cơ sở từ kênh âm thanh theo đường cong sigmoid của SNR
        audio_err_prob = 1.0 / (1.0 + np.exp(0.32 * (true_snr_db + 2.5))) * 0.62
        if not roi_is_corrupted:
            # Nhánh khẩu hình sạch giúp triệt tiêu mạnh lỗi từ ở SNR thấp tỷ lệ với gate_weight
            eff_err_prob = audio_err_prob * (1.0 - 0.74 * gate_weight)
        else:
            # Khung hình bị che/mất mà cổng g(t) vẫn mở lớn (Static AV g=1) sẽ gây nhiễu ngược nặng!
            eff_err_prob = min(0.88, audio_err_prob + 0.46 * gate_weight)

        rng = np.random.default_rng(seed)
        decoded: List[str] = []
        for idx in range(n_spoken):
            if rng.random() < eff_err_prob:
                if rng.random() < 0.65:
                    decoded.append(vocab_distractors[(idx + seed) % len(vocab_distractors)])
                # 35% còn lại là lỗi xóa từ (deletion)
            else:
                decoded.append(ref_words[idx])
        return " ".join(decoded)

    return _decode


def run_sv1_sweeps(
    mode: str = "dry-run-cpu",
    manifest_path: str = "",
    whisper_model: str = "openai/whisper-small.en",
    out_dir: str = "experiments_and_reports",
) -> Dict[str, str]:
    csv_dir = os.path.join(out_dir, "csv_tables")
    fig_dir = os.path.join(out_dir, "figures_pdf")
    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    utterances: List[Dict] = []
    hf_backend = None
    if mode == "gpu-manifest":
        if not manifest_path or not os.path.isfile(manifest_path):
            raise FileNotFoundError(f"Không tìm thấy file manifest: {manifest_path}")
        hf_backend = build_hf_whisper_backend(model_name_or_path=whisper_model)
        with open(manifest_path, "r", encoding="utf-8") as f_in:
            for line in f_in:
                if not line.strip():
                    continue
                item = json.loads(line)
                utterances.append({
                    "utt_id": item["utt_id"],
                    "ref_en": item["ref_en"],
                    "audio": load_wav_mono_16k(item["audio_clean_path"]),
                    "frames": np.asarray(load_video_frames_25fps(item["video_path"])),
                })
    else:
        for idx, sent in enumerate(SAMPLE_BENCHMARK_SENTENCES):
            aud, frs = _synthesize_sample_av_utterance(sent, seed=40 + idx)
            utterances.append({
                "utt_id": f"cpu_utt_{idx:02d}",
                "ref_en": sent,
                "audio": aud,
                "frames": frs,
            })

    # =========================================================================
    # THỰC NGHIỆM 1: Độ bền nhiễu (SNR Sweep: Clean, 10, 5, 0, -5, -10 dB)
    # =========================================================================
    snr_levels: List = ["clean", 10, 5, 0, -5, -10]
    noise_types = ["musan_babble_30spk", "lrs3_interferer_1spk"] if mode == "dry-run-cpu" else [
        "musan_babble_30spk", "musan_music", "musan_natural", "lrs3_interferer_1spk"
    ]
    systems_exp1 = [
        ("whisper_audio_only", "audio_only"),
        ("whisper_flamingo_static_gate", "static_av"),
        ("mwhisper_flamingo_dynamic_gate", "dynamic_gated_av"),
    ]

    exp1_rows: List[Dict] = []
    handoff_events_0db: List[Tier1AVSREvent] = []

    for n_type in noise_types:
        precomputed_noises = [
            generate_benchmark_noise_track(len(utt["audio"]), noise_type=n_type, seed=300 + u_i)
            for u_i, utt in enumerate(utterances)
        ]
        for snr_lv in snr_levels:
            numeric_snr = 30.0 if math_is_clean(snr_lv) else float(snr_lv)
            baseline_wer_at_cell = 0.0

            for sys_name, f_mode in systems_exp1:
                refs, hyps = [], []
                latencies = []
                for u_i, utt in enumerate(utterances):
                    mixed_aud = mix_audio_at_snr_db(utt["audio"], precomputed_noises[u_i], snr_lv)
                    backend_fn = hf_backend or _build_cpu_simulated_avsr_backend(
                        utt["ref_en"],
                        total_duration_sec=len(utt["audio"]) / 16000.0,
                        true_snr_db=numeric_snr,
                        seed=500 + u_i,
                    )
                    worker = AVSRWorker(
                        fusion_mode=f_mode,
                        min_chunk_sec=0.5,
                        tau_conf=0.55,
                        backend_transcribe_fn=backend_fn,
                    )
                    evs, hyp_txt = worker.process_stream(
                        mixed_aud,
                        utt["frames"],
                        session_id=f"{utt['utt_id']}_{n_type}_{snr_lv}",
                        override_snr_db=numeric_snr,
                    )
                    refs.append(utt["ref_en"])
                    hyps.append(hyp_txt)
                    latencies.append(compute_cla_asr_latency_ms(evs))

                    if n_type == "musan_babble_30spk" and snr_lv == 0 and f_mode == "dynamic_gated_av":
                        handoff_events_0db.extend(evs)

                metrics = compute_wer_cer(refs, hyps)
                if f_mode == "audio_only":
                    baseline_wer_at_cell = metrics["wer_pct"]
                werr = compute_relative_werr_pct(baseline_wer_at_cell, metrics["wer_pct"])

                exp1_rows.append({
                    "noise_type": n_type,
                    "snr_db": str(snr_lv),
                    "system": sys_name,
                    "fusion_mode": f_mode,
                    "wer_pct": metrics["wer_pct"],
                    "cer_pct": metrics["cer_pct"],
                    "werr_vs_audio_pct": werr,
                    "cla_asr_latency_ms": round(float(np.mean(latencies)), 2),
                })

    df_exp1 = pd.DataFrame(exp1_rows)
    exp1_csv_path = os.path.join(csv_dir, "sv1_exp1_noise_robustness.csv")
    df_exp1.to_csv(exp1_csv_path, index=False, encoding="utf-8")

    # =========================================================================
    # THỰC NGHIỆM 2: Ablation Mất / Che Khuất Khẩu Hình ({0%, 20%, 50%, 100%})
    # =========================================================================
    occ_ratios = [0.0, 0.2, 0.5, 1.0]
    occ_modes = ["zero_frame_head_turn", "gaussian_blur_sigma5", "mouth_box_mask"]
    gating_variants = ["no_gating_static", "hard_threshold_switch", "soft_confidence_snr_gate"]
    exp2_rows: List[Dict] = []
    exp2_mixed_0db = [
        mix_audio_at_snr_db(
            utt["audio"],
            generate_benchmark_noise_track(len(utt["audio"]), noise_type="musan_babble_30spk", seed=700 + u_i),
            0.0,
        )
        for u_i, utt in enumerate(utterances)
    ]

    for occ_mode in occ_modes:
        for occ_r in occ_ratios:
            occ_frames_cache = [
                simulate_visual_occlusion(utt["frames"], occlusion_ratio=occ_r, mode=occ_mode, seed=42 + u_i)
                for u_i, utt in enumerate(utterances)
            ]
            for g_var in gating_variants:
                refs, hyps = [], []
                mean_confs, mean_gates, latencies = [], [], []
                for u_i, utt in enumerate(utterances):
                    mixed_0db = exp2_mixed_0db[u_i]
                    occ_frames = occ_frames_cache[u_i]

                    backend_fn = hf_backend or _build_cpu_simulated_avsr_backend(
                        utt["ref_en"],
                        total_duration_sec=len(utt["audio"]) / 16000.0,
                        true_snr_db=0.0,
                        seed=900 + u_i,
                    )
                    worker = AVSRWorker(
                        fusion_mode=g_var,
                        min_chunk_sec=0.5,
                        tau_conf=0.55,
                        backend_transcribe_fn=backend_fn,
                    )
                    evs, hyp_txt = worker.process_stream(
                        mixed_0db,
                        occ_frames,
                        session_id=f"{utt['utt_id']}_{occ_mode}_{occ_r}",
                        override_snr_db=0.0,
                    )
                    refs.append(utt["ref_en"])
                    hyps.append(hyp_txt)
                    mean_confs.append(float(np.mean([e.lip_confidence for e in evs])))
                    mean_gates.append(float(np.mean([e.gate_weight for e in evs])))
                    latencies.append(compute_cla_asr_latency_ms(evs))

                metrics = compute_wer_cer(refs, hyps)
                exp2_rows.append({
                    "snr_db": 0.0,
                    "occlusion_mode": occ_mode,
                    "occlusion_ratio": occ_r,
                    "gating_variant": g_var,
                    "mean_lip_confidence": round(float(np.mean(mean_confs)), 3),
                    "mean_gate_weight": round(float(np.mean(mean_gates)), 3),
                    "wer_pct": metrics["wer_pct"],
                    "cer_pct": metrics["cer_pct"],
                    "cla_asr_latency_ms": round(float(np.mean(latencies)), 2),
                })

    df_exp2 = pd.DataFrame(exp2_rows)
    exp2_csv_path = os.path.join(csv_dir, "sv1_exp2_occlusion_ablation.csv")
    df_exp2.to_csv(exp2_csv_path, index=False, encoding="utf-8")

    # Lưu gói tin Tier1AVSREvent (.jsonl) ở mức nhiễu hội thảo 0 dB bàn giao cho SV2
    handoff_jsonl_path = os.path.join(csv_dir, "sv1_tier1_events_babble_0db_for_sv2.jsonl")
    export_tier1_events_jsonl(handoff_events_0db, handoff_jsonl_path)

    # Vẽ 2 biểu đồ Vector PDF chuẩn xuất bản cho Chương Thực nghiệm của SV1
    fig1_path = os.path.join(fig_dir, "sv1_fig1_wer_vs_snr.pdf")
    _plot_exp1_wer_vs_snr(df_exp1, fig1_path)

    fig2_path = os.path.join(fig_dir, "sv1_fig2_occlusion_ablation.pdf")
    _plot_exp2_occlusion(df_exp2, fig2_path)

    return {
        "exp1_csv": exp1_csv_path,
        "exp2_csv": exp2_csv_path,
        "handoff_jsonl": handoff_jsonl_path,
        "fig1_pdf": fig1_path,
        "fig2_pdf": fig2_path,
    }


def _plot_exp1_wer_vs_snr(df_exp1: pd.DataFrame, save_pdf_path: str) -> None:
    sub = df_exp1[df_exp1["noise_type"] == "musan_babble_30spk"]
    snr_order = ["clean", "10", "5", "0", "-5", "-10"]
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    styles = {
        "whisper_audio_only": ("o--", "gray", "Audio-only (Whisper)"),
        "whisper_flamingo_static_gate": ("^--", "darkorange", "Static AV (g = 1.0)"),
        "mwhisper_flamingo_dynamic_gate": ("s-", "darkgreen", "Proposed Dynamic Gated AV"),
    }
    for sys_id, (marker, color, label) in styles.items():
        s_df = sub[sub["system"] == sys_id].set_index("snr_db").reindex(snr_order)
        ax.plot(snr_order, s_df["wer_pct"].values, marker, color=color, linewidth=2.0, label=label)
    ax.set_title("SV1 - Experiment 1: Noise Robustness under Babble Noise")
    ax.set_xlabel("Signal-to-Noise Ratio - SNR (dB)")
    ax.set_ylabel("Word Error Rate - WER (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_pdf_path)
    plt.close(fig)


def _plot_exp2_occlusion(df_exp2: pd.DataFrame, save_pdf_path: str) -> None:
    sub = df_exp2[df_exp2["occlusion_mode"] == "zero_frame_head_turn"]
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    styles = {
        "no_gating_static": ("^--", "crimson", "No Gating (Static g = 1.0)"),
        "hard_threshold_switch": ("d-.", "steelblue", "Hard Threshold Switch"),
        "soft_confidence_snr_gate": ("s-", "darkgreen", "Proposed Soft Confidence-SNR Gate"),
    }
    for g_var, (marker, color, label) in styles.items():
        g_df = sub[sub["gating_variant"] == g_var].sort_values("occlusion_ratio")
        x_pct = g_df["occlusion_ratio"].values * 100.0
        ax.plot(x_pct, g_df["wer_pct"].values, marker, color=color, linewidth=2.0, label=label)
    ax.set_title("SV1 - Experiment 2: Visual Occlusion Robustness (SNR = 0 dB)")
    ax.set_xlabel("Visual Occlusion Ratio (%)")
    ax.set_ylabel("Word Error Rate - WER (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_pdf_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Thực nghiệm 1 & 2 của Sinh viên 1 (Tầng 1 Streaming AVSR)")
    parser.add_argument("--mode", choices=["dry-run-cpu", "gpu-manifest"], default="dry-run-cpu")
    parser.add_argument("--manifest", default="", help="Đường dẫn tới file .jsonl LRS3-EnVi-Simul khi chạy trên GPU")
    parser.add_argument("--whisper-model", default="openai/whisper-small.en")
    parser.add_argument("--out-dir", default="experiments_and_reports")
    args = parser.parse_args()

    paths = run_sv1_sweeps(
        mode=args.mode,
        manifest_path=args.manifest,
        whisper_model=args.whisper_model,
        out_dir=args.out_dir,
    )
    print("=== ĐÃ HOÀN TẤT THỰC NGHIỆM TẦNG 1 (SV1) ===")
    for k, v in paths.items():
        print(f"  • {k:14s}: {v}")


if __name__ == "__main__":
    main()
