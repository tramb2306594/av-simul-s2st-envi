"""Bộ Unit Test chuyên sâu cho toàn bộ Module Tầng 1 của Sinh viên 1 (chạy 100% trên Laptop CPU)."""
import os
import tempfile
import unittest
import cv2
import numpy as np

from common.schemas import Tier1AVSREvent
from tier1_avsr.avsr_worker import AVSRWorker, export_tier1_events_jsonl
from tier1_avsr.dynamic_gating import compute_dynamic_modality_gate, compute_gate_trajectory
from tier1_avsr.eval_avsr_metrics import (
    compute_cla_asr_latency_ms,
    compute_relative_werr_pct,
    compute_wer_cer,
)
from tier1_avsr.mouth_roi import MouthROIExtractor
from tier1_avsr.noise_occlusion_mixer import (
    generate_benchmark_noise_track,
    measure_empirical_snr_db,
    mix_audio_at_snr_db,
    simulate_visual_occlusion,
)
from tier1_avsr.run_sv1_experiments import run_sv1_sweeps
from tier1_avsr.vad_snr import OnlineVADSNREstimator
from tier2_simulmt.simulmt_worker import SimulMTWorker
from tier3_tts_system.adaptive_pacing_tts import TTSWorker


def _make_clear_mouth_frames(num_frames: int = 8, mouth_open: bool = True) -> np.ndarray:
    frames = np.full((num_frames, 96, 96), 210, dtype=np.uint8)
    for i in range(num_frames):
        img = frames[i]
        cv2.ellipse(img, (48, 48), (28, 16 if mouth_open else 6), 0, 0, 360, 110, -1)
        if mouth_open:
            cv2.ellipse(img, (48, 48), (20, 11), 0, 0, 360, 18, -1)
        else:
            cv2.line(img, (26, 48), (70, 48), 55, 2)
    return frames


class TestSV1Tier1Module(unittest.TestCase):
    def test_mouth_roi_confidence_and_occlusion_sensitivity(self):
        extractor = MouthROIExtractor(tau_conf=0.50)
        clear_open = _make_clear_mouth_frames(6, mouth_open=True)
        feat_open = extractor.process_chunk(clear_open)
        self.assertEqual(feat_open.roi_tensor.shape, (6, 88, 88))
        self.assertGreater(feat_open.lip_confidence, 0.55)
        self.assertGreater(feat_open.mouth_aspect_ratio, 0.05)
        self.assertFalse(feat_open.visual_pause_cue)

        # Khi môi khép rõ nét >= 3 khung hình liên tiếp -> visual_pause_cue bật True
        clear_closed = _make_clear_mouth_frames(5, mouth_open=False)
        feat_closed = extractor.process_chunk(clear_closed)
        self.assertGreater(feat_closed.lip_confidence, 0.50)
        self.assertLessEqual(feat_closed.mouth_aspect_ratio, 0.05)
        self.assertTrue(feat_closed.visual_pause_cue)

        # Kiểm tra cả 3 chế độ mất/che mặt đều làm giảm mạnh lip_confidence xuống dưới ngưỡng tau_conf
        for occ_mode in ("zero_frame_head_turn", "mouth_box_mask", "gaussian_blur_sigma5"):
            occluded = simulate_visual_occlusion(clear_open, occlusion_ratio=1.0, mode=occ_mode)
            feat_occ = extractor.process_chunk(occluded)
            self.assertLess(feat_occ.lip_confidence, 0.35, msg=f"Thất bại với mode={occ_mode}")

    def test_vad_and_online_snr_estimator(self):
        vad = OnlineVADSNREstimator(sample_rate=16000, frame_ms=40, min_silence_ms=400)
        t = np.arange(16000, dtype=np.float32) / 16000.0
        low_noise = 0.01 * np.random.default_rng(1).standard_normal(8000).astype(np.float32)
        stat_sil = vad.process_audio_chunk(low_noise)
        self.assertFalse(stat_sil.is_speech)

        speech_sig = (0.45 * np.sin(2.0 * np.pi * 180.0 * t[:8000]) + low_noise).astype(np.float32)
        stat_sp = vad.process_audio_chunk(speech_sig)
        self.assertTrue(stat_sp.is_speech)
        self.assertGreater(stat_sp.estimated_snr_db, 10.0)

        # Khoảng lặng >= 400ms sau khi đã nói phải kích hoạt is_utterance_end
        stat_end = vad.process_audio_chunk(low_noise)
        self.assertTrue(stat_end.is_utterance_end)

    def test_exact_snr_mixing_and_gating_variants(self):
        t = np.linspace(0.0, 2.0, 32000, dtype=np.float32)
        clean = 0.4 * np.sin(2.0 * np.pi * 200.0 * t)
        noise = generate_benchmark_noise_track(32000, noise_type="musan_babble_30spk")

        for target_snr in (10.0, 0.0, -5.0):
            mixed = mix_audio_at_snr_db(clean, noise, snr_db=target_snr)
            # Khi không bị nén đỉnh (peak < 0.98), SNR thực nghiệm phải khớp tuyệt đối sai số < 0.15 dB
            if float(np.max(np.abs(mixed))) < 0.97:
                measured = measure_empirical_snr_db(clean, mixed, is_noise_only=False)
                self.assertAlmostEqual(measured, target_snr, delta=0.15)

        traj = compute_gate_trajectory([0.92, 0.12, 0.90], snr_dbs=-5.0, fusion_mode="soft_confidence_snr_gate")
        self.assertEqual(len(traj), 3)
        self.assertGreater(traj[0], 0.85)
        self.assertLess(traj[1], 0.05)
        self.assertEqual(compute_dynamic_modality_gate(0.2, -5.0, fusion_mode="no_gating_static"), 1.0)
        self.assertEqual(compute_dynamic_modality_gate(0.2, -5.0, fusion_mode="hard_threshold_switch"), 0.0)

    def test_streaming_avsr_worker_and_tier2_tier3_compatibility(self):
        # Giả lập backend trả về câu dài dần theo độ dài audio trong Rolling Buffer
        full_words = "Today we present a highly reliable multimodal medical diagnosis system.".split()

        def _growing_backend(rolling_aud: np.ndarray, rolling_rois: np.ndarray, gate: float) -> str:
            sec = len(rolling_aud) / 16000.0
            k = min(len(full_words), max(2, int(round(sec * 3.5))))
            return " ".join(full_words[:k])

        t = np.arange(int(3.0 * 16000), dtype=np.float32) / 16000.0
        audio = (0.35 * np.sin(2.0 * np.pi * 190.0 * t)).astype(np.float32)
        frames = _make_clear_mouth_frames(int(3.0 * 25), mouth_open=True)

        worker = AVSRWorker(
            fusion_mode="dynamic_gated_av",
            min_chunk_sec=0.5,
            alignatt_frame_margin=8,
            tau_conf=0.50,
            backend_transcribe_fn=_growing_backend,
            avsr_policy="alignatt",
        )
        events, final_en = worker.process_stream(audio, frames, session_id="sv1_unit_stream", override_snr_db=0.0)
        self.assertEqual(len(events), 6)
        self.assertEqual(final_en, " ".join(full_words))
        self.assertTrue(events[-1].is_utterance_end)

        # Kiểm tra nối trực tiếp đầu ra thật của SV1 sang SimulMTWorker (SV2) và TTSWorker (SV3)
        t2_events, vi_txt = SimulMTWorker().process_events(events)
        self.assertGreaterEqual(len(t2_events), 1)
        self.assertTrue(len(vi_txt) > 0)
        wav, t3_logs = TTSWorker().process_events(t2_events)
        self.assertGreater(len(wav), 1000)
        self.assertEqual(len(t3_logs), len(t2_events))

        # Kiểm tra JSONL export & round-trip
        with tempfile.TemporaryDirectory() as tmpdir:
            jpath = os.path.join(tmpdir, "t1.jsonl")
            n_written = export_tier1_events_jsonl(events, jpath)
            self.assertEqual(n_written, 6)
            with open(jpath, "r", encoding="utf-8") as fin:
                first_ev = Tier1AVSREvent.from_json(fin.readline())
            self.assertEqual(first_ev.session_id, "sv1_unit_stream")

    def test_metrics_and_experiment_runner_dry_run(self):
        m = compute_wer_cer(["Today we present a system."], ["today we present system"])
        self.assertAlmostEqual(m["wer_pct"], 20.0, places=1)
        self.assertAlmostEqual(compute_relative_werr_pct(40.0, 20.0), 50.0, places=1)

        mock_evs = list(AVSRWorker().stream_from_mock())
        self.assertGreater(compute_cla_asr_latency_ms(mock_evs), 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            outputs = run_sv1_sweeps(mode="dry-run-cpu", out_dir=tmpdir)
            for key, path in outputs.items():
                self.assertTrue(os.path.isfile(path), msg=f"Thiếu tệp đầu ra {key}: {path}")
                self.assertGreater(os.path.getsize(path), 100)


if __name__ == "__main__":
    unittest.main()
