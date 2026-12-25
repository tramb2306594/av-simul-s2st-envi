"""Bộ Unit Test tự động chạy 100% trên Laptop CPU xác nhận code của cả 3 SV khớp giao thức chuẩn."""
import unittest
import numpy as np

from common.schemas import Tier1AVSREvent, Tier2SimulMTEvent
from tier1_avsr.dynamic_gating import compute_dynamic_modality_gate, detect_visual_pause_cue
from tier1_avsr.noise_occlusion_mixer import mix_audio_at_snr_db, simulate_visual_occlusion
from tier2_simulmt.commit_policies import decide_commit_length
from tier2_simulmt.eval_simulmt_metrics import compute_laal_ms
from tier3_tts_system.vi_text_normalizer import normalize_vietnamese_spoken_text
from tier3_tts_system.adaptive_pacing_tts import compute_adaptive_pacing_speed, cosine_crossfade_chunks
from tier3_tts_system.orchestrator import PipelineOrchestrator
from tier1_avsr.avsr_worker import AVSRWorker
from tier2_simulmt.simulmt_worker import SimulMTWorker
from tier3_tts_system.adaptive_pacing_tts import TTSWorker


class TestThesisPipelineCPU(unittest.TestCase):
    def test_sv1_dynamic_gate_and_occlusion(self):
        # Khi mất mặt (lip_confidence = 0.15), cổng động phải hạ về gần 0 để bảo vệ nhánh âm thanh
        g_occluded = compute_dynamic_modality_gate(lip_confidence=0.15, snr_db=-5.0)
        # Khi mặt rõ (lip_confidence = 0.95) và ồn nặng (-5 dB), cổng động phải mở cao (> 0.85)
        g_noisy_clear = compute_dynamic_modality_gate(lip_confidence=0.95, snr_db=-5.0)
        self.assertLess(g_occluded, 0.05)
        self.assertGreater(g_noisy_clear, 0.85)
        self.assertTrue(detect_visual_pause_cue([0.18, 0.03, 0.02, 0.02], lip_confidence=0.9))

        clean = np.sin(np.linspace(0, 50, 16000)).astype(np.float32) * 0.5
        noise = np.cos(np.linspace(0, 90, 16000)).astype(np.float32) * 0.5
        mixed = mix_audio_at_snr_db(clean, noise, snr_db=0.0)
        self.assertEqual(len(mixed), 16000)

        frames = np.ones((20, 88, 88), dtype=np.uint8) * 128
        occ = simulate_visual_occlusion(frames, occlusion_ratio=0.5, mode="zero_frame")
        self.assertEqual(int(np.sum(occ.sum(axis=(1, 2)) == 0)), 10)

    def test_sv2_np_guard_and_laal(self):
        # Đang lửng ở tính từ 'reliable' chưa tới danh từ chính -> NP-Guard phải giữ lại (không tăng độ dài chốt)
        t_len, reason, held = decide_commit_length(
            policy="la2_np_guard_visual_cue",
            active_en_words=["Today", "we", "present", "a", "highly", "reliable"],
            prev_vi_words=["Hôm", "nay", "chúng", "tôi", "giới", "thiệu", "một"],
            curr_vi_words=["Hôm", "nay", "chúng", "tôi", "giới", "thiệu", "một", "đáng"],
            already_committed_len=6,
            visual_pause_cue=False,
            is_utterance_end=False,
            held_steps=0,
        )
        self.assertEqual(t_len, 6)
        self.assertEqual(reason, "np_guard_hold")
        self.assertEqual(held, 1)

        laal = compute_laal_ms([1200, 1800, 2500, 3100], source_duration_ms=3000, pred_word_count=4, ref_word_count=4)
        self.assertGreater(laal, 0.0)

    def test_sv3_normalizer_pacing_and_crossfade(self):
        norm = normalize_vietnamese_spoken_text("Năm 2025 AI giảm 25% lỗi ở -5 dB")
        self.assertIn("hai nghìn không trăm hai mươi lăm", norm)
        self.assertIn("hai mươi lăm phần trăm", norm)
        self.assertEqual(compute_adaptive_pacing_speed(600.0), 1.00)
        self.assertGreater(compute_adaptive_pacing_speed(2200.0), 1.08)

        c1 = np.ones(4000, dtype=np.float32) * 0.3
        c2 = np.ones(4000, dtype=np.float32) * 0.3
        merged = cosine_crossfade_chunks(c1, c2, sample_rate=22050, crossfade_ms=20)
        self.assertLess(len(merged), 8000)

    def test_end_to_end_3_students_contract(self):
        orch = PipelineOrchestrator(AVSRWorker(), SimulMTWorker(), TTSWorker())
        res = orch.run_mock_end_to_end()
        self.assertEqual(len(res["t1_events"]), 6)
        self.assertGreaterEqual(len(res["t2_events"]), 2)
        self.assertGreater(res["audio_samples"], 1000)
        # Kiểm tra JSON round-trip không mất trường dữ liệu
        rt1 = Tier1AVSREvent.from_json(res["t1_events"][0].to_json())
        rt2 = Tier2SimulMTEvent.from_json(res["t2_events"][0].to_json())
        self.assertEqual(rt1.session_id, rt2.session_id)


if __name__ == "__main__":
    unittest.main()
