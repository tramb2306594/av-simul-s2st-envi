"""Bộ Kiểm thử Tự động Chuyên sâu cho Phần việc của Sinh viên 2 (SV2)."""
import os
import unittest

from dataset_tools.llm_draft_and_cross_verify import (
    check_syllable_speaking_rate,
    compute_cross_review_iaa,
)
from dataset_tools.select_600_lrs3_candidates import estimate_proportional_word_alignments
from tier2_simulmt.commit_policies import (
    decide_commit_length,
    is_unfinished_english_np,
    longest_common_word_prefix_n,
)
from tier2_simulmt.eval_simulmt_metrics import (
    compute_al_ms,
    compute_corpus_bleu,
    compute_corpus_chrfpp,
    compute_dal_ms,
    compute_laal_ms,
    compute_retraction_rate,
    evaluate_utterance_simultaneous,
)
from tier2_simulmt.neural_backends import build_translation_backend
from tier2_simulmt.run_sv2_experiments import evaluate_policy_config, load_benchmark_items
from tier2_simulmt.simulmt_worker import SimulMTWorker


class TestSV2SimulMTModule(unittest.TestCase):
    def test_np_boundary_detector_morphology_and_exceptions(self):
        # Đang lửng ở mạo từ, sở hữu cách, trạng từ, tính từ hình thái học -> True
        self.assertTrue(is_unfinished_english_np(["Today", "we", "built", "an"])[0])
        self.assertTrue(is_unfinished_english_np(["from", "a", "coworker's"])[0])
        self.assertTrue(is_unfinished_english_np(["a", "highly", "collaborative"])[0])
        self.assertTrue(is_unfinished_english_np(["an", "entire", "layer", "of"])[0])

        # Danh từ kết thúc bằng -al/-ic nằm trong danh sách ngoại lệ hoặc đã có dấu ngắt câu -> False
        self.assertFalse(is_unfinished_english_np(["in", "this", "hospital"])[0])
        self.assertFalse(is_unfinished_english_np(["listen", "to", "music"])[0])
        self.assertFalse(is_unfinished_english_np(["very", "reliable,"])[0])
        self.assertFalse(is_unfinished_english_np(["medical", "diagnosis", "system."])[0])

    def test_all_4_commit_policies_and_zero_retraction(self):
        # 1. LA-3 cần tối thiểu 3 bước lịch sử đồng thuận
        h1 = ["Hôm", "nay", "chúng", "tôi"]
        h2 = ["Hôm", "nay", "chúng", "tôi", "giới"]
        h3 = ["Hôm", "nay", "chúng", "tôi", "giới", "thiệu"]
        self.assertEqual(longest_common_word_prefix_n([h1, h2, h3]), 4)

        t_la3, r_la3, _ = decide_commit_length(
            policy="local_agreement_3",
            active_en_words=["Today", "we", "present"],
            prev_vi_words=h2,
            curr_vi_words=h3,
            already_committed_len=2,
            visual_pause_cue=False,
            is_utterance_end=False,
            held_steps=0,
            agree_n=3,
            hypotheses_history=[h1, h2, h3],
        )
        self.assertEqual(t_la3, 4)
        self.assertEqual(r_la3, "local_agreement")

        # 2. Khi NP đang lửng: `la2_np_guard` giữ lại, còn `la2_np_guard_visual_cue` có cờ khép môi được phép mở chốt
        en_partial = ["Today", "we", "present", "a", "highly", "reliable"]
        prev_vi = ["Hôm", "nay", "chúng", "tôi", "giới", "thiệu"]
        curr_vi = ["Hôm", "nay", "chúng", "tôi", "giới", "thiệu", "một"]

        t_hold, r_hold, held = decide_commit_length(
            policy="la2_np_guard",
            active_en_words=en_partial,
            prev_vi_words=prev_vi,
            curr_vi_words=curr_vi,
            already_committed_len=5,
            visual_pause_cue=True,  # Bản ablation không dùng cờ thị giác nên vẫn phải hold
            is_utterance_end=False,
            held_steps=0,
        )
        self.assertEqual(t_hold, 5)
        self.assertEqual(r_hold, "np_guard_hold")
        self.assertEqual(held, 1)

        t_vis, r_vis, held_vis = decide_commit_length(
            policy="la2_np_guard_visual_cue",
            active_en_words=en_partial,
            prev_vi_words=prev_vi,
            curr_vi_words=curr_vi,
            already_committed_len=5,
            visual_pause_cue=True,  # Bản đề xuất dùng cờ khép môi giải phóng sớm
            is_utterance_end=False,
            held_steps=1,
        )
        self.assertGreater(t_vis, 5)
        self.assertEqual(r_vis, "visual_pause_cue")
        self.assertEqual(held_vis, 0)

        # 3. Kiểm tra không bao giờ thu hồi (target_len >= already_committed_len ngay cả khi curr_vi ngắn đi)
        t_noretract, _, _ = decide_commit_length(
            policy="la2_np_guard_visual_cue",
            active_en_words=["system"],
            prev_vi_words=["Một", "hệ"],
            curr_vi_words=["Khác"],
            already_committed_len=4,
            visual_pause_cue=False,
            is_utterance_end=False,
            held_steps=0,
        )
        self.assertEqual(t_noretract, 4)

    def test_simulmt_worker_segments_buffer_trimming(self):
        long_clause = (
            "We are going to start putting an entire layer of digital information on the real world, "
            "and researchers built an automatic speech translation model for noisy conference rooms, "
            "while visual lip movements provide critical acoustic cues during simultaneous translation."
        )
        worker = SimulMTWorker(
            policy="la2_np_guard_visual_cue",
            max_context_tokens=14,
            buffer_trim_strategy="segments",
            backend_name="cpu_sim",
        )
        events = SimulMTWorker.build_oracle_stream_events(
            utt_id="long_stream_test",
            text_en=long_clause,
            duration_sec=14.0,
            words_per_chunk=2,
        )
        t2_out, full_vi = worker.process_events(events)
        self.assertGreater(len(t2_out), 2)
        self.assertGreater(worker.last_run_stats["buffer_trim_count"], 0)
        self.assertEqual(worker.last_run_stats["retraction_rate_pct"], 0.0)
        self.assertTrue(len(full_vi.split()) >= 10)

    def test_iwslt_metrics_bleu_chrfpp_al_laal_dal(self):
        refs = ["Hôm nay chúng tôi giới thiệu một hệ thống chẩn đoán y khoa đa phương thức."]
        self.assertEqual(compute_corpus_bleu(refs, refs), 100.0)
        self.assertEqual(compute_corpus_chrfpp(refs, refs), 100.0)

        near = ["Hôm nay chúng tôi giới thiệu một hệ thống chẩn đoán y tế đa phương thức."]
        self.assertGreater(compute_corpus_bleu(near, refs), 55.0)
        self.assertGreater(compute_corpus_chrfpp(near, refs), 75.0)

        delays = [900.0, 1400.0, 1900.0, 2500.0]
        al = compute_al_ms(delays, 3000.0, 4, 4)
        laal = compute_laal_ms(delays, 3000.0, 4, 4)
        dal = compute_dal_ms(delays, 3000.0, 4, 4)
        self.assertGreater(al, 0.0)
        self.assertAlmostEqual(al, laal, places=1)
        self.assertGreaterEqual(dal, laal)

        self.assertEqual(compute_retraction_rate(["Hôm nay", "Hôm nay chúng tôi", "Hôm nay chúng tôi giới thiệu"]), 0.0)
        self.assertGreater(compute_retraction_rate(["Hôm nay rất", "Hôm nay hệ thống"]), 0.0)

    def test_dataset_tools_pacing_and_iaa(self):
        aligns = estimate_proportional_word_alignments("We can create a decentralized database", 3.6)
        self.assertEqual(len(aligns), 6)
        self.assertEqual(aligns[0]["start_ms"], 0)
        self.assertEqual(aligns[-1]["end_ms"], 3600)

        pacing = check_syllable_speaking_rate(
            "Chúng ta có thể tạo ra một cơ sở dữ liệu phi tập trung.",
            en_word_count=12,
            duration_sec=5.0,
        )
        self.assertTrue(pacing["is_pacing_valid"])

        p1 = [{"utt_id": "u1", "ref_vi_simul": "Đây là câu dịch cabin chuẩn xác."}]
        p2_same = [{"utt_id": "u1", "ref_vi_simul": "Đây là câu dịch cabin chuẩn xác."}]
        p2_edit = [{"utt_id": "u1", "ref_vi_simul": "Đây là bản dịch cabin chuẩn xác."}]
        iaa_same = compute_cross_review_iaa(p1, p2_same)
        iaa_edit = compute_cross_review_iaa(p1, p2_edit)
        self.assertEqual(iaa_same["exact_sentence_agreement_pct"], 100.0)
        self.assertGreater(iaa_edit["token_agreement_rate_pct"], 80.0)

    def test_proposed_policy_pareto_dominates_baselines_on_gold_benchmark(self):
        bench_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "tier2_simulmt",
            "data",
            "sv2_gold_benchmark_30_envi.jsonl",
        )
        items = load_benchmark_items(bench_path)
        backend = build_translation_backend("cpu_sim")

        la2 = evaluate_policy_config(backend, items, "local_agreement_2", "LA-2")
        np_only = evaluate_policy_config(backend, items, "la2_np_guard", "LA-2+NP")
        prop = evaluate_policy_config(backend, items, "la2_np_guard_visual_cue", "Proposed")
        w3 = evaluate_policy_config(backend, items, "wait_k", "Wait-3", wait_k=3)

        # Chính sách đề xuất phải cao điểm BLEU hơn hẳn LA-2 thuần trên tập NP đảo ngữ
        self.assertGreater(prop["sacrebleu_np_subset"], la2["sacrebleu_np_subset"] + 4.0)
        # Và có độ trễ LAAL_CA thấp hơn cả bản khuyết cờ thị giác (LA-2+NP) lẫn Wait-3
        self.assertLess(prop["laal_ca_ms"], np_only["laal_ca_ms"])
        self.assertLess(prop["laal_ca_ms"], w3["laal_ca_ms"])
        # Không bao giờ thu hồi từ đã chốt
        self.assertEqual(prop["retraction_rate_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
