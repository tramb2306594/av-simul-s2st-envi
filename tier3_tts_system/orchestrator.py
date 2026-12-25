"""Bộ điều phối tổng PipelineOrchestrator nối cả 3 tầng SV1 -> SV2 -> SV3 và xuất log Telemetry."""
import argparse
from typing import Dict, List, Tuple
import numpy as np
from common.schemas import Tier1AVSREvent, Tier2SimulMTEvent, Tier3TTSTelemetry
from tier1_avsr.avsr_worker import AVSRWorker
from tier2_simulmt.simulmt_worker import SimulMTWorker
from .adaptive_pacing_tts import TTSWorker


class PipelineOrchestrator:
    def __init__(
        self,
        avsr_worker: AVSRWorker,
        simulmt_worker: SimulMTWorker,
        tts_worker: TTSWorker,
    ):
        self.avsr = avsr_worker
        self.simulmt = simulmt_worker
        self.tts = tts_worker

    def run_mock_end_to_end(self, session_id: str = "demo_e2e_cpu") -> Dict:
        t1_events: List[Tier1AVSREvent] = list(self.avsr.stream_from_mock(session_id=session_id))
        t2_events, full_vi = self.simulmt.process_events(t1_events)
        wav_out, t3_logs = self.tts.process_events(t2_events)
        return {
            "t1_events": t1_events,
            "t2_events": t2_events,
            "t3_logs": t3_logs,
            "full_vi_text": full_vi,
            "audio_samples": len(wav_out),
        }


def main():
    parser = argparse.ArgumentParser(description="Chạy kiểm thử End-to-End 3 tầng trên Laptop CPU")
    parser.add_argument("--demo-mock", action="store_true", help="Chạy mô phỏng luồng chuẩn qua 3 tầng")
    args = parser.parse_args()

    orch = PipelineOrchestrator(
        avsr_worker=AVSRWorker(fusion_mode="dynamic_gated_av"),
        simulmt_worker=SimulMTWorker(policy="la2_np_guard_visual_cue"),
        tts_worker=TTSWorker(enable_adaptive_pacing=True, crossfade_ms=20),
    )
    res = orch.run_mock_end_to_end()
    print("=== KẾT QUẢ CHẠY THÔNG ĐƯỜNG ỐNG 3 TẦNG TRÊN CPU ===")
    for e1 in res["t1_events"]:
        print(f"  [SV1 Chunk #{e1.chunk_id}] c_lip={e1.lip_confidence:.2f}, g(t)={e1.gate_weight:.2f} -> '{e1.text_en_confirmed}'")
    for e2, l3 in zip(res["t2_events"], res["t3_logs"]):
        print(f"  [SV2->SV3 Seg #{e2.segment_id} | {e2.commit_reason}] '{e2.text_vi_committed}' | speed={l3.pacing_speed_factor}x | E2E={l3.end_to_end_latency_ms}ms")
    print(f"Tổng hợp thành công {res['audio_samples']} mẫu âm thanh tiếng Việt!")


if __name__ == "__main__":
    main()
