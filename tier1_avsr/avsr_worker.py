"""Khung AVSRWorker chuẩn của SV1 (hỗ trợ chạy Mock trên CPU Laptop và nạp Checkpoint thật trên Cloud GPU)."""
from typing import Callable, Iterator, Optional
from common.mock_stream import generate_mock_tier1_events
from common.schemas import Tier1AVSREvent
from .dynamic_gating import compute_dynamic_modality_gate


class AVSRWorker:
    def __init__(
        self,
        fusion_mode: str = "dynamic_gated_av",
        min_chunk_sec: float = 0.5,
        alignatt_frame_margin: int = 12,
        tau_conf: float = 0.65,
        backend_transcribe_fn: Optional[Callable] = None,
    ):
        self.fusion_mode = fusion_mode
        self.min_chunk_sec = min_chunk_sec
        self.alignatt_frame_margin = alignatt_frame_margin
        self.tau_conf = tau_conf
        self.backend_transcribe_fn = backend_transcribe_fn

    def stream_from_mock(self, session_id: str = "laptop_cpu_test") -> Iterator[Tier1AVSREvent]:
        """Chạy kiểm thử luồng trên Laptop CPU cập nhật đúng trọng số cổng theo fusion_mode được chọn."""
        for ev in generate_mock_tier1_events(session_id=session_id):
            ev.gate_weight = compute_dynamic_modality_gate(
                lip_confidence=ev.lip_confidence,
                snr_db=ev.snr_db,
                fusion_mode=self.fusion_mode,
                tau_conf=self.tau_conf,
            )
            yield ev
