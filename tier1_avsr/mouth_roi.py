"""Tiền xử lý thị giác Tầng 1 (SV1): Cắt Mouth ROI 88x88 grayscale @ 25fps, đo Lip Confidence & MAR(t)."""
from dataclasses import dataclass
import os
from typing import List, Optional, Sequence, Tuple, Union
import cv2
import numpy as np

from .dynamic_gating import detect_visual_pause_cue

# 20 điểm mốc viền môi chuẩn của MediaPipe Face Mesh (outer + inner lip contour)
MEDIAPIPE_LIP_INDICES = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 308, 324, 318, 402, 317, 14, 87, 178, 88,
)


@dataclass
class MouthChunkFeatures:
    """Đặc trưng thị giác trích xuất từ một đoạn khung hình video (chunk @ 25fps)."""
    roi_tensor: np.ndarray          # Shape: (T, 88, 88), float32 chuẩn hóa [0.0, 1.0]
    roi_uint8: np.ndarray           # Shape: (T, 88, 88), uint8 [0..255]
    lip_confidence: float           # Độ tin cậy khuôn miệng trung bình [0.0, 1.0]
    mouth_aspect_ratio: float       # Độ mở môi MAR(t) ở cuối chunk
    mar_series: List[float]         # Chuỗi MAR(t) từng khung hình trong chunk
    visual_pause_cue: bool          # Cờ khép môi ngắt hơi sớm 50-150ms


class MouthROIExtractor:
    """Bộ trích xuất vùng miệng chuẩn hóa 88x88 grayscale cho AV-HuBERT / mWhisper-Flamingo.

    Ưu tiên dùng MediaPipe Face Mesh (20 lip landmarks) nếu có cài đặt; tự động lùi về
    OpenCV Haar Cascade hoặc cắt tâm chuẩn hóa cho video đã crop sẵn 96x96 / 88x88 (LRS3-TED).
    """

    def __init__(
        self,
        align_size: int = 96,
        crop_size: int = 88,
        tau_conf: float = 0.65,
        mar_closed_thresh: float = 0.05,
        min_closed_frames: int = 3,
        use_mediapipe_if_available: bool = True,
    ):
        self.align_size = align_size
        self.crop_size = crop_size
        self.tau_conf = tau_conf
        self.mar_closed_thresh = mar_closed_thresh
        self.min_closed_frames = min_closed_frames
        self._mp_face_mesh = None

        if use_mediapipe_if_available:
            try:
                import mediapipe as mp  # type: ignore
                if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
                    self._mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
                        static_image_mode=False,
                        max_num_faces=1,
                        refine_landmarks=True,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5,
                    )
            except Exception:
                self._mp_face_mesh = None

        self._face_cascade = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if os.path.isfile(cascade_path):
                self._face_cascade = cv2.CascadeClassifier(cascade_path)
        self._mar_tail_buffer: List[float] = []

    def reset_state(self) -> None:
        """Xóa lịch sử MAR khi bắt đầu phiên nói (session) mới."""
        self._mar_tail_buffer.clear()

    @staticmethod
    def _to_uint8_gray(frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(frame)
        if arr.dtype != np.uint8:
            if arr.max() <= 1.5:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 3:
            if arr.shape[2] == 1:
                return arr[:, :, 0]
            return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        return arr

    def _center_crop_88(self, patch: np.ndarray) -> np.ndarray:
        if patch.shape == (self.crop_size, self.crop_size):
            return patch
        if patch.shape != (self.align_size, self.align_size):
            patch = cv2.resize(patch, (self.align_size, self.align_size), interpolation=cv2.INTER_AREA)
        margin = (self.align_size - self.crop_size) // 2
        return patch[margin : margin + self.crop_size, margin : margin + self.crop_size]

    def _extract_single_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, float, float]:
        gray = self._to_uint8_gray(frame)
        h, w = gray.shape[:2]
        detector_factor = 1.0
        geometric_mar: Optional[float] = None

        # Trường hợp 1: Dùng MediaPipe Face Mesh trên khung hình toàn mặt (>140x140)
        if self._mp_face_mesh is not None and h > 140 and w > 140:
            rgb = (
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if ( frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8 )
                else cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            )
            res = self._mp_face_mesh.process(rgb)
            if res.multi_face_landmarks:
                lms = res.multi_face_landmarks[0].landmark
                xs = [lms[idx].x * w for idx in MEDIAPIPE_LIP_INDICES]
                ys = [lms[idx].y * h for idx in MEDIAPIPE_LIP_INDICES]
                cx, cy = float(np.mean(xs)), float(np.mean(ys))
                lip_w = max(12.0, max(xs) - min(xs))
                half_box = int(max(24.0, lip_w * 0.95))
                x1, x2 = max(0, int(cx) - half_box), min(w, int(cx) + half_box)
                y1, y2 = max(0, int(cy) - half_box), min(h, int(cy) + half_box)
                roi88 = self._center_crop_88(gray[y1:y2, x1:x2])

                # MAR hình học từ môi trong trên (#13) và dưới (#14) chia bề ngang miệng (#78 - #308)
                v_dist = math.hypot((lms[13].x - lms[14].x) * w, (lms[13].y - lms[14].y) * h) if False else float(
                    np.hypot((lms[13].x - lms[14].x) * w, (lms[13].y - lms[14].y) * h)
                )
                h_dist = float(np.hypot((lms[78].x - lms[308].x) * w, (lms[78].y - lms[308].y) * h)) + 1e-6
                geometric_mar = float(np.clip(v_dist / h_dist, 0.0, 0.60))
            else:
                detector_factor = 0.15
                roi88 = self._center_crop_88(gray)

        # Trường hợp 2: OpenCV Haar Cascade (OpenCV 4.x) hoặc định vị vùng miệng trung tâm dưới (OpenCV 5.x+)
        elif h > 140 and w > 140:
            if self._face_cascade is not None:
                faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
                if len(faces) > 0:
                    fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                    mx1 = max(0, fx + int(0.20 * fw))
                    mx2 = min(w, fx + int(0.80 * fw))
                    my1 = max(0, fy + int(0.58 * fh))
                    my2 = min(h, fy + int(0.95 * fh))
                    crop = gray[my1:my2, mx1:mx2]
                    roi88 = self._center_crop_88(crop if crop.size > 0 else gray)
                else:
                    detector_factor = 0.20
                    roi88 = self._center_crop_88(gray)
            else:
                # Khung hình diễn giả chính diện (webcam / TED): cắt vùng 1/3 dưới trung tâm khung mặt
                mx1, mx2 = int(0.30 * w), int(0.70 * w)
                my1, my2 = int(0.52 * h), int(0.88 * h)
                crop = gray[my1:my2, mx1:mx2]
                roi88 = self._center_crop_88(crop if crop.size > 0 else gray)

        # Trường hợp 3: Khung hình đã crop sẵn vùng miệng (<=140x140, chuẩn LRS3 / GRID / Mock)
        else:
            roi88 = self._center_crop_88(gray)

        conf = self._estimate_roi_confidence(roi88, detector_factor=detector_factor)
        mar = geometric_mar if geometric_mar is not None else self._estimate_intensity_mar(roi88)
        return roi88, conf, mar

    @staticmethod
    def _estimate_roi_confidence(roi88: np.ndarray, detector_factor: float = 1.0) -> float:
        """Đánh giá độ tin cậy vùng môi dựa trên độ tương phản, độ sắc nét Laplacian và kiểm tra che khuất."""
        if roi88.size == 0:
            return 0.0
        mean_val = float(np.mean(roi88))
        std_val = float(np.std(roi88))
        if mean_val < 3.0 or std_val < 2.0:
            return 0.0

        # Phát hiện mặt nạ che hộp miệng (mouth_box_mask): vùng trung tâm bị đen đặc bất thường
        inner = roi88[22:66, 15:73]
        zero_ratio = float(np.mean(inner <= 2))
        mask_penalty = 0.08 if zero_ratio > 0.65 else 1.0

        lap_var = float(cv2.Laplacian(roi88, cv2.CV_64F).var())
        sharp_score = float(np.clip(lap_var / 40.0, 0.04, 1.0))
        contrast_score = float(np.clip((std_val - 8.0) / 26.0, 0.0, 1.0))
        conf = detector_factor * mask_penalty * contrast_score * sharp_score
        return round(float(np.clip(conf, 0.0, 1.0)), 4)

    @staticmethod
    def _estimate_intensity_mar(roi88: np.ndarray) -> float:
        """Ước lượng độ mở khoang miệng MAR(t) từ tỷ lệ vùng tối bên trong môi (dùng cho ảnh crop sẵn)."""
        if roi88.size == 0 or float(np.std(roi88)) < 2.0:
            return 0.0
        ref_bright = float(np.percentile(roi88, 75))
        if ref_bright < 10.0:
            return 0.0
        cavity_patch = roi88[26:62, 18:70]
        dark_thresh = max(18.0, 0.24 * ref_bright)
        dark_ratio = float(np.mean(cavity_patch < dark_thresh))
        return round(float(np.clip(dark_ratio * 0.90, 0.0, 0.50)), 4)

    def process_chunk(self, frames: Union[np.ndarray, Sequence[np.ndarray]]) -> MouthChunkFeatures:
        """Xử lý 1 chunk khung hình @ 25fps và trả về tensor 88x88 kèm lip_confidence, MAR và visual_pause_cue."""
        frame_list = list(frames) if not isinstance(frames, np.ndarray) else (
            [frames] if frames.ndim == 2 or (frames.ndim == 3 and frames.shape[-1] in (1, 3)) and frames.shape[0] == frames.shape[1]
            else [frames[i] for i in range(frames.shape[0])]
        )
        if not frame_list:
            empty_u8 = np.zeros((1, self.crop_size, self.crop_size), dtype=np.uint8)
            return MouthChunkFeatures(
                roi_tensor=empty_u8.astype(np.float32),
                roi_uint8=empty_u8,
                lip_confidence=0.0,
                mouth_aspect_ratio=0.0,
                mar_series=[0.0],
                visual_pause_cue=False,
            )

        rois: List[np.ndarray] = []
        confs: List[float] = []
        mars: List[float] = []
        for fr in frame_list:
            roi88, c, m = self._extract_single_frame(fr)
            rois.append(roi88)
            confs.append(c)
            mars.append(m)

        self._mar_tail_buffer.extend(mars)
        if len(self._mar_tail_buffer) > 25:
            self._mar_tail_buffer = self._mar_tail_buffer[-25:]

        roi_u8 = np.stack(rois, axis=0).astype(np.uint8)
        roi_f32 = roi_u8.astype(np.float32) / 255.0
        mean_conf = round(float(np.mean(confs)), 4)
        tail_n = min(len(mars), self.min_closed_frames)
        tail_mar = round(float(np.mean(mars[-tail_n:])), 4)
        pause_cue = detect_visual_pause_cue(
            self._mar_tail_buffer,
            lip_confidence=mean_conf,
            tau_conf=self.tau_conf,
            mar_closed_thresh=self.mar_closed_thresh,
            min_closed_frames=self.min_closed_frames,
        )
        return MouthChunkFeatures(
            roi_tensor=roi_f32,
            roi_uint8=roi_u8,
            lip_confidence=mean_conf,
            mouth_aspect_ratio=tail_mar,
            mar_series=mars,
            visual_pause_cue=pause_cue,
        )
