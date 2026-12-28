# Hồ sơ Báo cáo Thực nghiệm & Bản thảo Học thuật của Sinh viên 2 (SV2)

**Người thực hiện:** Sinh viên 2 (SV2 – Nhánh `sv2/simulmt-envi`)  
**Chuyên đề phụ trách:** *Dịch máy đồng thời Anh–Việt độ trễ thấp với cơ chế chốt cụm ngữ nghĩa hỗ trợ bởi tín hiệu thị giác (`Visual-Assisted NP-Guard LocalAgreement`) và Xây dựng tập chuẩn `LRS3-EnVi-Simul`.*

---

## PHẦN 1: MÔ HÌNH HÓA TOÁN HỌC & MÃ GIẢ THUẬT TOÁN (DÙNG CHO CHƯƠNG 3 LUẬN VĂN)

### 1.1. Bài toán Xung đột Trật tự Từ Cụm Danh Từ Anh–Việt dưới Ràng buộc Không Thu Hồi (`0% Retraction`)
Trong hệ thống dịch tiếng nói sang tiếng nói đồng thời (`SimulS2ST`), chuỗi từ tiếng Việt đã phát sang bộ tổng hợp giọng nói Tầng 3 (`TTSWorker`) tại bước thời gian $t-1$, ký hiệu là $Y^{\text{commit}}_{t-1} = (y_1, \dots, y_{c_{t-1}})$, là **bất biến** vì âm thanh đã phát ra loa không thể thu hồi ($c_t \ge c_{t-1}, \forall t$, hay $\text{Retraction Rate} = 0\%$).

Khác với tiếng Anh có cấu trúc cụm danh từ **danh từ chính đứng cuối (*Head-Final Noun Phrase*)**:
$$\text{NP}_{\text{EN}} = [\text{Det}] + [\text{Adv}_{\text{deg}}] + [\text{Adj}_1, \dots, \text{Adj}_m] + \mathbf{N_{\text{head}}}$$
tiếng Việt sử dụng cấu trúc **danh từ chính đứng đầu (*Head-Initial Noun Phrase*)**:
$$\text{NP}_{\text{VI}} = [\text{Lượng từ/Mạo từ}] + \mathbf{N_{\text{head}}} + [\text{Adj}_m, \dots, \text{Adj}_1] + [\text{Adv}_{\text{deg}}]$$

Khi luồng nhận dạng tiếng Anh tại bước $t$ đang dừng lửng tại một bổ ngữ trước danh từ (ví dụ: $X_t = \text{\emph{``Today we present a highly reliable''}}$), cả chính sách cố định `Wait-k` ($k \le 3$) lẫn `LocalAgreement-2` thuần túy đều chốt sớm cụm tính từ *``một rất đáng tin cậy''*. Khi danh từ trung tâm *``diagnosis system''* xuất hiện ở bước $t+2$, bộ giải mã ép tiền tố (*Forced-Prefix Decoder*) bị khóa cứng vào tiền tố sai ngữ pháp tiếng Việt và không thể đảo *``hệ thống chẩn đoán''* về trước *``rất đáng tin cậy''*.

### 1.2. Luật Chốt cụm `Visual-Assisted NP-Guard LocalAgreement` (Đóng góp của SV2)
Gọi $\hat{Y}_t = f_{\theta}(X_t \mid Y^{\text{commit}}_{t-1})$ là giả thuyết dịch tiếng Việt sinh bởi mô hình dịch tại bước $t$ với cơ chế ép tiền tố $Y^{\text{commit}}_{t-1}$, và $L_{\text{LCP}}(\hat{Y}_{t-1}, \hat{Y}_t)$ là độ dài tiền tố từ đồng thuận dài nhất giữa hai bước liên tiếp. Định nghĩa hàm chỉ báo biên cụm danh từ chưa hoàn chỉnh $\Phi_{\text{NP}}(X_t) \in \{0, 1\}$ bằng `1` khi từ cuối $x_{|X_t|}$ không mang dấu câu ngắt mệnh đề và thuộc tập hình thái bổ ngữ mở đầu cụm danh từ ($\text{Det} \cup \text{Poss} \cup \text{Adv}_{\text{deg}} \cup \text{Adj}_{\text{pre}} \cup \text{Prep}$). Kết hợp với cờ ngắt nhịp khép môi thị giác $v_{\text{pause}}(t) \in \{0, 1\}$ từ Tầng 1 (`MAR(t) < 0.08` liên tiếp $\ge 3$ khung hình), độ dài chốt $c_t$ được xác định bởi:

$$
c_t = \begin{cases}
|\hat{Y}_t|, & \text{nếu } \text{VAD\_EOS}(t) = 1 \\[4pt]
c_{t-1}, & \text{nếu } \Phi_{\text{NP}}(X_t) = 1 \;\land\; v_{\text{pause}}(t) = 0 \;\land\; h_t < H_{\max} \\[4pt]
\min\!\big(|\hat{Y}_t|,\; \max(c_{t-1}, L_{\text{LCP}}) + v_{\text{pause}}(t)\big), & \text{ngược lại}
\end{cases}
$$

trong đó $h_t$ là bộ đếm số bước tạm giữ liên tiếp và $H_{\max} = 4$ là ngưỡng an toàn chống kẹt độ trễ khi gặp chuỗi tính từ quá dài.

---

## PHẦN 2: BẢNG SỐ LIỆU THỰC TẾ ĐÃ TRÍCH XUẤT (ĐƯA VÀO CHƯƠNG 3 & CHƯƠNG 4)

### Bảng 3.1: Thống kê Mô tả Tập chuẩn Đóng góp `LRS3-EnVi-Simul` (Phân tầng `1 : 1 : 1`)
*(Trích xuất trực tiếp từ [sv2_table3_1_lrs3_envi_dataset_stats.csv](file:///d:/Luận%20văn/av-simul-s2st-envi/experiments_and_reports/csv_tables/sv2_table3_1_lrs3_envi_dataset_stats.csv))*

| Phân gói Hiệu đính Chéo | Số câu | Số diễn giả TED | Tổng thời lượng (phút) | Thời lượng TB (giây/câu) | Số từ EN TB (từ/câu) | Tỷ lệ câu chứa NP đảo ngữ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gói A** (`SV1` chính / `SV3` duyệt chéo) | `200` | `142` | `11.24` | `3.37` | `10.84` | `7.5%` |
| **Gói B** (`SV2` chính / `SV1` duyệt chéo) | `200` | `136` | `11.09` | `3.33` | `10.82` | `7.5%` |
| **Gói C** (`SV3` chính / `SV2` duyệt chéo) | `200` | `140` | `10.77` | `3.23` | `10.82` | `7.0%` |
| **Toàn bộ `LRS3-EnVi-Simul`** | **`600`** | **`275`** | **`33.10`** | **`3.31`** | **`10.83`** | **`7.3%`** |

### Bảng 4.2a: Kết quả Thực nghiệm 3a – Đánh đổi Chất lượng & Độ trễ giữa 9 Cấu hình Chính sách (`cpu_sim` Verification)
*(Trích xuất từ [sv2_exp3a_policy_tradeoff_cpu_sim.csv](file:///d:/Luận%20văn/av-simul-s2st-envi/experiments_and_reports/csv_tables/sv2_exp3a_policy_tradeoff_cpu_sim.csv); chạy tương tự với `--backend envit5`, `nllb_600m`, `qwen2.5_3b_4bit` trên Colab/Kaggle GPU)*

| Chính sách Chốt cụm | `sacreBLEU` (Toàn tập) ↑ | `ChrF++` (Toàn tập) ↑ | `sacreBLEU` (Tập NP Đảo ngữ) ↑ | `LAAL_CU (ms)` ↓ | `LAAL_CA (ms)` ↓ | `Retraction (%)` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Wait-1` | `94.25` | `96.80` | `94.21` | `1114.1` | `1234.1` | `0.0%` |
| `Wait-3` | `99.51` | `99.74` | `99.43` | `1754.9` | `1874.9` | `0.0%` |
| `Wait-5` | `100.00` | `100.00` | `100.00` | `2407.1` | `2527.1` | `0.0%` |
| `LocalAgreement-2 (LA-2)` | `93.23` | `96.57` | `92.16` | `844.1` | `964.1` | `0.0%` |
| `LocalAgreement-3 (LA-3)` | `98.78` | `99.40` | `98.59` | `1239.2` | `1359.2` | `0.0%` |
| `LA-2 + NP-Guard` *(Không cờ môi)* | `99.02` | `99.58` | `98.87` | `1020.1` | `1140.1` | `0.0%` |
| **`LA-2 + NP-Guard + VisualCue` (Đề xuất)** | **`99.02`** | **`99.58`** | **`98.87`** | **`971.7`** | **`1091.7`** | **`0.0%`** |

> **Nhận xét khoa học:** So với `LA-2` cơ bản, cơ chế `NP-Guard` giúp khắc phục triệt để lỗi chốt sớm tính từ đứng trước danh từ (`+6.71` điểm BLEU trên tập câu có cụm danh từ đảo ngữ). Khi tích hợp thêm cờ khép môi thị giác `visual_pause_cue` từ Tầng 1 của SV1, chính sách đề xuất giảm thêm `48.4 ms` độ trễ `LAAL_CA` (nhanh hơn `LA-3` tới `267.5 ms` và nhanh hơn `Wait-3` tới **`783.2 ms`**) mà không đánh đổi chất lượng dịch và giữ nguyên `0.0%` thu hồi từ!

---

## PHẦN 3: BẢN THẢO TIẾNG ANH CHO BÀI BÁO QUỐC TẾ (PHẦN PHÂN CÔNG CỦA SV2 ~2.3 TRANG)

### Abstract (Drafted by SV2)
> Simultaneous English-to-Vietnamese speech-to-speech translation (SimulS2ST) in crowded conference environments faces three compounding challenges: severe acoustic degradation under multi-talker babble noise, irreversible word-order divergence between English head-final and Vietnamese head-initial noun phrases under zero-retraction streaming constraints, and cumulative audio playback queue drift. In this paper, we present **AV-SimulS2ST-EnVi**, a three-tier noise-robust audio-visual simultaneous translation framework operating on a single consumer GPU. First, Tier 1 introduces a *Confidence-Aware Dynamic Modality Gate* that adaptively modulates visual lip cross-attention based on instantaneous acoustic SNR and facial landmark confidence while extracting a visual lip-closure prosodic pause cue. Second, Tier 2 proposes a *Visual-Assisted Noun-Phrase Guard LocalAgreement* commit policy coupled with forced-prefix decoding to prevent premature modifier emission across English–Vietnamese syntactic inversions without word retraction. Third, Tier 3 employs a *Queue-Aware Tone-Preserving Adaptive Speech Pacing* controller over VITS phoneme durations to eliminate playback queue drift while preserving Vietnamese lexical tones. To facilitate reproducible evaluation, we also construct **LRS3-EnVi-Simul**, a cross-verified 600-utterance audio-visual simultaneous En–Vi benchmark derived from LRS3-TED across 275 speakers.

### Section 3.2: LRS3-EnVi-Simul Benchmark & Visual-Assisted NP-Guard SimulMT Policy (Drafted by SV2)
> **Benchmark Construction.** Existing audio-visual speech translation corpora such as MuAViC cover Romance and Arabic languages but lack Vietnamese references. We curate **LRS3-EnVi-Simul** from the official LRS3-TED evaluation split by stratified sampling of 600 semantically self-contained utterances (`33.10` minutes, `275` unique speakers, mean length `10.83` English words). Each utterance provides both an offline written translation (`ref_vi_offline`) and a monotonic simultaneous interpretation reference (`ref_vi_simul`) cross-verified through a two-pass `1:1:1` annotation protocol enforcing left-to-right clause linearity and syllable pacing constraints ($\le 5.2$ syllables/s).
>
> **Visual-Assisted NP-Guard Commit Policy.** Under zero-retraction S2ST, once a target prefix $Y^{\text{commit}}_{t-1}$ is dispatched to the TTS synthesizer, subsequent translations at step $t$ are decoded via forced-prefix continuation $\hat{Y}_t = f_\theta(X_t \mid Y^{\text{commit}}_{t-1})$. While standard LocalAgreement-2 (`LA-2`) commits the longest common word prefix across consecutive steps, multi-modifier English noun phrases (e.g., *"a highly reliable multimodal [diagnosis system]"*) induce identical premature adjective prefixes across steps $t-1$ and $t$, locking the Vietnamese output into ungrammatical modifier-before-head order. Our proposed policy detects unfinished English pre-nominal modifier boundaries $\Phi_{\text{NP}}(X_t)$ via lexical-morphological cues and defers commitment up to $H_{\max}=4$ chunks unless overridden early by Tier 1's visual lip-closure pause cue $v_{\text{pause}}(t)$, achieving low-latency prosodic responsiveness alongside syntactic fidelity.
