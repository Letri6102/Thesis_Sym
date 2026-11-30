# Đề cương nghiên cứu — Nhận diện AU bằng luật rút từ dữ liệu

**Dữ liệu:** DISFA · 8 AU (1, 2, 4, 6, 9, 12, 25, 26) · 27 subject · 130.815 frame (27 × 4.845)
**Giao thức:** 3-fold chia theo subject, mỗi subject nằm trong outer test đúng một lần. Trong outer train, 3 subject làm inner val (split seed 2026). Outer test chỉ mở một lần, sau khi đã chốt thiết kế.
**Đối chứng:** SymGraphAU (Pattern Recognition 165, 2025) — **62.94** macro-F1 trên DISFA, backbone ResNet-50.
> **Đã kiểm bằng PDF (21/11), chi tiết ở [CONTEXT.md](CONTEXT.md):**
> - Table 2 của paper ghi ResNet-50 = 63.0. Trung bình 8 AU tính lại là 62.94. Swin-B = 64.5.
> - Ablation trên DISFA với ResNet-50: Baseline 61.2 → JFL 62.1 → JFL+EKR 63.0.
> - Paper **không** mô tả tập val, cách chọn epoch, ngưỡng quyết định hay số seed.

**Ngày lập:** 13/11/2026 · **Bản 2:** 13/11/2026, sửa sau khi đối chiếu với code. **Cập nhật 19/11:** thêm §2.4 từ `history.json` của 9 run trên Drive; ghi bản sửa augmentation đã có trên Drive. Bản gốc: `De_cuong_nghien_cuu.v1.md`. Danh sách thay đổi ở §8.

---

## 1. Câu hỏi nghiên cứu

SymGraphAU đề xuất đưa tri thức ký hiệu (luật FACS về quan hệ AU–AU và AU–Biểu cảm) vào mạng nơ-ron qua một đồ thị CNF được nhúng bằng GCN. Nghiên cứu này đặt ba câu hỏi:

**Q1.** Cơ chế đó có hoạt động đúng như mô tả không?

**Q2.** Nếu thay tri thức viết tay bằng **luật rút từ dữ liệu có kiểm định thống kê**, và thay nhúng xấp xỉ bằng **suy luận chính xác**, kết quả có tốt hơn không? Q2 gộp hai thay đổi, nên tách để quy được nguyên nhân:
- **Q2a — nguồn luật:** cùng decoder MAP, luật FACS viết tay so với luật rút từ dữ liệu (nhánh `R_FACS` ở §3).
- **Q2b — cách suy luận:** cùng bộ luật, nhúng GCN so với MAP chính xác. Q2b cần chạy lại Stage 2/3 cũ, vốn đang có lỗi sigmoid hai lần và mất dấu phủ định (§2.2). Nếu không kịp, luận văn phải ghi rõ Q2b chỉ được trả lời bằng lập luận, không bằng số.

**Q3.** Ràng buộc logic đóng góp bao nhiêu khi dữ liệu có nhãn đầy đủ?

---

## 2. Những gì đã xác định được

Mỗi phát hiện ghi rõ mức chắc chắn:
- **đã chứng minh**: suy ra trực tiếp từ định nghĩa hoặc từ code;
- **đã đo**: có số liệu kèm CI;
- **suy luận**: đọc từ paper, chưa đối chiếu với code chính thức.

### 2.1 Nhãn biểu cảm giả là hàm tất định của nhãn AU — *đã chứng minh*

DISFA và BP4D không có nhãn biểu cảm. Nhãn giả được sinh bằng `k_e = argmax(Y_a · M_AE)`, riêng cấu hình toàn 0 được gán neutral. Trong code `train_contrastive.py`: `k = (labels @ matrix).argmax(1)` rồi `k[labels.sum(1) == 0] = 6`. Vì `k_e` là hàm tất định của `Y_a`, **`H(biểu cảm | AU) = 0` đúng theo định nghĩa**. Phép kiểm trên 256 cấu hình không chứng minh thêm điều gì, nó chỉ xác nhận argmax không có trường hợp hoà.

Những điều được khẳng định:
- Mọi luật "AU → Biểu cảm" rút từ nhãn giả chỉ là viết lại `M_AE`. Chúng vòng tròn và không kiểm chứng được bằng dữ liệu.
- Nhánh biểu cảm không mang thêm thông tin nhãn nào ngoài `Y_a` và `M_AE`.

Điều **không** được khẳng định là "trục AU–Biểu cảm vô dụng". `M_AE` là tri thức tiên nghiệm từ bên ngoài, và việc đưa nó vào mạng có giúp như một regularizer hay không là câu hỏi thực nghiệm. Chính Tầng 1 của nghiên cứu này cũng dùng `M_AE`: `L_we` có mặt ở mọi variant, `L_cross` ở `cross`/`full`. Vì vậy ablation `cross` so với `baseline` chính là phép đo câu hỏi đó.

Cách phát biểu trong luận văn: *trục AU–Biểu cảm không kiểm chứng được và không mang thông tin nhãn mới; lợi ích của nó, nếu có, đến từ tiên nghiệm `M_AE`*.

### 2.2 Dấu phủ định không được mã hoá trong đồ thị

- **Bản cài đặt lại — đã chứng minh từ code.** Xem `build_logic_graph_for_sample` trong `MultiviewSymAU-master/train_Sym_Stage_2.py`:
  - literal được tách thành `(name, neg)` nhưng `neg` không được dùng khi nối cạnh;
  - mỗi AU chỉ có một nút lá, dùng chung cho mọi mệnh đề;
  - ma trận kề là 0/1, không mang dấu;
  - đặc trưng của nút lá bằng giá trị gán × class center.

  Hệ quả là `¬AU2 ∨ ¬AU6` và `AU2 ∨ AU6` cho ra **cùng một đồ thị**.
- **Paper — suy luận.** Fig. 4 chỉ có bốn loại nút (Global, OR, AND, Leaf) và không có NOT, trong khi LENSR mà paper trích dẫn thì có. Cần đối chiếu với code chính thức của tác giả, nếu có, trước khi viết "paper bỏ phủ định". Nếu chưa đối chiếu được thì viết "Fig. 4 không thể hiện nút phủ định".
- **Bản cài đặt lại — đã đo** [ghi rõ fold và tập dữ liệu]. `G^us` (đồ thị "không thoả", sinh bằng cách lật một nghiệm thoả do Minisat tìm ra) vẫn thoả CNF ở 11–19% frame neutral, và ~2% frame có CNF rỗng. Ở những frame này, nhãn "không thoả" mà discriminator học là sai.

### 2.3 Luật viết tay `¬AU1 ∨ ¬AU9` không được dữ liệu ủng hộ

Số liệu trên outer train fold 2 (87.208 frame), lấy từ `au_pair_stats_DISFA_fold2.csv`: AU1 có 5.037 frame, AU9 có 4.186. Số frame đồng xuất hiện là O = 347, trong khi kỳ vọng nếu hai AU độc lập là E ≈ 242, nên **lift ≈ 1.44**. Đây là ước lượng điểm trên một fold và chưa có CI.

- **Phát biểu được ngay:** luật này **không qua** tiêu chí nhận ở §3, vốn đòi UCB95(lift) < 0.8.
- **Muốn nói "hai AU liên hệ dương / luật sai chiều"** thì cần LCB95(lift) > 1 theo bootstrap subject trên cả 3 fold. Lấy số này từ cột `lift_ci_lo` của `rules_all.csv`.

### 2.4 Tầng 1 hiện có quá khớp nặng; contrastive không phân kỳ — *đã đo*

Nguồn: `runs_retry1/{baseline,current,full}/fold{1,2,3}/seed0/history.json` (Drive, kiểm 19/11), 20 epoch, 1 seed. Cả 9 run dùng `experiment_data.py` **trước** bản sửa augmentation: hash trong `config.json → source_hashes` khớp với `experiment_data.py.bak_20261113_1402`, không khớp bản hiện tại.

**Contrastive không phân kỳ.** Các cột thô của `full` giảm đều, epoch 1 → 20:

| fold | `global_con` | `node_con` | `cross_con` |
|---|---|---|---|
| 1 | 2.70 → 2.41 | 1.52 → 1.08 | 1.16 → 1.08 |
| 2 | 2.76 → 2.38 | 1.46 → 0.93 | 1.16 → 1.07 |
| 3 | 2.65 → 2.28 | 1.57 → 1.09 | 1.14 → 1.06 |

Chẩn đoán "contrastive phân kỳ" trong `Luong_xu_ly_du_an.md` là ảo giác của cột `total` (nhân `ramp`). Quyết định "không sweep η/ζ/τ" vì lý do này **không còn căn cứ**.

Ở `current`, số hạng contrastive gần như không học: `global_con` chỉ từ 6.9 → 6.6 (gần mức ngẫu nhiên), `cross_con` đứng ở 1.67–1.68 từ epoch 1. Cùng với quyết định 12/11, đây là thêm lý do bỏ `current`.

**Quá khớp nặng.** `wa` trên train về 0.0000 ở epoch 20 (từ ~0.03–0.04 ở epoch 1); val macro-F1 (ngưỡng 0.5) đạt đỉnh sớm rồi giảm:

| variant | val F1 tốt nhất, fold 1 / 2 / 3 (epoch) | TB tốt nhất | TB epoch 20 |
|---|---|---|---|
| `baseline` | 0.412 (2) / 0.715 (1) / 0.537 (1) | **0.555** | 0.510 |
| `current` | 0.397 (5) / 0.689 (7) / 0.549 (7) | 0.545 | 0.511 |
| `full` | 0.389 (5) / 0.705 (1) / 0.527 (8) | 0.540 | 0.507 |

- Chênh lệch giữa variant (≤ 1.5 điểm) nhỏ hơn nhiều chênh lệch giữa fold (≥ 30 điểm), nên với 1 seed **không kết luận được** variant nào hơn.
- Fold 1 yếu bất thường: ở epoch 1 của `full`, F1 AU1 = 0.006, AU2 = 0.004. Khớp với vấn đề inner val fold 1 quá thưa (§3).
- Mọi kết quả Tầng 1 và Tầng 2 hiện có (kể cả phép đo 13/11 ở §6) đều đặt trên detector này.

---

## 3. Pipeline

Hai nhánh độc lập, gặp nhau ở bước cuối.

### Tầng 1 — Bộ nhận diện AU (có huấn luyện)

| Khối | Vào | Ra |
|---|---|---|
| Backbone ResNet-50 | ảnh `3×224×224` | `(B, 49, 2048)` → `global_linear` → `(B, 49, 512)` |
| Backbone Swin-B | ảnh `3×224×224` | `(B, 49, 1024)` → `global_linear` → `(B, 49, 512)` |
| AU head — 8 nhánh Conv1D độc lập | `(B, 49, 512)` | `V_a (B, 8, 256)` · `p_a (B, 8)` |
| Expr head — 7 nhánh | `(B, 49, 512)` | `V_e (B, 7, 256)` · `p_e (B, 7)` |
| Projection heads (chỉ lúc train) | `V_a, V_e` | `z_g (B,128)` · `z_a (B,8,128)` · `z_e (B,7,128)` |

**Hàm mất mát:** `L = L_wa + 0.05·L_we + ramp(t)·(η·L_global + ν·L_node + ζ·L_cross)`
- `ramp(t) = min(1, t / warmup)`, với t là số epoch tính liên tục.
- `L_we` là BCE trên nhãn biểu cảm giả (§2.1).
- LR theo cosine, giảm từ 1e-4 về 0 trong `epochs` epoch.

**Theo dõi loss:** đọc các cột thô `global_con`, `node_con`, `cross_con` trong `history.json`, không đọc cột `total`. `total` có nhân `ramp`, mà ramp trung bình ở epoch 1 chỉ là 1/6 khi warmup = 3 (1/2 khi warmup = 1). Vì thế `total` tăng dần ngay cả khi số hạng contrastive đứng yên (xem §7).

**Augmentation — đã sửa trên Drive (13/11 14:02), chưa có run nào dùng.**
- Trước sửa: `image_train` trong `Contrastive_V1/utils.py` đã comment `PlaceCrop` và `SetFlip`, còn `experiment_data.py` gọi transform với `flip=0, offset=(0,0)`. Ảnh train chỉ khác ảnh test ở ColorJitter ±0.1. Đây là cấu hình của cả 9 run hiện có (§2.4).
- Bản sửa nằm trong `experiment_data.py` (class `strong_train_aug`, thay `image_train` cho split `fit`; `utils.py` không đổi): `Resize(256)` → `RandomResizedCrop(224, scale 0.70–1.0, ratio 0.85–1.18)` → lật ngang 0.5 → `ColorJitter(0.4, 0.4, 0.4, 0.08)` → grayscale 0.2 → Gaussian blur 0.3 → normalize → `RandomErasing(0.25, scale 0.02–0.15)`. Test giữ `Resize(256) + CenterCrop(224)`.
- Bản sửa **mạnh hơn** đề xuất ban đầu (chỉ crop + lật). Lật ngang không đổi nhãn vì cả 8 AU của DISFA đối xứng hai bên. `RandomErasing` có thể che đúng vùng của AU nhỏ (mắt cho AU1/2/4, miệng cho AU25/26) trong khi nhãn giữ nguyên, tức là thêm nhiễu nhãn (xem §7).
- Hash mã nguồn đã đổi, nên **mọi variant, kể cả baseline, phải train lại**. Không so run mới với run cũ.

**Chọn checkpoint:** theo macro-F1 trên inner val, ngưỡng 0.5; khi hoà thì giữ epoch sớm hơn.
- Inner val cũ của fold 1 (SN001, SN006, SN021) có AU1 = 73 và AU2 = **4** frame dương trên 14.535 frame. Toàn bộ số frame này đến từ SN021; SN001 và SN006 không có frame AU1/AU2 nào. Với 4 frame dương, F1 của AU2 trên val nhảy 0 → 0.26 → 0 giữa hai epoch liền nhau (run `baseline`). Mức nhảy đó bằng 0.033 macro-F1, lớn hơn chênh lệch giữa các epoch.
- **Đã quyết định (20/11): rút lại inner val, chung một quy tắc cho cả 3 fold** (`splits_v2`, `--min-val-positive 100`): dùng seed 2026, rút trên cùng luồng RNG như bản cũ, chỉ nhận bộ 3 subject mà mọi AU có ≥ 100 frame dương. Lần rút đầu giống hệt bản cũ, nên fold 2/3 giữ nguyên, chỉ fold 1 đổi.
  - Ở fold 1 có 561/816 bộ 3 subject thoả quy tắc. Lấy bộ thoả đầu tiên trên luồng RNG, tương đương rút ngẫu nhiên đều trong các bộ thoả, nên không cố ý chọn bộ "giàu" AU1/AU2, vốn sẽ làm fit mất mẫu hiếm.
  - Quy tắc chỉ dùng nhãn của outer train và được chốt trước mọi run mới. Outer test của cả 3 fold không đổi.
  - Mọi run mới dùng `splits_v2`. `splits/` cũ giữ nguyên, vì 9 run trong `runs_retry1` tham chiếu hash của nó.
  - **Kết quả (sinh trên Colab 20/11):** fold 1 rút 2 lần, val mới là **SN002, SN016, SN032**; fold 2 và fold 3 giữ nguyên.
  - **Cái giá đã chấp nhận:** SN016 và SN032 là hai subject có nhiều AU1/AU2 nhất, nên fit fold 1 mất khoảng một nửa số frame dương của ba AU:
    - AU1: 3235 → 1794
    - AU2: 2000 → **1098**
    - AU26: 8710 → 4750
    
    Đây là fit nhỏ nhất trong 3 fold (AU2 ở fold 2 là 3813, fold 3 là 4190). Phương án thêm mức trần "val ≤ 1/3 số frame dương mỗi AU" (fit AU2 fold 1 còn 1827, nhưng fold 2 sẽ đổi val) đã được cân nhắc và **không chọn** (20/11).
  - **Hệ quả cần ghi trong luận văn:** điểm AU1/AU2/AU26 ở test fold 1 có thể thấp hơn chỉ vì fit nhỏ hơn. Cách giảm nhẹ là refit trên toàn bộ outer train (fit + val) với số epoch đã chọn trên val (xem §5, phương án (b)).

**Variant:**
- Đang có: `baseline` (η=ν=ζ=0) · `global` · `node` · `cross` · `global_cross` · `full`.
- `current` bỏ khỏi kế hoạch chạy (quyết định 12/11); số cũ chỉ giữ làm tham khảo.
- Lưu ý: queue hiện có **chỉ cấp key cho `L_global`**; node loss chưa có queue (`EXPERIMENT_PROTOCOL.md`: "Chưa dùng node queue"). Vì vậy `full + queue` **không** tăng được coverage của AU2/AU9 ở node loss. Muốn kiểm giả thuyết này phải cài thêm node-level queue, và đó là một variant mới chưa có trong code.

### Tầng 2a — Rút luật (chỉ từ nhãn `fit`, không qua mạng)

**Ứng viên:** 28 cặp loại trừ `¬AU_i ∨ ¬AU_j` và 56 cặp kéo theo có hướng `AU_i → AU_j`, tổng 84.

**Thước đo chung** cho cả hai loại là lift của mẫu vi phạm: `lift = (O + 0.5) / (E + 0.5)`.
- Loại trừ: mẫu vi phạm là `(1,1)`, với `E = n_i·n_j / N`.
- Kéo theo: mẫu vi phạm là `(1,0)`, với `E = n_i·(N − n_j) / N`.

**Bootstrap 2000 lần theo subject** của tập fit (mặc định `--n-boot 2000` trong code). Resample theo subject chứ không theo frame, vì DISFA chỉ có 27 subject và các frame liên tiếp cách nhau 50 ms.

**Tiêu chí nhận luật:**
- `E ≥ 50`;
- `UCB95(lift) < 0.8`;
- ≥ 70% subject cùng chiều (`lift_s < 1`), chỉ tính các subject có `E_s ≥ 5`;
- riêng luật kéo theo: thêm `LCB95(P(j|i)) ≥ 0.6`.

Trọng số `w0 = min(5, −log UCB95(lift))`. Mỗi fold có một bảng luật cố định, dùng chung cho mọi variant và seed.

**Bỏ bước lọc `help − hurt` khỏi tiêu chí nhận luật;** chỉ giữ nó làm số chẩn đoán. Lý do:
1. "help" (dự đoán vi phạm trong khi nhãn thật không vi phạm) không có nghĩa là decoder sửa đúng. Với luật loại trừ, decoder có thể tắt nhầm AU kia.
2. Inner val chỉ có 3 subject và đã được dùng để chọn λ (và tune ngưỡng C1 ở nhánh phụ). Chọn thêm từng luật trên đó làm tăng quá khớp vào val.
3. λ được chọn trên val với λ = 0 nằm trong lưới, và đó đã là một cổng tắt luật toàn cục.
4. Code chuẩn (`stage2_decoder/`) không cài bước này, chỉ notebook `Tang2_Decoder.ipynb` có. Hai nơi phải thống nhất.

Nếu vẫn muốn lọc từng luật, hãy dùng ΔF1 trên val khi bỏ riêng từng luật (leave-one-rule-out) thay cho `help − hurt`.

### Tầng 2b — Giải mã MAP chính xác

```
y* = argmax_y  Σ_i y_i·(logit p_i + b_i)  −  λ·Σ_r w_r·V[y,r]
```

Khi b = 0, công thức này tương đương với `Σ[y log p + (1−y) log(1−p)]`, chỉ sai một hằng số. Decoder duyệt hết 256 cấu hình cho mỗi frame, không dùng SAT solver, GCN hay xấp xỉ.

| Nhánh | Luật | `b_i` | `λ` |
|---|---|---|---|
| **C0** | không | 0 | — |
| **C1** | không | `−logit(t_i)`; `t_i` tune trên val, lưới 0.05–0.95, bước 0.01 | — |
| **R0** | luật dữ liệu | 0 | chọn trên val |
| **R1** | luật dữ liệu | như C1 | chọn trên val |
| **R_FACS** | 5 luật loại trừ viết tay cũ (`core.OLD_EXCLUSION`), `w_r = 1` | 0 (như R0) | chọn trên val |

- Lưới λ: `{0, .1, .25, .5, .75, 1, 1.5, 2, 3, 4, 6, 8}`. Khi hoà thì chọn λ nhỏ nhất.
- **Nhánh chính là R0 (quyết định 20/11), bỏ R\*.** So sánh chính là `R0 − C0`. Các so sánh phụ:
  - `R0 − R_FACS`: trả lời Q2a, vì cùng decoder, cùng bias 0, chỉ khác nguồn luật;
  - `R_FACS − C0`;
  - `R1 − C1`;
  - `C1 − C0`: đo riêng tác động của việc chỉnh ngưỡng.
- Lý do bỏ C1/R1 khỏi vị trí chính:
  - **Lý do tiên nghiệm:** C1 chỉnh 8 ngưỡng (mỗi ngưỡng trên lưới 91 điểm) chỉ trên 3 subject val. Đó là nhiều bậc tự do nhất trong cả pipeline, trong khi R0 chỉ chọn một λ.
  - **Bằng chứng thăm dò:** trên detector cũ (notebook 13/11, test đã mở), C1 thấp hơn C0 tới 4 điểm ở một fold, và R\* luôn chọn R1 nên chịu luôn thiệt hại đó.
  - Quyết định này **có tham khảo** số test thăm dò, và luận văn phải ghi rõ điều đó. C1 và R1 vẫn được báo cáo đầy đủ.
- Giai đoạn thiết kế dùng `--val-only` (`decode_val.json`): chỉ đọc inner val, không đụng outer test. Test chỉ được evaluate và decode **một lần**, sau khi đã chốt Tầng 1.
- Code chuẩn: `Contrastive_V1/stage2_decoder/` (`build_rules` → `decode` → `summarize`, chạy gộp bằng `run_all`), có test ở `tests/test_stage2.py`.

---

## 4. Đầu ra

### Tệp sinh ra — theo cấu trúc thật trên Drive (`MyDrive/Sym`, kiểm 19/11)

| Tệp | Nội dung |
|---|---|
| `runs_retry1/<variant>/fold<k>/seed<s>/best.pt`, `last.pt` | checkpoint (~0,49 GB mỗi file, `last.pt` chỉ cần khi resume) |
| `history.json` | loss tách theo số hạng (`total`, `wa`, `we`, `global_con`, `node_con`, `cross_con`) và val metrics mỗi epoch |
| `config.json`, `manifest.json`, `environment.json`, `source/` | truy vết đầy đủ |
| `evaluation/test_metrics.json`, `test_predictions.npz` | kết quả outer test |
| `evaluation_val/val_metrics.json`, `val_predictions.npz` | dùng để chọn ngưỡng và λ |
| `stage2_v2/rules/fold{k}/rules.json`, `rules_all.csv` | bảng luật mỗi fold (chỉ từ nhãn fit của `splits_v2`) |
| `stage2_v2/results/<variant>/fold{k}/seed{s}/decode_val.json` | giai đoạn thiết kế, chỉ val (`--val-only`) |
| `stage2_v2/results/.../decode_summary.json`, `test_subject_counts.npz` | sau khi mở test: mọi nhánh, Δ và CI theo fold |
| `stage2_v2/summary.json` | gộp 3 fold × seed, kèm kết luận theo §6 |
| `stage2_out/` | kết quả notebook `Tang2_Decoder.ipynb` ngày 13/11 trên detector cũ — chỉ là thăm dò |

**Đã thống nhất Tầng 2 (20/11):** module `stage2_decoder` là bản chuẩn. Module đọc val ở `evaluation_val/` (vẫn nhận bố cục cũ `evaluation/`), có nhánh `R_FACS`, có chế độ `--val-only`, và có test. Notebook `Tang2_Decoder.ipynb` lệch đề cương ở 5 điểm (bootstrap luật 1000 lần, CI 500 lần, lưới λ 8 giá trị, còn lọc help−hurt, CI theo từng fold) nên không dùng nữa.

### Bảng và hình cho luận văn

1. **Bảng chính** — macro-F1 và F1 từng AU: lấy mean 3 fold cho mỗi seed, rồi báo mean ± SD qua seed, cho từng variant.
2. **Bảng ablation Tầng 1** — baseline / global / node / cross / full.
3. **Bảng Tầng 2** — C0, C1, R0, R1, R_FACS, kèm Δ và CI bootstrap theo subject; so sánh chính là `R0 − C0`.
4. **Bảng luật** — luật nào qua kiểm định ở fold nào, đối chiếu với cột `old_rule`.
5. **Hình pipeline** — hai nhánh và điểm hợp lưu.
6. **Hình chẩn đoán** — quỹ đạo `wa`, các cột contrastive thô và val macro-F1 theo epoch, trước và sau khi sửa augmentation.
7. **Bảng giao thức** — đối chiếu giao thức của nghiên cứu này với paper (chọn epoch, ngưỡng, số lần chạy).

---

## 5. Outcome mong muốn

### Mức tối thiểu

| Hạng mục | Trạng thái |
|---|---|
| Ba phát hiện ở §2 có bằng chứng | **một phần**: 2.1 đã chứng minh; 2.2 đã chứng minh cho bản cài đặt lại, phần về paper còn là suy luận; 2.3 cần CI trên 3 fold |
| Phương pháp thay thế có kiểm định và suy luận chính xác | **code xong**, chưa có kết quả trên Tầng 1 đã sửa |
| Báo cáo đạt chuẩn: nhiều seed, CI theo subject, không rò rỉ outer test, siêu tham số chọn trên inner val | **chưa đạt**: mới có 1/3 seed |

Phần này **không phụ thuộc vào việc có vượt điểm paper hay không**, và tự nó đã là một đóng góp đứng được.

### Mức kỳ vọng

| Mục tiêu | Trạng thái |
|---|---|
| Contrastive cải thiện so với baseline của chính mình | **chưa đạt**: hiện `full − baseline = −0.31` (1 seed) |
| Tầng 2: `R0 − C0 > 0`, CI không chứa 0, mức +0.2 đến +0.5 | **chưa đạt**: lần đo thăm dò 13/11 (detector cũ) có R0 − C0 = +0.32 nhưng CI chứa 0 |
| Hết quá khớp: `wa` không về 1e-05, val đạt đỉnh sau epoch 2 | **chưa đạt ở 9 run cũ** (`wa` → 0.0000, đỉnh val ở epoch 1–8, §2.4); **pilot 22/11 (fold 2, seed 0) vẫn chưa đạt**: `wa` 0.006–0.007 nhưng đỉnh val ở epoch 1. **4/18 run trên RTX 5090 (23/11, seed 0, fold 1–2) đạt**: `wa` cuối 0.004–0.007, đỉnh val ở epoch 3–5; sau đỉnh val vẫn giảm 1–10 điểm. Cùng cấu hình mà pilot trượt còn run này đạt, nên tiêu chí này nhạy với nhiễu |

### Mức tốt nhất

Vượt **62.94** macro-F1 trên DISFA. Khoảng cách hiện tại là **2.41 điểm**, tính so với baseline seed 0 = 60.53 (mới có 1 seed, chưa có SD).

Bảng dưới là **giả định để lập kế hoạch, không phải kết quả:**

| Nguồn bù điểm | Thấp | Cao | Loại |
|---|---|---|---|
| Sửa quá khớp (augmentation) | +0.5 | +2.0 | sửa lỗi |
| Khớp giao thức train (refit trên `fit + inner val`) | +0.5 | +1.5 | vệ sinh |
| Đổi sang Swin-B | +1.0 | +1.5 | backbone của paper |
| Tune ngưỡng từng AU (C1) | chưa đo | chưa đo | vệ sinh |
| Tune contrastive sau khi hết quá khớp | 0.0 | +0.5 | **đóng góp** |
| Tầng 2 decoder (R0 so với C0) | +0.25 | +0.5 | **đóng góp** |

Cộng các mức thấp được 62.78 và các mức cao được 66.5, nhưng **các khoản không cộng thẳng được**:
1. Augmentation và refit cùng chữa một bệnh (quá khớp/thiếu dữ liệu), nên phần lợi chồng lên nhau.
2. Detector càng tốt thì decoder càng còn ít lỗi để sửa.
3. "Mức thấp" chưa phải kịch bản xấu: §7 nêu Swin-B có thể cho ≤ 0 (paper đo trên BP4D được −0.5), và augmentation cũng có thể không giúp. Kịch bản xấu thật là không vượt được paper. Khi đó luận văn đứng trên mức tối thiểu.

**So sánh với 62.94 phải cùng giao thức.**
- 62.94 là kết quả của một lần chạy, không seed, không CI [cần kiểm cách paper chọn epoch và ngưỡng].
- Số của nghiên cứu này là mean qua seed, với mô hình chọn trên inner val, tức giao thức chặt hơn.
- Báo cáo hai dòng:
  - **(a) giao thức chặt** — kết quả chính;
  - **(b) giao thức khớp paper** — refit trên `fit + inner val` với số epoch cố định lấy từ (a). Dòng này chỉ dùng để so với 62.94.
    > **Đã chốt 23/11:** train lại mỗi run (a) đã xong trên **đủ 18 subject** outer-train (fit + inner val), cùng code và cấu hình đã khoá; lịch cosine 20 epoch giữ nguyên và dừng sau epoch E mà run (a) chọn trên inner val; model là `last.pt`; trọng số lớp của L_wa tính lại trên 18 subject. Lý do giữ lịch 20 epoch và dừng ở E (thay vì nén lịch còn E epoch): để model refit đi đúng quỹ đạo của checkpoint đã chọn ở (a), chỉ khác là có thêm dữ liệu. 3 fold ngoài là fold gốc của ME-GraphAU, trùng paper; inner val là phần duy nhất ta tự chia.

**Xung đột giữa refit và Tầng 2.** Sau khi refit trên `fit + inner val` thì không còn val để chọn λ (và tune ngưỡng C1 ở nhánh phụ). Cách xử lý: lấy λ và `t_i` từ mô hình (a), áp nguyên cho mô hình (b), và ghi rõ đây là chuyển giao tham số. Không tune lại trên test.

**Cảnh báo phải nêu trong luận văn:**
- Đòn bẩy chắc nhất (Swin-B) là backbone của chính paper. **Paper có số riêng cho Swin-B trên DISFA: 64.5** (21/11). Vì vậy dòng "Đổi sang Swin-B" trong bảng trên **không** được dùng để vượt 62.94. Đổi sang Swin-B thì mốc phải vượt là 64.5.
- Khớp giao thức và tune ngưỡng là vệ sinh nghiên cứu; sửa quá khớp là sửa lỗi.
- Đóng góp thật chỉ còn **contrastive ở Tầng 1** và **decoder ở Tầng 2**. Nếu vượt 62.94 mà toàn bộ phần vượt đến từ Swin-B thì hội đồng sẽ hỏi đúng câu đó.
- Vì vậy bảng chính phải tách đóng góp theo từng khoản, đo trên cùng backbone.

---

## 6. Tiêu chí thành công và tiêu chí dừng

**CI dùng chung cho mọi tiêu chí:** bootstrap 2000 lần, resample subject **trong từng fold**, rồi lấy trung bình 3 fold (`stage2_decoder/summarize.py`). Phép so sánh ghép cặp trên cùng fold/seed. Mỗi seed cho một CI.

**Tầng 2 được đầu tư tiếp** chỉ khi `R0 − C0 > 0`: mean qua seed dương, và CI không chứa 0 ở ít nhất 2/3 seed (cài trong `summarize.verdict`). Trước 20/11, tiêu chí là `R* − C1 > 0` và `R* − C0 > 0`; đã đổi khi bỏ R\* (§3).

> Đo lần đầu (13/11, trên Tầng 1 chưa sửa): **TRƯỢT**. R* thua C0 ở 2/3 variant, mọi CI của `R*−C0` đều chứa 0. So sánh sạch `R0 vs C0` cho +0.32 điểm trung bình, chưa tách được khỏi nhiễu.
>
> Phép đo này đặt trên một detector đang quá khớp nặng, nên phải **đo lại sau khi sửa Tầng 1** rồi mới kết luận.
>
> Chạy thử 21/11 (cell E: `stage2_decoder`, 6 run `runs_retry1` × `splits` cũ, **chỉ val**). Mục đích là kiểm module, nên số liệu không dùng để báo cáo, vì λ và ngưỡng được chọn trên chính val này.
> - Module chạy hết 6 run trong khoảng 30 giây, C0 khớp với `val_metrics.json`.
> - `R0 − C0` trên val chỉ từ +0.00 đến +0.87 điểm (trung bình +0.44). Đây đã là cận trên. Có một run λ chọn ra bằng 0.
> - `C1 − C0` lớn hơn nhiều, từ +1.5 đến +10.6. Ở fold 3, ngưỡng AU1/AU2 chạm biên lưới 0.95, cho thấy detector cũ lệch hiệu chỉnh giữa các subject.
> - Dự đoán C0 vi phạm luật dữ liệu ở 2–7% số frame, nên decoder chỉ có thể sửa được phần nhỏ đó.
> - Luật thay đổi nhiều giữa các fold: lần lượt 6, 2 và 4 luật, chỉ `AU6 → AU25` có mặt ở cả 3 fold. Trong 5 luật FACS viết tay, mỗi fold nhận tối đa 1 luật, và luật được nhận khác nhau giữa các fold. `¬AU1 ∨ ¬AU9` và `¬AU2 ∨ ¬AU9` bị loại ở cả 3 fold.
> - `R0` hơn `R_FACS` ở 5/6 run, nhưng chênh lệch đều dưới 1 điểm.

**Contrastive được coi là có đóng góp** khi thoả cả hai bước:
1. Chọn **một** cấu hình contrastive trên inner val **trước khi mở test**: `full` hoặc cấu hình sweep tốt nhất trên val.
   > **Đã chốt 22/11: `full`, không sweep**, trên cấu hình pilot đã khoá (CLAUDE.md §6). Lý do: val gộp, hoặc val fold 2 dùng cho mọi fold, đều chứa subject test của fold khác.
2. Cấu hình đó so với `baseline` có mean Δ > 0 qua 3 seed, CI không chứa 0 ở ít nhất 2/3 seed, **và Δ > 0 ở cả 3 seed** (điều kiện cuối chốt 22/11, trước khi mở test).

> **Cài 22/11:** `stage2_decoder/contrast_ci.py`, cùng hàm bootstrap với `R0 − C0`.
>
> **[mô phỏng 22/11, số tổng hợp; đã chốt thêm điều kiện 3 seed — tái tạo: `python -m stage2_decoder.sim_contrast_rule`, 1000 bootstrap mỗi lần lặp]** CI theo từng seed chỉ gồm dao động giữa subject, không gồm dao động giữa các lần train. 2000 lần lặp mỗi dòng, 27 subject, mức F1 theo bảng của paper; độ lớn nhiễu là giả định:
>
> | SD của Δ giữa các seed (điểm) | ĐẠT nhầm khi Δ thật = 0 | như trên, thêm "Δ > 0 ở cả 3 seed" | phát hiện Δ thật ≈ +1 | như trên, thêm điều kiện | phát hiện Δ thật ≈ +2 | như trên, thêm điều kiện |
> |---|---|---|---|---|---|---|
> | 0.9 | 1.4% | 0.9% | 19% | 16% | 68% | 66% |
> | 1.2 | 3.6% | 2.1% | 22% | 18% | 64% | 59% |
> | 1.7 | 8.2% | 4.0% | 29% | 19% | 60% | 48% |
> | 2.3 | 15.1% | 6.2% | 32% | 18% | 58% | 39% |
>
> Hệ quả: "không ĐẠT" **không** chứng minh contrastive vô ích, vì hiệu ứng cỡ +1 điểm thường không phát hiện được với 27 subject và 3 seed. Luôn báo Δ từng seed và mean ± SD cạnh kết luận.

Chỉ một so sánh chính này được mở test. Các variant còn lại được báo cáo như ablation và không dùng làm tiêu chí, để tránh so sánh nhiều lần.

**Kết quả âm vẫn là kết quả.** Nếu sau khi sửa Tầng 1 mà luật vẫn không giúp, kết luận đúng là:
- Trên tập nhãn đầy đủ, detector đã tự học được quan hệ đồng xuất hiện giữa các AU từ nhãn.
- Decoder chỉ can thiệp ở các frame mà dự đoán vi phạm luật, và mỗi lần can thiệp có thể sửa đúng hoặc tắt nhầm AU, nên lợi ích ròng nhỏ hơn nhiễu.
- Giá trị thật của luật khi đó nằm ở **chế độ ít nhãn**: rút luật từ phần có nhãn, rồi áp lên detector được train với ít nhãn. Đó là thí nghiệm nên làm tiếp nếu còn thời gian.

---

## 7. Rủi ro

| Rủi ro | Mức | Giảm thiểu |
|---|---|---|
| Augmentation không chặn được quá khớp | cao | chạy thử 1 fold trước khi train toàn bộ |
| Swin-B không cho +1.5 trên setup này | cao — paper đo BP4D **−0.5** | dò 1 fold trước khi đặt cược |
| Biên độ giữa fold (12.84) gấp 8.7 lần giữa variant (1.47) | cao | so sánh ghép cặp trong từng fold, nhiều seed |
| ~~Chẩn đoán "contrastive phân kỳ" có thể sai~~ | **đã xác nhận sai (19/11, §2.4)**: các cột thô giảm đều | mở lại sweep η/ζ/τ, nhưng chỉ **sau** khi có run hết quá khớp |
| `strong_train_aug` quá mạnh cho AU tinh: `RandomErasing` che vùng AU mà nhãn giữ nguyên; ColorJitter 0.4 + grayscale làm mờ dấu hiệu nhỏ | trung bình | run thử 1 fold so với bản chỉ crop + lật; nếu F1 các AU nhỏ (AU1/2/9/26) tụt thì bỏ `RandomErasing` trước |
| `full + queue` không giúp AU hiếm vì queue chỉ cấp cho `L_global` | trung bình | cài node-level queue, hoặc bỏ giả thuyết này |
| Quá khớp vào inner val: λ và checkpoint đều chọn trên 3 subject (ngưỡng C1 chỉ ở nhánh phụ) | trung bình | không thêm bước chọn trên val (bỏ lọc help−hurt); với AU thưa trong val thì dùng ngưỡng cố định 0.5 |
| **Rò rỉ khi chọn siêu tham số chung** (22/11): val fold 2 gồm SN008 (test fold 1), SN016 và SN032 (test fold 3); val gộp chạm 2/9, 2/9, 3/9 subject test | **cao** | **đã khoá cấu hình pilot (22/11)**, không tune thêm; công bố mọi lần đã nhìn val fold 2 |
| Inner val fold 1 quá thưa (AU2 chỉ 4 frame dương / 14.535) | trung bình | **đã xử lý (20/11)**: `splits_v2` đã sinh trên Drive, val fold 1 = SN002, SN016, SN032 |
| Fit fold 1 trong `splits_v2` thiếu AU1/AU2/AU26 (khoảng −45%) | trung bình | chấp nhận có chủ đích; báo cáo điểm theo từng fold; cân nhắc refit trên fit + val cho model cuối |
| Hai bản cài Tầng 2 (notebook đã chạy và module `stage2_decoder` chỉ có ở local) đọc val ở hai đường dẫn khác nhau | trung bình | chọn một bản làm chuẩn, sửa đường dẫn, đo lại trên cùng một bản |
| Chưa xác minh được con số và giao thức của paper | trung bình | lấy PDF SymGraphAU (`paper.txt` hiện tại là bài khác) |
| Ngân sách GPU Colab | trung bình | chép ảnh về `/content`; dùng `--stop-after` + `--resume` |

---

## 8. Thay đổi so với bản 1

1. **§1:** tách Q2 thành Q2a (nguồn luật) và Q2b (cách suy luận), vì Q2 gộp hai thay đổi nên không quy được nguyên nhân. Thêm nhánh `R_FACS`.
2. **§2:** ghi mức chắc chắn cho từng phát hiện.
   - 2.1 là hệ quả của định nghĩa, không phải phép đo; bỏ câu "đóng góp trung tâm không mang thông tin" vì quá mạnh, và Tầng 1 của chính nghiên cứu cũng dùng `M_AE`.
   - 2.2 tách phần đã chứng minh từ code (bản cài đặt lại) khỏi phần suy luận từ Fig. 4.
   - 2.3 ghi rõ lift 1.44 là ước lượng điểm trên một fold, chưa có CI.
3. **§3 Tầng 1:** thêm shape của Swin-B; ghi augmentation đang bị tắt trong code và hệ quả phải train lại toàn bộ; đề xuất rút lại inner val fold 1; bỏ `current`; ghi rõ queue chỉ áp cho global loss.
4. **§3 Tầng 2a:** sửa số bootstrap 1000 → 2000 cho khớp code; ghi đủ công thức lift và E; bỏ lọc `help − hurt` khỏi tiêu chí nhận luật.
5. **§3 Tầng 2b:** sửa "bias = ngưỡng C1" thành `b_i = −logit(t_i)`; ghi lưới λ, quy tắc hoà, cách chọn R*.
6. **§4:** đối chiếu với cấu trúc thật trên Drive (19/11). Giữ `stage2_out/` và `evaluation_val/` vì đây là đường dẫn đã thực sự chạy; ghi rõ có hai bản cài Tầng 2 chưa thống nhất.
7. **§5:**
   - sửa trạng thái mức tối thiểu ("phần lớn đã đạt" → từng mục cụ thể);
   - đánh dấu bảng bù điểm là giả định và nêu lý do không cộng thẳng;
   - thêm dòng tune ngưỡng C1 (vệ sinh);
   - thêm yêu cầu so sánh cùng giao thức và cách xử lý xung đột giữa refit và Tầng 2.
8. **§6:** định nghĩa CI chung; yêu cầu Tầng 2 thắng cả C1; chỉ một so sánh contrastive chính, chọn trên val trước khi mở test; viết lại đoạn kết quả âm (câu "`w_r = 0` ở mọi frame mà nhãn thật vi phạm" lẫn giữa trọng số luật và loss lúc train — `L_rule` đã hoãn từ 02/11).
9. **§7:** thêm 5 rủi ro mới tìm thấy khi đối chiếu code.
10. **Cập nhật 19/11** (sau khi kéo mã nguồn và log từ Drive về):
    - thêm §2.4: contrastive không phân kỳ, Tầng 1 cũ quá khớp nặng, kèm số liệu 9 run;
    - §3 Tầng 1: augmentation đã được sửa trên Drive bằng `strong_train_aug` trong `experiment_data.py`; ghi cấu hình cụ thể và xác nhận bằng hash rằng 9 run cũ chưa dùng nó;
    - §5: cập nhật trạng thái mục "hết quá khớp";
    - §7: đóng rủi ro chẩn đoán phân kỳ, thêm rủi ro augmentation quá mạnh.
11. **Cập nhật 20/11:** chốt việc rút lại inner val (`splits_v2`, ≥ 100 frame dương mỗi AU, cùng seed 2026); chỉ fold 1 đổi, val mới là SN002, SN016, SN032. Code ở `experiment_data.py` (`min_val_positive`), test ở `tests/test_contrastive.py`. Ghi lại cái giá là fit fold 1 thiếu AU1/AU2/AU26, và việc đã không chọn mức trần 1/3.
12. **Cập nhật 20/11 — Tầng 2:**
    - thống nhất về module `stage2_decoder`: đường dẫn `evaluation_val/`, nhánh `R_FACS`, chế độ `--val-only`, test end-to-end;
    - lấy R0 làm nhánh chính và bỏ R\*; tiêu chí ở §6 đổi thành `R0 − C0`;
    - đầu ra mới ở `MyDrive/Sym/stage2_v2/`.
13. **Cập nhật 22/11 — pilot và D2:** pilot vẫn đạt đỉnh ở epoch 1; gói EMA + LR không có bằng chứng có lợi; phát hiện rò rỉ khi chọn cấu hình chung trên inner val (§6, §7).
14. **Khoá cấu hình 22/11:** cấu hình pilot, chỉ `baseline` và `full`, 18 run. Khoá sau khi đã nhìn val fold 2, và pilot trượt 1/3 tiêu chí: cả hai điều này phải công bố. Trước khi mở test còn phải quyết dòng (b) refit; điều kiện 3 seed đã chốt (§6); CI cho `full − baseline` đã code xong.
15. **Cập nhật 23/11 — 18 run chuyển sang RTX 5090, xong 4/18:**
    - Cả 18 run (a) và refit train trên một máy, vì hash khởi tạo khác Colab do CPU. Pilot trên L4 không thuộc 18 run.
    - Seed 0, fold 1–2: khoá đúng, cặp khởi tạo đúng.
    - Val tốt nhất 71.3 / 73.0 (fold 1) và 70.4 / 71.2 (fold 2), đỉnh ở epoch 3–5.
    - Fold 2 lặp lại pilot: loss train gần trùng, nhưng val lệch tới khoảng 5 điểm. Đây là mức nhiễu giữa hai run đơn lẻ trên val 3 subject.
    - `full − baseline` đổi dấu theo fold và cách đo. Chi tiết ở CLAUDE.md §7.
16. **Cập nhật 30/11 — nhãn biểu cảm giả:** 26,5% frame (57% frame có AU) hoà điểm khi tính `argmax(Y_a · M_AE)`; "Angry" và "Fear" gần như toàn bộ là tạo tác của thứ tự cột; `M_AE` chưa đối chiếu được với supplementary của paper. Giữ nguyên trong 18 run; sau đó chạy ablation γ = 0, `M_AE` xáo trộn, và nhãn giả xử lý mơ hồ (CONTEXT.md §3b, §6). Trong luận văn gọi là "nhãn biểu cảm giả theo nguyên mẫu FACS", không gọi là cảm xúc.
17. **Quyết định 30/11 (chủ dự án) — V1 → V2 → mở test một lần:** train nốt 18 run V1 (khoá, không đổi); thiết kế V2 = contrastive nhận biết subject (SA-Con, `Huong_SOTA_Contrastive.md` §5) + nhãn biểu cảm giả xử lý mơ hồ (CONTEXT.md §3b, §6 mục 8–9), Tầng 2 giữ nguyên; **đăng ký thiết kế V2 vào đề cương trước khi train V2**; outer test chỉ mở **một lần cho mọi so sánh đã đăng ký của V1 và V2**. Lý do: mở test V1 rồi mới thiết kế V2 thì V2 là lần nhìn test thứ hai. Code V2 nằm ở `Contrastive_V2/`, import V1 nhưng không sửa V1, nên viết được trong lúc 18 run V1 còn chạy; chỉ train V2 sau khi đủ 18 run.
18. **Đăng ký V2 (30/11):** §9. Chủ dự án chốt D1–D4: có `iat`, 3 seed, sampler lấy đều, không đăng ký track FMAE. Còn D5 (đối chiếu bảng nguyên mẫu) trước khi khoá; chưa train V2.
19. **Khoá đăng ký V2 (30/11):** D5 xong: bảng nguyên mẫu dựng từ EMFACS/FACSAID (AU chính) và Du et al. 2014 Table 1 (AU phụ) theo quy tắc cố định; khác bản nháp ở Fear (26 thành chính), Happy (bỏ 26), Disgust (`{9, 15, 17} + {4}`). Từ đây mọi thay đổi ở §9 phải ghi ngày, lý do và công bố.
20. **Code lõi V2 (30/11):** `Contrastive_V2/` cài đúng §9 (không sửa V1, nên 18 run V1 vẫn resume được). Các chi tiết §9 không nói rõ (seed của sampler C5, momentum encoder chạy chế độ train, IAT không ramp, ...) được ghi ở `Contrastive_V2/README.md`; không chi tiết nào đổi thiết kế đã khoá.
21. **Mở test và dòng (b) (code 1/12):** cell T là lần mở test duy nhất cho V1 + V2, tự kiểm đủ run đúng khoá trước khi đọc file test. Tầng 2 của refit không chọn lại gì (refit không còn val sạch): λ của từng nhánh, ngưỡng C1 và bảng luật lấy nguyên từ run (a) cùng variant/fold/seed. Bảng luật vì thế rút trên fit (15 subject), không rút lại trên 18 subject. Chỉ dòng (b) đặt cạnh 63.0.


---

## 9. Đăng ký thiết kế V2 — KHOÁ 30/11

**Trạng thái: KHOÁ ngày 30/11/2026.** Chủ dự án chốt D1–D4; D5 xong cùng ngày (bảng nguyên mẫu dựng từ nguồn, §9.3); D6 theo đề xuất. Sau khi chốt:
- không sửa nội dung; mọi thay đổi phải ghi thêm bên dưới, kèm ngày, lý do, và phải công bố trong luận văn;
- không xem kết quả test nào trước khi mọi run đăng ký ở đây xong và Tầng 2 chạy xong trên val;
- outer test mở **một lần** cho mọi so sánh đã đăng ký của V1 (§6) và V2 (§9.6).

Nguồn thiết kế: [Huong_SOTA_Contrastive.md](Huong_SOTA_Contrastive.md) §3, §5; [CONTEXT.md](CONTEXT.md) §3b, §6 mục 8–9. Mọi tham số dưới đây cố định từ trước; **không tham số nào được chọn bằng điểm val** (val của mỗi fold chứa subject test của fold khác, CLAUDE.md §7 mục 7).

### 9.1 Câu hỏi và so sánh

| Mã | So sánh | Câu hỏi | Loại |
|---|---|---|---|
| **P1** | `sacon − base2` | Contrastive nhận biết subject có giúp nhận diện AU không? | **Chính, có phán quyết** |
| **P2** | `R0 − C0` trên detector `sacon` | Luật + giải mã MAP có giúp detector V2 không? | Chính, có phán quyết |
| P3 | dòng (b) refit của `sacon` cạnh 63.0 | Vượt SymGraphAU cùng backbone không? | Mô tả (không phải kiểm định) |
| S1 | `base2 − base2_argmax` | Nhãn biểu cảm giả mới có giúp không? | Ablation, báo Δ và CI |
| S2 | `base2 − base2_noexpr` | Tác vụ biểu cảm phụ có giúp không? (ứng với 61.2 → 62.1 của paper) | Ablation, báo Δ và CI |
| S3 | `sacon − iat` | Contrastive so với đối kháng danh tính | Ablation, báo Δ và CI (D1 = có, chốt 30/11) |
| S4 | `sacon − full (V1)` | V2 so với V1 | Mô tả (sampler khác nhau, không ghép cặp) |

V1 giữ nguyên so sánh đã đăng ký (`full − baseline`, §6) và mở test cùng lần. Như vậy có hai họ phán quyết contrastive (V1 và V2). Với quy tắc "Δ > 0 ở cả 3 seed", tỷ lệ ĐẠT nhầm của mỗi họ là 0.9–6.2% theo mô phỏng §6, nên của cả hai họ tối đa khoảng gấp đôi; báo con số này cạnh kết luận.

### 9.2 Giữ nguyên từ V1

Dữ liệu và nhãn 8 AU đánh giá; 3 fold gốc; inner val `splits_v2`; ResNet-50 ImageNet; aug mạnh; AdamW lr 1e-4, wd 5e-4; cosine 20 epoch; batch 32; workers 4; val 1 lần/epoch ở ngưỡng 0.5; `best.pt` = F1 inner val cao nhất (hoà chọn sớm hơn); seed 0/1/2; head AU và head biểu cảm; `L_wa` và hệ số 0.05 của `L_we`; ramp 3 epoch cho phần contrastive. Tầng 2 giữ nguyên: bảng luật từng fold (dùng chung với V1), lưới λ, chọn λ và ngưỡng C1 trên val. Dòng (b) refit giữ nguyên quy trình.

### 9.3 Thay đổi dùng chung cho mọi variant V2 (kể cả `base2`)

1. **Sampler P×K theo subject:** mỗi batch 32 = 4 subject × 8 frame. Subject chọn ngẫu nhiên không lặp trong batch; frame trong subject lấy **đều** (D3, chốt 30/11). Một epoch có cùng số batch như V1 (`⌈N_fit / 32⌉`), nên 20 epoch so được với V1.
2. **Dataset trả thêm subject id** và nhãn của 4 AU DISFA chưa dùng (AU5, AU15, AU17, AU20). 4 AU này chỉ dùng để tạo nhãn giả, chỉ đọc trên frame **fit**; 8 AU đánh giá không đổi.
3. **Nhãn biểu cảm giả mới** (trừ `base2_argmax`, giữ quy tắc V1). 6 biểu cảm + Neutral. Bảng nguyên mẫu **dựng hoàn toàn từ hai nguồn, theo một quy tắc cố định** (D5, 30/11), không chỉnh tay từng ô:
   - **AU chính `P_e`** = nguyên mẫu EMFACS/FACSAID của biểu cảm e, giữ các AU DISFA có nhãn (12 AU: 1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26). Nguồn: bảng EMFACS/FACSAID (Ekman; bản chép ở Wikipedia "Facial Action Coding System", mục EMFACS): vui 6+12, buồn 1+4+15, ngạc nhiên 1+2+5B+26, sợ 1+2+4+5+7+20+26, giận 4+5+7+23, ghê tởm 9+15+17.
   - **AU phụ `S_e`** = các AU (nguyên mẫu hoặc biến thể) của e trong Du, Tao & Martinez, PNAS 2014, Table 1 (đo trên 230 người), giữ AU DISFA, bỏ những AU đã ở `P_e`.

   | Biểu cảm | AU chính `P_e` | AU phụ `S_e` | Ghi chú |
   |---|---|---|---|
   | Angry | 4, 5 | 17 | EMFACS có 7, 23; Du có 7, 10, 23, 24: không có nhãn trong DISFA |
   | Fear | 1, 2, 4, 5, 20, 26 | 25 | EMFACS có 7 |
   | Happy | 6, 12 | 25 | |
   | Sad | 1, 4, 15 | 6, 17 | Du có 11 |
   | Surprise | 1, 2, 5, 26 | 25 | |
   | Disgust | 9, 15, 17 | 4 | Du có 10, 24. **Nguồn lệch nhau:** một nguồn thứ cấp (open_dbm) ghi 9+15+16; chọn bản FACSAID vì có trích nguồn gốc |

   So với bản nháp: Fear chuyển 26 từ phụ sang chính; Happy bỏ 26 khỏi phụ; Disgust đổi từ `{9} + {15, 17}` thành `{9, 15, 17} + {4}`.

   Quy tắc gán nhãn, với `A` là tập AU đang bật trong 12 AU (không đổi so với bản nháp):
   - `A` rỗng → Neutral (one-hot).
   - Độ phủ chính `c_e = |P_e ∩ A| / |P_e|`; điểm `s_e = c_e + 0.25 · |S_e ∩ A| / |S_e|`.
   - Nếu `max_e c_e < 0.5` → frame **mơ hồ, không tính `L_we`** (không ép nhãn).
   - Ngược lại → nhãn mềm chia đều cho các biểu cảm có `s_e` bằng max (hoà thì chia đều, không theo thứ tự cột).
   - `L_we` là BCE như V1, trên nhãn mềm; trung bình trên các frame không bị loại.

   Xem trước trên nhãn gốc (130.814 frame, chỉ mô tả, không dùng để chọn gì): Neutral 51.1%, bị loại 17.0%, có nhãn 31.9%, trong đó 2.3% hoà (quy tắc V1: 57%). Phân bố phần có nhãn: Happy 14.4%, Angry 9.6%, Surprise 2.6%, Disgust 2.6%, Sad 1.8%, Fear 0.9%.
   - Ví dụ: AU1+2 → Surprise (V1: Fear do thứ tự cột); AU4+9 → Disgust (V1: Angry); chỉ AU25 → loại (V1: Fear); AU1+4 → Sad.
   - Hệ quả của nguồn, giữ nguyên và công bố: chỉ AU4 → Angry (AU4 cũng xuất hiện khi tập trung); chỉ AU9 → loại (độ phủ 1/3); AU15+17 → Disgust.
   - Phân tích độ nhạy (mô tả): nếu Disgust = 9+15 thì bị loại 15.7%, hoà 3.7%, chỉ AU9 và chỉ AU15 → Disgust.

### 9.4 SA-Con (chỉ ở `sacon`)

Ký hiệu: `s_i` subject của frame i, `J` Jaccard tập AU (8 AU), `z` embedding chiếu 128 chiều đã chuẩn hoá L2, `τ = 0.1`.

- **`L_global-SA`:** positive `w_ij = J(y_i, y_j) · 1[s_i ≠ s_j]`; anchor chỉ là frame có ít nhất một AU (frame Neutral vẫn làm key và negative); mẫu số có trọng số `1 + h` cho negative cùng subject với `J < 0.5`, `h = 1`.
- **`L_node-SA`:** momentum encoder (m = 0.999) cho backbone, `global_linear`, head AU, `proj_au`; mỗi AU một queue "bật" 1024 key và một queue "tắt" 4096 key (kèm subject). Anchor: mẫu có AU c bật trong batch. Positive: key bật của subject khác. Negative: key tắt, cùng subject thì trọng số `1 + h`. Trung bình đều trên các AU có anchor.
- **Bỏ `L_cross`.**
- **Hệ số (quy tắc C5):** trước bước train đầu tiên, chạy 200 batch fit lan truyền ngược **không cập nhật trọng số**, đo chuẩn gradient lên khối cuối của backbone cho `L_wa` và cho `L_global-SA + L_node-SA`. Đặt `α` sao cho trung vị `α · ‖∇contrastive‖ = 0.5 · ‖∇L_wa‖`, rồi giữ cố định cả run; ghi `α` vào `config`. Phép đo dùng **bộ sinh số ngẫu nhiên riêng**, để `base2` và `sacon` vẫn cùng thứ tự dữ liệu.
- Loss: `L = L_wa + 0.05 · L_we + ramp · α · (L_global-SA + L_node-SA)`.
- Phương án dự phòng đăng ký trước: nếu smoke cho thấy `sacon` chậm hơn `base2` quá 2 lần, thay queue + momentum encoder bằng prototype EMA theo AU (mỗi AU một prototype bật và một tắt).

### 9.5 Variant và số run (track R50)

| Variant | Nội dung | Run (a) | Refit (b) |
|---|---|---|---|
| `base2` | `L_wa` + `L_we` (nhãn giả mới) + sampler | 9 | 9 |
| `sacon` | `base2` + SA-Con | 9 | 9 |
| `base2_argmax` | `base2` với nhãn giả quy tắc V1 | 9 | — |
| `base2_noexpr` | `base2` bỏ `L_we` (γ = 0) | 9 | — |
| `iat` | `base2` + head subject tuyến tính + GRL, λ = 0.5 | 9 | — |

Tổng (chốt 30/11): **45 run (a)** (5 variant × 3 fold × seed 0/1/2) + 18 refit ngắn cho `base2` và `sacon`. Ước lượng: `base2` khoảng 1 giờ/run trên máy 5090, `sacon` chậm hơn 30–40%; trên L4 chậm khoảng 2.5 lần. Chạy song song hai máy (khoảng 1.4 run/giờ) thì 45 run mất khoảng 32–38 giờ máy, chưa kể refit.

Cặp `base2`/`sacon` (và mọi variant cùng fold/seed) phải **cùng hash khởi tạo**: các module chỉ có ở `sacon` (momentum encoder, queue) tạo sau khi tính hash, bằng cách chép từ mô hình đã khởi tạo, không rút thêm số ngẫu nhiên.

### 9.6 Tiêu chí

- **P1 (`sacon − base2`):** như §6: mean Δ > 0 qua seed, CI (bootstrap subject trong từng fold, 2000 lần) không chứa 0 ở ít nhất 2/3 seed, và Δ > 0 ở cả 3 seed (`contrast_ci.contrast_verdict`). 3 seed (D2, chốt 30/11).
- **P2 (`R0 − C0` trên `sacon`):** quy tắc cũ của Tầng 2 (§6).
- **S1–S4:** báo Δ từng seed, mean ± SD, CI; không gọi là ĐẠT/TRƯỢT.
- Luôn báo kèm "không ĐẠT không chứng minh vô ích" (§6: hiệu ứng +1 điểm chỉ phát hiện được 16–22% số lần).

### 9.7 Chẩn đoán đi kèm (không cần test)

Chạy `Contrastive_V1/diagnostics/` (cell N) cho mọi run V2, chỉ trên fit/val: probe danh tính (đặc trưng đóng băng, fit chia 70/30 theo thời gian), độ phân tán ngưỡng tối ưu giữa 3 subject val, AUC theo AU, chuẩn gradient từng số hạng, `node_eligible_batch_fraction`. Câu hỏi đăng ký: `sacon` có **giảm độ chính xác probe danh tính** và **độ phân tán ngưỡng** so với `base2` không. Báo mô tả, không phán quyết.

### 9.8 Cài đặt và kiểm trước khi train

- Code ở `Contrastive_V2/`, import V1, **không sửa file nào của V1**; khoá V2 riêng (hash code V2, thư viện, manifest, tham số §9.3–9.5).
- Manifest V2 (`MyDrive/Sym/splits_v2_v2/`): giữ nguyên frame và nhãn 8 AU của `splits_v2`, thêm subject id và nhãn AU5/15/17/20 cho frame **fit** (sinh một lần từ `ActionUnit_Labels`, có hash trong khoá V2). Không thêm nhãn nào cho val hay test.
- Runner: mở rộng `pc/train_18_run.py` (hoặc bản V2 riêng) để Colab và máy 5090 train xen kẽ như V1; kết quả ở `MyDrive/Sym/runs_v2/`.
- Test bắt buộc: quy tắc nhãn giả (đúng các ví dụ ở §9.3), sampler P×K (đủ 4 subject × 8 frame, số batch mỗi epoch), `L_global-SA` không có positive cùng subject, queue `L_node-SA`, quy tắc C5 không đổi RNG train, cặp khởi tạo bằng nhau giữa mọi variant.
- Smoke trên máy 5090 cho `base2` và `sacon` (1 epoch, fold 2 seed 0): thời gian, VRAM, `α`, cặp khởi tạo. Không đọc kết quả smoke để chỉnh tham số (trừ phương án dự phòng ở §9.4).

### 9.9 Quyết định chủ dự án cần chốt

| | Câu hỏi | Quyết định |
|---|---|---|
| D1 | Có chạy `iat` (+9 run) không? | **Có** (chốt 30/11) |
| D2 | Cặp chính `base2`/`sacon` dùng 3 hay 5 seed? | **3 seed** (chốt 30/11), giữ quy tắc đã mô phỏng |
| D3 | Frame trong mỗi subject lấy đều hay nghịch tần suất AU? | **Lấy đều** (chốt 30/11): `L_wa` đã cân theo tần suất |
| D4 | Track backbone khuôn mặt (FMAE ViT-B)? | **Không đăng ký lần này** (chốt 30/11). Nếu làm sau khi mở test thì phải công bố là thiết kế sau khi đã thấy test |
| D5 | Bảng nguyên mẫu ở §9.3 | **Xong 30/11:** dựng từ EMFACS/FACSAID (chính) và Du et al. 2014 Table 1 (phụ) theo quy tắc cố định. Chưa có FACS Investigator's Guide bản gốc và supplementary của SymGraphAU; nguồn lệch nhau ở Disgust được ghi kèm phân tích độ nhạy |
| D6 | Giữ cả hai ablation `base2_argmax` và `base2_noexpr`? | Giữ cả hai (theo đề xuất; đổi được trước khi khoá) |

### 9.10 Không thuộc lần đăng ký này

Track backbone khuôn mặt (D4), positive hai view (C3), contrastive AU–văn bản, chế độ ít nhãn, sửa `L_wa` (MDWA), đổi head sang attention pooling. Làm sau thì phải đăng ký riêng và công bố là được thiết kế sau lần mở test.
