# Contrastive_V2 — code của thiết kế V2 đã đăng ký

Thiết kế: [De_cuong_nghien_cuu.md](../De_cuong_nghien_cuu.md) §9, **khoá ngày 30/11/2026**. Code ở đây cài đúng bản đăng ký đó; mọi chỗ bản đăng ký không nói rõ được ghi ở mục "Chi tiết cài đặt" bên dưới.

V2 import V1 (`Contrastive_V1/`) nhưng **không sửa file nào của V1**, nên khoá và resume của 18 run V1 không đổi. Code V2 viết được trong lúc V1 còn train; chỉ train V2 sau khi đủ 18 run V1.

## File

| File | Nội dung |
|---|---|
| `v2_common.py` | đường dẫn, thứ tự biểu cảm, 4 AU thêm, hash nguồn cho khoá V2 (file V2 + toàn bộ phần V1 đã hash) |
| `v2_data.py` | manifest V2 (`splits_v2_v2`), dataset fit có subject và 4 AU thêm, sampler P×K theo subject |
| `v2_pseudo.py` | bảng nguyên mẫu (EMFACS + Du et al. 2014), nhãn giả V2, quy tắc V1 cho `base2_argmax`, BCE có mask |
| `v2_losses.py` | `GlobalSALoss`, `NodeSALoss` + `PerAUQueues` + `MomentumKeyEncoder`, quy tắc C5, `SubjectHead` (IAT) |
| `train_v2.py` | train 5 variant: `base2`, `sacon`, `base2_argmax`, `base2_noexpr`, `iat` |
| `tests/test_v2.py` | 29 test, gồm train thật trên CPU và evaluate bằng lệnh của V1 |
| `tests/test_v2_runner.py` | 11 test cho runner V2: khoá, manifest, hàng đợi, quy tắc cặp, bàn giao chung thư mục với V1, bat, notebook |
| `v2lock/` | khoá V2 (không bị hash) và `v2lock/ci.py` (CI trên test) |
| `refit_v2/` | dòng (b) của `base2` và `sacon` |
| `tests/test_v2_refit_ci.py` | 7 test: manifest refit, lệnh refit, refit thật trên CPU, zip refit chờ run (a), CI V2 |

Chạy test (cùng môi trường test của V1), từ `Contrastive_V1/`:

```
.venv-tests/Scripts/python -m pytest tests ../Contrastive_V2/tests
```

## Lệnh

Sinh manifest V2 một lần (cần `ActionUnit_Labels` gốc; chỉ gắn nhãn AU5/15/17/20 cho frame fit, kiểm chéo 8 AU với list):

```
python Contrastive_V2/v2_data.py --base-dir <Sym>/splits_v2 --data-root <DISFA> --labels <DISFA>/ActionUnit_Labels --output <Sym>/splits_v2_v2
```

Train một run (cwd nào cũng được; script tự chuyển về `Contrastive_V1/` để nạp trọng số ImageNet):

```
python Contrastive_V2/train_v2.py train --variant sacon --seed 0 --data-root <DATA> --manifest <Sym>/splits_v2/fold2.json --manifest-v2 <Sym>/splits_v2_v2/fold2.json --output <Sym>/runs_v2/sacon/fold2/seed0 --workers 4
```

Evaluate và Tầng 2 dùng nguyên công cụ của V1: `train_contrastive.py evaluate` và `stage2_decoder.run_all --runs <Sym>/runs_v2 --variants base2 sacon ...`. Config V2 giữ `manifest_hash` của manifest gốc, nên các kiểm tra của V1 vẫn đúng.

## Chi tiết cài đặt (bản đăng ký không nói rõ)

- **Cặp khởi tạo:** tạo detector giống hệt V1 (`seed_all(seed)` rồi `MEFARGStage1(..., use_contrastive=True)`), nên mọi variant V2 và V1 cùng seed, cùng máy có cùng hash. Head subject tạo trong `fork_rng`; momentum encoder là `deepcopy`; queue là tensor 0: không module nào rút số từ RNG train. Mỗi epoch vẫn `seed_all(seed·10000 + epoch + 1000)` như V1.
- **Thứ tự dữ liệu:** sampler P×K chỉ phụ thuộc `seed·10000 + epoch`, nên mọi variant cùng fold/seed thấy cùng batch.
- **C5:** 200 batch lấy bằng sampler riêng (`seed·10000 + 777777`); gradient đo trên `backbone.layer4`; α = 0.5 × trung vị(‖∇L_wa‖ / ‖∇(L_global-SA + L_node-SA)‖), với queue rỗng. Trước khi đo, chép trạng thái mô hình (kể cả BN), momentum encoder và RNG; đo xong trả lại y nguyên. `α` ghi vào `config.json`; khi resume, lấy `α` từ checkpoint, không đo lại.
- **Momentum encoder:** bản sao cả mô hình, cập nhật θ_k ← 0.999·θ_k + 0.001·θ_q sau mỗi bước; chạy ở chế độ train (BN dùng thống kê batch, cập nhật running stats của chính nó).
- **Queue:** mỗi AU một vòng bật 1024 và một vòng tắt 4096; ghi bằng cắt lát (tất định trên GPU), sau mỗi bước, bằng key của momentum encoder. Lưu trong `last.pt`.
- **`L_node-SA`:** key bật cùng subject (kể cả chính anchor) không là positive, không là negative. AU không có anchor có positive thì bỏ qua.
- **IAT:** head tuyến tính trên `V_a.mean(1)` (256 chiều, như probe danh tính), cross-entropy trên subject fit, lớp đảo gradient λ = 0.5, hệ số 1, không ramp; học cùng lr với mô hình.
- **`L_we`:** BCE của V1 trên nhãn mềm, trung bình trên frame không bị loại; `base2_argmax` cho đúng giá trị `ExpressionBCELoss` của V1.
- **Optimizer:** một nhóm tham số (V1 dùng hai nhóm cùng lr, tương đương).

## Runner và cell (xong 1/12)

- Khoá V2: `v2lock/` (ngoài danh sách file bị hash): cấu hình, hash code V2 + V1, hash `splits_v2` và 3 manifest V2 (tái tạo ở local từ list + nhãn gốc, kiểm chéo 8 AU từng frame fit). Test `test_v2_lock_matches_code` đỏ nghĩa là code đã đổi.
- Runner: `pc/train_v2_run.py` (dùng chung phần bàn giao với runner V1 qua `proto`). Tự dừng nếu chưa đủ 18 run V1.
- Colab: cell I2, V, M2 trong `COLAB_CELLS.md`, notebook `notebooks/Train_V2_Colab.ipynb`. Máy 5090: `pc/windows/train_v2.bat`, `ban_giao_v2.bat`, `theo_doi_v2.bat`.

## Refit V2 và CI V2 (xong 1/12)

- **Refit (dòng b):** `refit_v2/run.py` (ngoài file bị hash). `base2` và `sacon` train lại trên đủ 18 subject, dừng sau epoch E mà run (a) chọn, model `last.pt`. Manifest gộp dùng đúng `refit.run.derive` của V1; manifest V2 refit thêm nhãn 4 AU cho cả frame val cũ. Hash của cả hai nằm trong khoá V2 (tái tạo ở local 1/12). Runner: `train_v2_run.py refit` (cell V với `REFIT = True`, `train_v2.bat` chạy sau train). Zip `v2refit_*` chỉ được nhận khi run (a) tương ứng đã có và E trùng.
- **CI:** `python -m v2lock.ci --runs <Sym>/runs_v2 --check-only | --output <Sym>/contrast_ci_v2/summary.json [--runs-v1 <Sym>/runs_aug1]`. P1 `sacon − base2` có phán quyết (cùng quy tắc và hàm bootstrap với V1); S1–S3 chỉ báo Δ và CI; S4 so với `full` của V1 chỉ mô tả. Không đọc test khi chưa đủ 45 run đúng khoá và đủ 45 bộ dự đoán test.

## Tầng 2 chỉ val và mở test (xong 1/12, chung với V1)

- **Cell L2:** evaluate val + Tầng 2 chỉ val cho 5 variant V2 → `MyDrive/Sym/stage2_v2_v2/`. Lệnh evaluate là của V1 (`train_contrastive.py evaluate`), vì checkpoint V2 cùng cấu trúc detector và `manifest_hash` là của `splits_v2`.
- **Cell T** (`Contrastive_V1/stage2_decoder/open_test.py`, notebook `notebooks/Mo_test.ipynb`): lần mở test duy nhất cho V1 + V2. `OPEN_TEST = False` chỉ kiểm điều kiện; `True` thì ghi `TEST_OPENED.json`, chạy dòng (a) (`run_all` có test), hai CI (`contrast_ci`, `v2lock.ci`), dòng (b) và báo cáo `reports/test_opening.json`.
- **Dòng (b):** `Contrastive_V1/refit/test_eval.py` evaluate test `last.pt` (kiểm dừng đúng E, manifest refit đúng bản đã train); `Contrastive_V1/stage2_decoder/decode_fixed.py` decode với λ, ngưỡng C1 và bảng luật lấy nguyên từ `decode_summary.json` của run (a) cùng variant/fold/seed. Manifest refit V1 và V2 là cùng một file (`<DATA>/refit_v2/manifests`, cell T sinh lại bằng `train_v2_run.py manifest`).
