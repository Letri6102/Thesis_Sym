# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Thesis_Sym — quy tắc làm việc

Luận văn: nhận diện AU trên DISFA. Tầng 1 là detector contrastive, Tầng 2 là luật rút từ dữ liệu cộng giải mã MAP chính xác.
Kế hoạch nghiên cứu và trạng thái hiện tại nằm ở [De_cuong_nghien_cuu.md](De_cuong_nghien_cuu.md). Đọc file đó trước khi đề xuất thí nghiệm.
Baseline SymGraphAU, các số cần vượt và các hướng cải tiến đã đề xuất nằm ở [CONTEXT.md](CONTEXT.md).
Mốc chính trên DISFA:
- ResNet-50: **63.0** (62.94). Paper: JFL 62.1, Baseline 61.2.
- Swin-B: **64.5**.

Mỗi backbone phải so với số của chính backbone đó.

## 1. Quy tắc bắt buộc (quyết định của chủ dự án, 20/11/2026)

- **Không train, evaluate hay chạy Tầng 2 ở máy local.** Mọi thứ đụng tới dataset hoặc GPU đều chạy trên **Google Colab** qua notebook.
  - **Ngoại lệ (chủ dự án mở 23/11):** được **train** run của bộ 18 run trên máy GPU riêng (RTX 5090, remote), chỉ bằng `pc/train_18_run.py` (hướng dẫn `pc/README.md`), cùng khoá. Kết quả nhập vào Drive bằng cell I. Evaluate, Tầng 2 và mở test vẫn chỉ trên Colab. Máy dev hiện tại (RTX 5060 Ti) không phải máy train.
  - Máy 5090 chỉ được dùng thư mục `D:\LVTS_TriLe`, truy cập qua UltraViewer, không đăng nhập Drive. Gói chép sang dựng bằng `pc/make_bundle.py`, ảnh lấy từ `img/` ở máy cá nhân. **Chỉ train khi cell J báo `KHỚP 27/27`** (SHA-256 tar so với `DISFA_img` trên Drive; số ghi ở `pc/bundle_tar_sha256.json`).
  - **Xen kẽ Colab ↔ 5090 (chủ dự án đổi 26/11):** Colab cũng train bộ 18 run, bằng chính `pc/train_18_run.py` (cell G2, `notebooks/Train_Colab.ipynb`, `--out MyDrive/Sym`). Hai nơi bàn giao cho nhau cả run dở: Colab → 5090 bằng cell M (`MyDrive/Sym/handoff/` → `D:\LVTS_TriLe\nhan`, file bat tự nhận trước khi train); 5090 → Colab bằng `pc/windows/ban_giao.bat` (`pc_runs\upload` → `MyDrive/Sym/upload/`, cell I). Quy tắc ở §6.
  - **Không sửa file `.bat` đang chạy trên máy remote** (ví dụ `train_data_co_san.bat` khi đang train): cmd đọc `.bat` từng đoạn trong lúc chạy, nên `git pull` đổi file đó giữa chừng làm cửa sổ chạy sai lệnh. Thêm file mới hoặc sửa `.py` thì pull được; tiến trình Python đang chạy không đổi, bước sau mới dùng code mới.
  - Cách đang dùng (23/11): máy 5090 có sẵn dữ liệu ở `D:\KLTN_Khang\DISFA_Data` (thư mục của người khác, **chỉ đọc**). `pc/windows/train_data_co_san.bat` → `from-folder`: kiểm list (`pc/data_reference.json`), tạo lại `splits_v2` (trùng byte), chép ảnh vào `D:\LVTS_TriLe\DISFA` và kiểm SHA-256 từng subject; lệch là dừng.
- **Mọi code đều phải commit và push lên GitHub** (`Letri6102/Thesis_Sym`, nhánh `main`). Notebook Colab lấy code từ git, **không** đọc code từ Drive.
- **Dataset và kết quả chạy vẫn nằm trên Google Drive** (`MyDrive/Sym`) như cũ. Không đưa data, trọng số hay kết quả lên git.
- Ở local chỉ được: sửa code, chạy unit test nhẹ (`Contrastive_V1/.venv-tests`, `pytest tests`), đọc log và kết quả đã kéo từ Drive về để phân tích.
- Thư mục `img/` và `ActionUnit_Labels/` ở local chỉ là bản sao để tra cứu, không dùng để train.

## 2. Luồng làm việc

1. Sửa code ở local, chạy `pytest` nếu sửa Tầng 1. Từ `Contrastive_V1/`: `.venv-tests/Scripts/python -m pytest tests ../Contrastive_V2/tests` (V2 có 29 test, gồm train thật trên CPU).
   - Một file / một test: `.venv-tests/Scripts/python -m pytest tests/test_stage2.py -q`, hoặc `... tests/test_stage2.py::test_verdict_rule`. Bash trên Windows cần `PYTHONUTF8=1` vì docstring và output tiếng Việt.
2. `git commit` rồi `git push origin main`.
3. Trên Colab, chạy cell **Setup** (mục 5). Cell này clone repo, hoặc `fetch` + `reset --hard` về `origin/main`.
4. Chạy các cell train/evaluate/Tầng 2. Mọi đầu ra ghi vào `MyDrive/Sym/...`.
5. Khi cần phân tích ở local, kéo log và kết quả về bằng cell nén zip: bỏ `img`, `ActionUnit_Labels`, `source/`, các file `.pt`/`.pth`/`.npz`. Giải nén đè vào thư mục repo; `.gitignore` đã chặn để chúng không lọt vào git.

**Không sửa code trực tiếp trong `/content/Thesis_Sym`:** lần chạy cell Setup sau sẽ xoá hết.

**Claude được phép tự commit và push lên `main`** mỗi khi một thay đổi cần có trên Colab, không phải hỏi trước (chủ dự án cho phép ngày 20/11). Vẫn phải chạy `pytest` trước khi push, không force-push, và cảnh báo trước nếu thay đổi chạm vào file bị hash (mục 3).

## 3. Ràng buộc resume — dễ làm hỏng run

`train_contrastive.py` lưu vào `config` của mỗi run:
- hash SHA-256 của **mọi** `Contrastive_V1/*.py` ở cấp gốc, `model/*.py`, `config/*.yaml`, `matrixMAE/M_AE_DISFA.npy` và `EXPERIMENT_PROTOCOL.md`;
- phiên bản `torch`, `torchvision`, `numpy`, `timm`, `pillow`;
- cùng các tham số `batch_size`, `workers`, ...

`--resume` sẽ từ chối nếu bất kỳ thứ nào ở trên khác đi. Hệ quả:

- **Không push thay đổi vào các file bị hash khi còn run đang chạy dở**, kể cả sửa một dấu cách. Muốn sửa thì để run xong, hoặc chấp nhận train lại từ đầu vào thư mục mới.
- File nằm ngoài danh sách trên (ví dụ `stage2_decoder/`, `remote_stage2/`, notebook, `.md` ở gốc repo) thì sửa thoải mái.
- `.gitattributes` đặt `* -text` có chủ đích: git không tự đổi line ending, nên byte của code clone về trùng với byte lúc commit (code hiện dùng LF, giống bản trên Drive). **Không bật `core.autocrlf`** và không thêm quy tắc `eol=` khi còn run dở cần resume.
- `torch` không được pin trong `requirements-colab.txt`. Cell Setup in phiên bản torch ra; nếu Colab tự nâng torch giữa hai phiên thì run dở sẽ không resume được.

## 4. Cấu trúc

**Google Drive `MyDrive/Sym`** (nguồn chuẩn cho data và kết quả):

```text
DISFA/img/SNxxx/N.png        130.814 frame, ảnh 224×224 đã crop
DISFA/list/                  DISFA_{train,test}_{img_path,label,weight}_fold{1,2,3}.txt
DISFA/ActionUnit_Labels/     nhãn gốc
DISFA_img/                   SNxxx.tar (27 tar ảnh theo subject) + SNxxx.json (dấu đã xong) + DONE.json — cell A tạo, Setup giải nén vào /content
splits/fold{1,2,3}.json      manifest CŨ (seed 2026, 3 subject val) — chỉ cho runs_retry1, không sửa
splits_v2/fold{1,2,3}.json   manifest MỚI: như cũ + mỗi AU >= 100 frame dương trong val (chỉ fold 1 đổi)
runs_retry1/                 9 run cũ, KHÔNG augmentation, ĐÓNG BĂNG — chỉ đọc, không ghi thêm
runs_aug1/                   run mới với strong_train_aug
runs_aug2/                   B2: aug + EMA + val dày + LR backbone, chỉ fold 2 seed 0 — thử nghiệm, không thuộc 18 run
stage2_aug2/                 cell D2: Tầng 2 chỉ val trên runs_aug2
runs_refit1/                 dòng (b) refit: <variant>/fold{k}/seed{s}/ (last.pt = model, refit.json = E và nguồn) + manifests/
runs_swin_probe/             dò Swin-B (đang rỗng)
stage2_v2/                   Tầng 2 chuẩn (stage2_decoder): rules/fold{k}/, results/<variant>/fold{k}/seed{s}/, summary.json
contrast_ci/summary.json     CI full − baseline trên test (stage2_decoder/contrast_ci.py) — chỉ tạo một lần, khi mở test
runs_v2/, runs_refit_v2/     V2 (đề cương §9): 45 run (a) + 18 refit base2/sacon; splits_v2_v2/ = manifest V2 (bản tra)
stage2_v2_v2/                Tầng 2 của V2 (cell L2 chỉ val; cell T thêm test); results_refit/ + summary_refit.json = dòng (b) (cả V1 ở stage2_v2/)
contrast_ci_v2/summary.json  CI V2 (v2lock/ci.py): P1 sacon − base2 + ablation — chỉ tạo một lần, khi mở test
TEST_OPENED.json             dấu lần mở test duy nhất (cell T ghi một lần); reports/test_opening.json = bảng cuối
stage2_out/                  Tầng 2 bản notebook 13/11 trên detector cũ — chỉ là thăm dò
stage2_smoke_retry1/         cell E: chạy thử stage2_decoder trên runs_retry1 + splits cũ, CHỈ VAL — kiểm module, không báo cáo
diagnostics/                 cell N: <variant>/fold{k}/seed{s}/{calibration,identity_probe,grad_norms}.json + summary.json — CHỈ fit/val, mô tả
upload/                      zip run train trên máy riêng chờ cell I nhập; đã xử lý → upload/done|duplicate|rejected/
failed_runs/, logs/, reports/
Contrastive_V1/checkpoints/resnet50-19c8e357.pth   trọng số ImageNet
```

**Repo GitHub** (chỉ có code và tài liệu):

```text
Contrastive_V1/              Tầng 1 (train_contrastive.py là entry point) + stage2_decoder/ (Tầng 2 chuẩn, test: tests/test_stage2.py)
Contrastive_V2/              thiết kế V2 đã đăng ký (đề cương §9): import V1, không sửa V1; README.md ghi chi tiết cài đặt và việc còn thiếu (runner, cell, refit, CI)
Contrastive_V1/refit/        dòng (b) refit: gọi train_contrastive đã khoá với manifest gộp fit + val (test: tests/test_refit.py)
Contrastive_V1/diagnostics/  chẩn đoán CHỈ fit/val (cell N): AUC + ngưỡng theo subject val, probe danh tính, chuẩn gradient (test: tests/test_diagnostics.py)
Huong_SOTA_Contrastive.md    nhận xét pipeline + đề xuất Contrastive V2 (SA-Con), 28/11
Contrastive_V1/remote_stage2/ script cho máy remote (runs_retry1, splits cũ) — LỖI THỜI, trái quy tắc chỉ chạy Colab
MultiviewSymAU-master/       bản cài đặt lại SymGraphAU (Stage 2/3 cũ) để đối chiếu
Tang2_Decoder.ipynb          Tầng 2 bản notebook 13/11 — LỖI THỜI, lệch đề cương; dùng stage2_decoder
De_cuong_nghien_cuu.md       đề cương bản 2
notebooks/                   Train_Colab.ipynb (Setup + I nhận + G2 train + M bàn giao), Train_V2_Colab.ipynb (V2: Setup + I2 + V + L2 + M2), Mo_test.ipynb (Setup + T: mở test một lần), Tong_hop_val.ipynb (Setup + I + L: tổng hợp chỉ val), Nhap_run_PC.ipynb (Setup + I), Bao_cao_log.ipynb (cell F), Tien_do.ipynb (cell P: tiến độ, chạy song song với G2), Train_Colab_nick_phu.ipynb (nick Google phụ: Setup + N2 + S + I + G2 trong MyDrive/Sym riêng) — bản đang dùng; Train_18_run.ipynb (cell G, K) không dùng nữa
pc/                          runner chung cho máy 5090 và Colab: setup_env.py, train_18_run.py (prepare/from-folder/check/smoke/train/refit/status/progress/send/receive), train_v2_run.py (V2: manifest/check/smoke/train/progress/send/receive), make_bundle.py + windows/*.bat (train_data_co_san.bat = nhận + train + refit; ban_giao.bat = bàn giao cho Colab; theo_doi.bat = % và giờ xong dự kiến; train_v2.bat, ban_giao_v2.bat, theo_doi_v2.bat cho V2), README.md
CONTEXT.md                   baseline SymGraphAU (paper), số cần vượt, đối chiếu pipeline, hướng cải tiến
```

**Luồng dữ liệu giữa các module** (phải đọc nhiều file mới thấy):

- `experiment_data.py`: nguồn duy nhất cho manifest chia subject (fit / inner val / test), `AU_NAMES`, `MATRIX_PATH` (`matrixMAE/M_AE_DISFA.npy`) và loader. Mọi tầng sau đều đọc manifest qua đây, không tự chia lại.
- `train_contrastive.py` (Tầng 1): `VARIANTS` cố định trọng số 3 loss contrastive (`global`/`node`/`cross`, ở `model/contrastive.py`) trên model `model/SymStage1.py::MEFARGStage1`; loss phân loại ở `utils.py`. Mỗi run ghi `config` (hash nguồn qua `source_files()`, phiên bản thư viện), `history.json`, checkpoint. Đổi `VARIANTS` cũng là đổi hash.
- `stage2_decoder/` (Tầng 2, chỉ numpy): `build_rules.py` rút luật AU–AU từ nhãn **fit** (bootstrap theo subject) → `decode.py` giải mã MAP cho một run Tầng 1 → `run_all.py` chạy cho mọi run → `summarize.py`/`val_overview.py`/`contrast_ci.py`. Mọi lần đọc test đi qua `open_test.py` (cell T), kể cả `refit/test_eval.py`.
- `refit/` dùng lại `train_contrastive` đã khoá với manifest gộp fit + val; `decode_fixed.py` áp λ/ngưỡng/bảng luật của run (a) cho refit.
- `pc/train_18_run.py` / `pc/train_v2_run.py`: runner chung Colab + 5090, bọc các script trên và tự kiểm khoá trước khi train. `Contrastive_V2/` import V1 (`v2_common.py`), `train_v2.py` tự `chdir` về `Contrastive_V1`.

`Contrastive_V1/COLAB_PRO.md` và `Contrastive_V1/notebooks/Colab_Contrastive_V1.ipynb` đã **lỗi thời**: hai file này giả định code nằm ở `MyDrive/SymAU` trên Drive. Dùng mục 5 thay thế.

## 5. Cell Colab chuẩn → [COLAB_CELLS.md](COLAB_CELLS.md)

Mọi cell Colab (Setup, đóng gói ảnh, pilot, kiểm kết quả, kéo log về) nằm trong `COLAB_CELLS.md`. Khi đưa cell mới cho chủ dự án, cập nhật luôn file đó.

Quy tắc cho mọi cell:
- Token chỉ đọc qua `userdata.get('GH_TOKEN')`, không bao giờ in ra. Hàm `git()` **không** dùng `check=True`, vì `CalledProcessError` in nguyên lệnh, kể cả header chứa token (đã từng lộ token một lần ngày 20/11, phải thu hồi). Nếu output nào hiện `Authorization: Basic ...`, thu hồi token ngay.
- Colab **không hiện** stdout của tiến trình con (`subprocess.run` không capture). Muốn thấy tiến trình thì dùng `Popen` và đọc từng dòng, đồng thời ghi log vào `MyDrive/Sym/logs/`.
- Train chỉ chạy khi `DATA` nằm trong `/content` (Setup đã giải nén `DISFA_img/`). Đọc ảnh thẳng từ Drive đã làm 10/26 lần train bị dừng.
- Mọi lần đọc/chép file trên Drive trong vòng lặp dài phải có timeout và chạy lại được (resume). Ngày 21/11, cell A bản một file đứng ở 40.000/130.814 ảnh suốt hơn 12 giờ mà không báo lỗi: một lần đọc Drive bị treo, không có timeout nên chờ mãi.
- `EPOCHS`, `BATCH`, `WORKERS` của một run phải giữ nguyên qua các lần resume.

## 6. Quyết định giao thức đã chốt

- Thứ tự 8 AU: `1, 2, 4, 6, 9, 12, 25, 26`; intensity ≥ 2 là dương. Chia 3 fold theo subject, mỗi fold 3 subject làm val bên trong.
- **3 fold ngoài là fold GỐC** (kiểm 23/11): test fold 1 = part3, fold 2 = part2, fold 3 = part1 của code gốc `Contrastive_V1/tool/DISFA_image_label_process.py` (ME-GraphAU, cùng cách chia paper dùng). Ta chỉ tự chia **inner val** (3 subject lấy từ 18 subject train của mỗi fold) để chọn checkpoint mà không nhìn test; tập test không đổi. Train trên đủ 18 subject như paper là dòng (b) refit.
  - **Đối chiếu với data gốc (23/11):** 12 list sinh lại từ nhãn gốc `ActionUnit_Labels` (bản `C:\CODE\DataSym`, cùng cấu trúc thư mục của Khang trên máy 5090) bằng đúng logic script gốc trùng **từng byte** với list đang dùng; 45.479/45.479 ảnh có trong `DataSym\img` trùng từng byte với ảnh đang dùng. Data gốc không có file list/fold: fold là do script gốc sinh ra.
- Inner val (20/11): `splits_v2`, sinh bằng `experiment_data.py --split-seed 2026 --val-subjects 3 --min-val-positive 100`. Fold 2/3 trùng bản cũ, fold 1 rút lại, vì val cũ có AU2 = 4 frame và AU1 = 73 frame, tất cả từ một subject. Val fold 1 mới là SN002, SN016, SN032. **Chủ dự án đã chọn giữ `splits_v2`** dù fit fold 1 mất khoảng 45% số frame AU1/AU2/AU26 (AU2 còn 1098); đã cân nhắc mức trần "val ≤ 1/3" và không chọn. Không tự sinh lại split.
- Bỏ variant `current` (12/11). Các variant chính: `baseline` và `full`.
- Mọi lựa chọn (checkpoint, ngưỡng, λ, luật) **chỉ** dựa trên inner val. Outer test chỉ mở **một lần**, sau khi đã chốt thiết kế.
  - **Chủ dự án chốt 30/11: V1 → V2 → mở test một lần.** Train nốt 18 run V1 (khoá hiện tại). Thiết kế V2 = contrastive nhận biết subject (SA-Con, `Huong_SOTA_Contrastive.md` §5) + nhãn biểu cảm giả xử lý mơ hồ (CONTEXT.md §3b, §6 mục 8–9); Tầng 2 giữ nguyên. Thiết kế V2 phải đăng ký vào đề cương trước khi train V2. Test chỉ mở một lần cho mọi so sánh đã đăng ký của V1 và V2; **không mở test cho riêng V1**.
  - Code V2 ở `Contrastive_V2/` (import V1, không sửa V1, nên hash và resume của run V1 không đổi): viết được trong lúc V1 còn chạy; train V2 chỉ sau khi đủ 18 run V1.
  - **Code lõi V2 xong 30/11** (manifest V2, sampler, nhãn giả, SA-Con, C5, IAT, `train_v2.py`; 29 test). **Runner + cell V2 xong 1/12:** `pc/train_v2_run.py` (khoá V2 ở `Contrastive_V2/v2lock/`, gồm hash 3 manifest V2 tái tạo ở local), cell I2/V/M2 và `notebooks/Train_V2_Colab.ipynb`, bat `train_v2.bat`/`ban_giao_v2.bat`/`theo_doi_v2.bat`. Runner V2 **tự dừng nếu chưa đủ 18 run V1** (`--before-v1` chỉ khi chủ dự án cho phép). Zip V2 (`v2_*`, `partial_v2_*`, `v2stubs_*`) dùng chung thư mục với V1, mỗi runner bỏ qua zip của bộ kia. **Refit V2 + CI V2 xong 1/12** (`refit_v2/`, `v2lock/ci.py`; hash manifest refit trong khoá V2). **Cell mở test + Tầng 2 λ cố định cho refit xong 1/12** (chung V1 + V2): `stage2_decoder/open_test.py` (cell T, `notebooks/Mo_test.ipynb`; mặc định chỉ kiểm, `OPEN_TEST = True` mới mở), `refit/test_eval.py` (evaluate test `last.pt`), `stage2_decoder/decode_fixed.py` (λ, ngưỡng C1 và bảng luật lấy nguyên từ Tầng 2 của run (a)); cell L2 = Tầng 2 chỉ val cho 5 variant V2. Không còn code nào thiếu trước khi mở test; còn lại là train và chạy.
- Test đã bị mở trên detector cũ (29/10 cho Tầng 1, 13/11 cho Tầng 2). Các số đó chỉ là **thăm dò**; không so trực tiếp với run mới.
- Cả 9 run trong `runs_retry1` chạy **không augmentation** (hash khớp `experiment_data.py.bak_20261113_1402`). `strong_train_aug` có trong `experiment_data.py` từ 13/11; mọi run mới ghi vào `runs_aug1`.
- Tầng 2: nhánh chính là **R0** (luật dữ liệu, bias 0, λ chọn trên val); so sánh chính là `R0 − C0`. Bỏ R\* (20/11). C1/R1 (ngưỡng chỉnh trên 3 subject val) chỉ là nhánh phụ. `R_FACS` (5 luật viết tay) trả lời Q2a. Giai đoạn thiết kế chạy `--val-only`.
- **KHOÁ cấu hình Tầng 1 (chủ dự án chốt 22/11):** đúng cấu hình pilot `runs_aug1`.
  - ResNet-50, aug mạnh, lr 1e-4, wd 5e-4, 20 epoch, batch 32, workers 4; không EMA, val 1 lần/epoch, LR backbone ×1.
  - Chỉ `baseline` và `full`; 3 fold × seed 0/1/2 = 18 run, train bằng `pc/train_18_run.py` trên máy 5090 (từ 23/11; trước đó cell G). Cả hai tự kiểm khoá code, manifest, thư viện.
  - **Không sửa hay push file bị hash, không tune, không thêm variant cho tới khi đủ 18 run.**
  - **Phân công (chủ dự án đổi 26/11, thay quyết định 23/11 "cả 18 run trên một máy"): Colab (L4) và máy 5090 train xen kẽ, bàn giao cả run dở.**
    - Drive (`MyDrive/Sym/runs_aug1`, `runs_refit1`) là bản chính. Mỗi lúc chỉ một nơi train một run: nơi gửi đánh dấu `HANDED_OFF.json` và không train tiếp run đó (trừ `--reclaim`, khi chắc chắn nơi kia chưa train tiếp).
    - Bản nhận chỉ thay bản đang có khi là phần nối tiếp (lịch sử epoch cũ là phần đầu của lịch sử mới, cùng hash khởi tạo). Lệch nhánh thì không tự chọn: zip vào `rejected/`, gửi Claude. Bản bị thay cất vào `failed_runs/`.
    - **Quy tắc cặp:** run mới chỉ được tạo khi run cùng cặp (nếu đã có) có cùng hash khởi tạo với máy đang chạy; runner tính thử hash của máy trước khi tạo. Run dở thì resume được ở bất kỳ máy nào cùng khoá (khoá không chứa đường dẫn hay GPU).
    - Run xong ở máy kia nằm ở máy 5090 dưới dạng bản tóm tắt `DONE_ELSEWHERE.json` (không có trọng số): đủ để bỏ qua và để refit biết E.
    - Máy train từng đoạn epoch ghi ở `machines.json` trong run; người tạo run ghi ở `environment.json`.
    - Run Colab làm trước 23/11 (gồm 2 run pilot) vẫn ở `runs_aug1_colab/`, không thuộc 18 run. Cặp fold 1–2 seed 0 của 5090 là bản chính thức.
  - Hash khởi tạo trên máy 5090 (smoke 23/11: `a0b67247…`) khác pilot Colab (`a6121dc9…`) dù trọng số (`19c8e357`), code và thư viện trùng khoá: head khởi tạo ngẫu nhiên trên CPU lệch bit theo CPU/hệ điều hành. Vì vậy smoke và `train` kiểm cặp baseline = full **trên cùng máy**, không so với Colab; từ 26/11 thêm quy tắc cặp ở trên.
  - Phải công bố trong luận văn: run (a) và refit train trên RTX 5090 (Windows) và L4 (Colab), có run chạy qua cả hai máy (theo `machines.json`); cặp baseline/full luôn cùng khởi tạo; pilot dùng để khoá cấu hình train trên L4 và không thuộc 18 run; pilot trượt tiêu chí "đỉnh sau epoch 2"; việc khoá diễn ra sau khi đã nhìn val fold 2 (chứa subject test của fold 1/3); aug được chọn 13/11, sau lần mở test thăm dò 29/10.
- **Dòng (b) refit (chủ dự án chốt 23/11):** train lại mỗi run (a) đã xong trên **đủ 18 subject** outer-train (fit + inner val), cùng code và cấu hình đã khoá; lịch cosine 20 epoch giữ nguyên và dừng sau epoch E mà run (a) chọn trên inner val; model là `last.pt`; trọng số lớp của L_wa tính lại trên 18 subject. Code: `Contrastive_V1/refit/` (ngoài file bị hash), chạy bằng cell K (Colab) hoặc `pc/train_18_run.py refit`; kết quả ở `runs_refit1/`. Chỉ dòng (b) đặt cạnh 63.0; dòng (a) vẫn là kết quả chính.
- Khi theo dõi loss, đọc các cột thô `global_con`/`node_con`/`cross_con` trong `history.json`. Không đọc `total`, vì cột này có nhân hệ số ramp.

## 7. Việc đang mở (cập nhật 22/11/2026)

`splits_v2` đã sinh xong ngày 20/11.

1. ~~Đóng gói ảnh~~ **XONG 21/11**: 27 tar trong `MyDrive/Sym/DISFA_img/` cùng `DONE.json`, tổng 8,65 GB, chạy hết 100 phút. Không chạy lại cell A.
2. ~~Pilot~~ **XONG 22/11** (`runs_aug1`, fold 2, seed 0; torch 2.14.1+cu130, torchvision 0.29.1, numpy 2.4.6 — resume bị từ chối vì phiên bản thì cài lại đúng các bản này; L4, 2,5 giờ/run): **đạt 2/3 tiêu chí, tức là KHÔNG đạt** theo tiêu chí đã đặt.
   - Đạt: `wa` cuối 0.0059 / 0.0072; val tốt nhất không thấp hơn run cũ. Trượt: đỉnh val ở **epoch 1** ở cả hai variant.
   - Số val fold 2, cuối epoch (baseline / full):

     | | tốt nhất | TB epoch 11–20 | epoch 20 |
     |---|---|---|---|
     | run cũ (không aug) | 71.5 / 70.5 | 68.1 / 66.2 | 68.5 / 67.0 |
     | pilot (aug mạnh) | 76.8 / 74.9 | 62.4 / 70.1 | 60.5 / 69.5 |
     | B2 (aug + EMA + LR) | 68.1 / 67.4 | 64.6 / 61.6 | 64.0 / 61.3 |

   - Dấu của `pilot − cũ`, `B2 − pilot`, `full − baseline` **đổi theo cách đo và theo variant**. 1 fold + 1 seed không xếp hạng được cấu hình; không gọi chênh vài điểm là cải thiện.
   - Val fold 2 (3 subject) **không so được** với 63.0 của paper (test, 3 fold).
3. **ĐANG LÀM: train cả 18 run trên máy 5090** (đổi 23/11; `pc/windows/train_data_co_san.bat`). **Smoke 23/11 OK, bắt đầu train cùng ngày:** baseline và full cùng khởi tạo `a0b67247…`; val F1 epoch 1 fold 2 = 0.678 / 0.709 (pilot Colab 0.768 / 0.749). Baseline lệch 0.09 nên có cảnh báo, nhưng list, manifest và ảnh đã kiểm trùng từng byte; phần còn khác là RNG theo nền tảng (head khởi tạo, luồng aug của worker Windows), còn 0.768 là đỉnh của pilot. Epoch 1 trên 3 subject val không xếp hạng được gì. 2,9–3,2 phút/epoch → khoảng 1 giờ/run, 18 run khoảng 19 giờ, chưa kể refit. Kiểm thêm khi xong `fold2/seed0`: so đường val 20 epoch với pilot (`runs_aug1_colab`). Trước lần nhập đầu: dừng cell G/K, đổi tên `runs_aug1` → `runs_aug1_colab`. Phần cũ: Colab chạy seed 0/1 (cell G, `notebooks/Train_18_run.ipynb`); máy 5090 chạy seed 2 (`pc/train_18_run.py`; chưa chạy smoke trên máy đó), nhập về Drive bằng cell I. Gói `C:\CODE\Symbolic\LVTS_TriLe` dựng 23/11 từ code 4e610e2; chờ cell J. Đủ 18 run thì chạy Tầng 2 chỉ val (cell D, 3 fold × 3 seed).
   - **Kết quả 23/11: 4/18 run (seed 0, fold 1 và 2).** Zip đã về máy cá nhân, CRC đúng; **chưa nhập Drive**. Kiểm ở local (chỉ đọc JSON và `last.pt`): khoá đúng cả 4; GPU RTX 5090, torch 2.14.1+cu130; cả 4 run cùng khởi tạo `a0b67247…`, nên cặp đúng. Tốc độ 2,8 / 3,1 phút/epoch (baseline / full), VRAM 3,3 GiB.

     | val ×100 (baseline / full) | tốt nhất @epoch | TB epoch 11–20 | epoch 20 |
     |---|---|---|---|
     | fold 1 (5090) | 71.3 @5 / 73.0 @5 | 70.0 / 66.1 | 70.3 / 64.7 |
     | fold 2 (5090) | 70.4 @4 / 71.2 @3 | 61.2 / 65.2 | 60.3 / 64.2 |
     | fold 2 pilot (Colab L4) | 76.8 @1 / 74.9 @1 | 62.4 / 70.1 | 60.5 / 69.5 |

     - `full − baseline` đổi dấu theo fold và theo cách đo: fold 1 là +1.7 ở điểm tốt nhất nhưng −3.9 ở TB 11–20; fold 2 là +0.7 và +4.0. Mới 1 seed, chưa kết luận gì.
     - **Fold 2 là lần lặp lại pilot trên máy khác.**
       - Loss train gần trùng: `wa` epoch 1 là 0.0591 / 0.0606 (pilot 0.0591 / 0.0603), `wa` epoch 20 là 0.0059 / 0.0072, trùng pilot.
       - Val thì lệch: đỉnh lệch 6.4 / 3.7 điểm, TB 11–20 lệch 1.2 / 4.9 điểm.
       - Như vậy, riêng nhiễu khởi tạo và nền tảng đã làm val 3 subject lệch cỡ 5 điểm. Chênh vài điểm giữa hai run đơn lẻ không mang thông tin.
     - Đỉnh val rơi vào epoch 3–5 (pilot: epoch 1), nên E của refit là 5, 5, 4, 3. Tiêu chí "đỉnh sau epoch 2, `wa` không về 1e-05" đạt ở cả 4 run, trong khi chính cấu hình đó trượt ở pilot: tiêu chí này nhạy với nhiễu. Sau đỉnh, val vẫn giảm 1–10 điểm tới epoch 20.
     - AU6 thấp nhất ở checkpoint được chọn (36–56).
     - Fold 1 không so được với `runs_retry1`, vì val fold 1 đã đổi khi chuyển sang `splits_v2`.
     - **Vì sao fold 2 trên 5090 thấp hơn pilot ở điểm tốt nhất (giải thích 23/11)?**
       - Không phải do fold: list, manifest `splits_v2` và ảnh đều trùng từng byte; val fold 2 trên cả hai máy là SN008, SN016, SN032.
       - Không phải do trọng số ImageNet: cùng file `19c8e357`, và loss train trùng tới 4 chữ số (`wa` epoch 1 của baseline là 0.0591 trên cả hai máy).
       - Phần khác nhau là ngẫu nhiên: head khởi tạo trên CPU, luồng aug của worker Windows và Linux, phép tính trên L4 và 5090.
       - Val chỉ 3 subject nên khuếch đại mạnh phần ngẫu nhiên này. Trong cùng một run, val nhảy tới khoảng 9 điểm giữa hai epoch liền nhau (pilot baseline: 76.8 → 67.7 → 71.2 → 74.0 → 64.2), nên "tốt nhất trong 20 epoch" phần lớn là bắt được một đỉnh nhọn.
       - Cuối quá trình train, baseline gần trùng pilot: TB 11–20 là 61.2 so với 62.4, epoch 20 là 60.3 so với 60.5.
       - Một cặp run không tách được hiệu ứng máy với hiệu ứng seed. Không cần tách, vì cả 18 run train trên cùng một máy.
       - Chưa loại trừ hẳn một hiệu ứng máy nhỏ có hệ thống (ví dụ RNG của worker trên Windows). Không đo, vì không quyết định nào phụ thuộc vào nó.
     - **Còn lại (23/11):**
       - 14 run (a): seed 0 fold 3, seed 1, seed 2; khoảng 1 giờ/run.
       - 18 run refit: mỗi run dừng ở epoch E đã chọn, khoảng 10–20 phút/run.
       - Colab không train nữa. Việc của Colab: nhập zip (cell I), kiểm đủ khoá (cell H), cell D chỉ val (evaluate val rồi Tầng 2), sau đó là cell mở test (cell T, xong 1/12; chỉ chạy sau V2).
       - `stage2_decoder.run_all` tự cất kết quả decode làm từ checkpoint khác (ví dụ của pilot) sang `stage2_v2/stale/` rồi decode lại.
     - **26/11:** máy 5090 tạm dừng; Colab train tiếp bằng `notebooks/Train_Colab.ipynb`. Trước lần chạy đầu: đổi tên `runs_aug1` (bản Colab cũ) thành `runs_aug1_colab`, đưa 4 zip của 5090 vào `upload/` để cell I nhận.
     - **Kết quả tổng thể = chỉ val (chủ dự án chốt 23/11).** Dùng `notebooks/Tong_hop_val.ipynb`: Setup, rồi cell I, rồi cell L (evaluate val, Tầng 2, bảng `stage2_decoder.val_overview` ghi vào `stage2_v2/val_overview.json`). Chạy được khi mới có một phần run, và chạy lại khi có thêm. Không mở test. Không dùng Stage 2/3 của SymGraphAU (Q2b vẫn là tuỳ chọn).
4. ~~Cell E~~ **XONG 21/11**: `stage2_decoder` chạy đúng trên 6 run cũ, chỉ val, mất khoảng 30 giây. Kết quả tóm tắt nằm ở đề cương §6 và không dùng để báo cáo. Trên val, `R0 − C0` chỉ từ +0.0 đến +0.9, trong khi C1 − C0 từ +1.5 đến +10.6.
5. **Gói EMA + val 4 lần/epoch + LR backbone 0.1×** (code trên `main` từ `586b221`, cờ mặc định tắt): **không có bằng chứng có lợi, đề xuất không đưa vào cấu hình chính.** EMA và LR chưa tách được.
   - D2 (22/11): C0 khớp lúc train (68.53 / 68.16); C1 72.27 / 72.00 (tune trên chính val); `R0 − C0` = +0.26 / +0.04.
   - AU6 không cứu được bằng ngưỡng chung (42.1 → 42.2 / 41.7 → 45.5), và bị dự đoán **thừa** 1.5–1.65 lần. Chưa chứng minh "mất đặc trưng do aug".
   - Đính chính 21/11: mức "AU6 tụt 20 điểm" là so với epoch đẹp nhất của run cũ (AU6 run cũ dao động 32.5–63.8 theo epoch); so trung vị thì 10.6 / 11.9 điểm.
6. Tuỳ chọn, cho Q2b: Stage 2/3 của SymGraphAU trong `MultiviewSymAU-master/` (đồ thị CNF + GCN) còn lỗi sigmoid hai lần và mất dấu phủ định. Đây không phải phương pháp chính; nếu không kịp thì Q2b trả lời bằng lập luận (đề cương §1).
7. **Rò rỉ khi chọn cấu hình chung trên val (phát hiện 22/11): khoá cấu hình để không rò thêm; phần đã nhìn phải công bố (§6).**
   - Val fold 2 = SN008 (test fold 1), SN016 và SN032 (test fold 3). Gộp val 3 fold thì chạm 2/9, 2/9, 3/9 subject test của fold 1, 2, 3.
   - Không chọn cấu hình trên val fold 2 hay val gộp rồi áp cho mọi fold. Chọn checkpoint, ngưỡng, λ riêng trong từng fold thì sạch.
9. **Sau khi đủ 18 run (chủ dự án chốt 30/11): sửa nhãn biểu cảm giả.** Kiểm 30/11: 57% số frame có AU hoà điểm, nhãn "Angry"/"Fear" gần như toàn bộ là tạo tác thứ tự cột; `M_AE` là bản dựng tay chưa đối chiếu supplementary. Trong 18 run giữ nguyên. Sau đó: ablation γ = 0 và `M_AE` xáo trộn, rồi nhãn giả xử lý mơ hồ (CONTEXT.md §3b, §6 mục 8–9). Phần này thuộc V2, viết trong `Contrastive_V2/`, không sửa V1. Mỗi variant định trước, chọn chỉ trên inner val, 9 run. Lý do thêm: mô hình hiện tại bám sát paper, cần phần mới rõ hơn cho phản biện.
8. **CHẶN mở test** cho tới khi xong các mục sau:
   - đủ 18 run;
   - **V2 xong (chốt 30/11):** thiết kế đã đăng ký trong đề cương (đề cương §9, **KHOÁ 30/11**: có `iat`, 3 seed, sampler lấy đều, không track FMAE, bảng nguyên mẫu dựng từ EMFACS + Du et al. 2014; 45 run (a) + 18 refit), đủ run V2, Tầng 2 chỉ val cho mọi variant;
   - ~~code CI cho `full − baseline`~~ **XONG 22/11**: `stage2_decoder/contrast_ci.py` (test: `tests/test_contrast_ci.py`). Không đọc file test nào nếu chưa đủ 18 run đúng khoá; `--check-only` (cell H) không bao giờ đọc test. Test `test_lock_matches_code_and_cell_g` đỏ nghĩa là file bị hash đã đổi: không push.
   - ~~chốt dòng (b) refit~~ **ĐÃ CHỐT + CODE 23/11** (cell K, `pc/train_18_run.py refit`). ~~Evaluate test `last.pt` của refit; Tầng 2 refit với λ và ngưỡng C1 của run (a)~~ **XONG 1/12** (`refit/test_eval.py`, `stage2_decoder/decode_fixed.py`, gọi từ cell T). Bảng luật của refit cũng lấy từ run (a) (rút trên fit 15 subject), không rút lại trên 18 subject, vì λ đã chọn cho đúng bảng đó.
   - ~~cell mở test~~ **XONG 1/12:** cell T (`stage2_decoder/open_test.py`). Tự kiểm đủ 18 + 18 (V1) và 45 + 18 (V2) đúng khoá trước khi đọc bất kỳ file test nào; ghi `TEST_OPENED.json` một lần; chạy lại chỉ làm tiếp bước dở.
   - ~~quy tắc 3 seed~~ **ĐÃ CHỐT 22/11 (chủ dự án), trước khi mở test:** `full − baseline` chỉ ĐẠT khi thêm "Δ > 0 ở cả 3 seed" (`contrast_ci.contrast_verdict`; lý do: `stage2_decoder/sim_contrast_rule.py`, đề cương §6). `R0 − C0` giữ quy tắc cũ.
