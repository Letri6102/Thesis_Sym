"""Test V2 (đề cương §9, khoá 30/11): nhãn giả, sampler, SA-Con, C5, cặp khởi tạo, train thật trên CPU,
và evaluate bằng đúng lệnh của V1. Không đọc dữ liệu thật."""
import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

V2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V2))
import v2_common as C  # noqa: E402,F401
import train_contrastive as TC  # noqa: E402
import train_v2 as T  # noqa: E402
import v2_data as D  # noqa: E402
import v2_losses as L  # noqa: E402
import v2_pseudo as P  # noqa: E402
from experiment_data import AU_NAMES, make_manifest  # noqa: E402
from utils import ExpressionBCELoss  # noqa: E402


def frame(*aus):
    """Một frame: nhãn 8 AU (thứ tự AU_NAMES) và 4 AU thêm (thứ tự EXTRA_AUS)."""
    y8 = torch.tensor([[float(a in aus) for a in AU_NAMES]])
    ex = torch.tensor([[float(a in aus) for a in C.EXTRA_AUS]])
    return y8, ex


# ---------------------------------------------------------------- nhãn giả (§9.3)
@pytest.mark.parametrize("aus,label", [
    ((6, 12), "Happy"), ((12,), "Happy"), ((1, 2), "Surprise"), ((4,), "Angry"), ((1, 4), "Sad"),
    ((4, 9), "Disgust"), ((9, 17), "Disgust"), ((15, 17), "Disgust"), ((1, 2, 26), "Surprise"), ((1, 4, 15), "Sad"),
    ((25,), None), ((26,), None), ((9,), None), ((15,), None), ((17,), None), ((), "Neutral")])
def test_v2_pseudo_labels_follow_registration(aus, label):
    t, keep = P.v2_targets(*frame(*aus))
    if label is None:                                   # mơ hồ: không tính L_we
        assert keep.item() == 0 and t.sum().item() == 0
    else:
        assert keep.item() == 1 and t[0, C.EXPR_NAMES.index(label)].item() == 1 and t.sum().item() == pytest.approx(1)


def test_v2_ties_are_split_evenly_not_by_column_order():
    t, keep = P.v2_targets(*frame(6, 12, 9, 15, 17))      # Happy và Disgust cùng phủ đủ nguyên mẫu
    assert keep.item() == 1
    assert t[0, C.EXPR_NAMES.index("Happy")].item() == pytest.approx(.5)
    assert t[0, C.EXPR_NAMES.index("Disgust")].item() == pytest.approx(.5)


def test_prototype_table_is_the_registered_one():
    assert P.PRIMARY == {"Angry": (4, 5), "Fear": (1, 2, 4, 5, 20, 26), "Happy": (6, 12), "Sad": (1, 4, 15),
                         "Surprise": (1, 2, 5, 26), "Disgust": (9, 15, 17)}
    assert P.SECONDARY == {"Angry": (17,), "Fear": (25,), "Happy": (25,), "Sad": (6, 17), "Surprise": (25,),
                           "Disgust": (4,)}
    assert all(set(P.PRIMARY[e]).isdisjoint(P.SECONDARY[e]) for e in P.EMOTIONS)
    assert P.SECONDARY_WEIGHT == .25 and P.MIN_COVER == .5


def test_v1_rule_and_bce_match_v1_exactly():
    matrix = torch.tensor(np.load(C.V1_ROOT / "matrixMAE" / "M_AE_DISFA.npy"), dtype=torch.float32)
    y = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0], [0] * 8, [0, 0, 1, 0, 0, 0, 0, 0]], dtype=torch.float32)
    t, keep = P.v1_targets(y, matrix)
    k = (y @ matrix).argmax(1)
    k[y.sum(1) == 0] = 6
    assert torch.equal(t, torch.nn.functional.one_hot(k, 7).float()) and torch.equal(keep, torch.ones(3))
    assert C.EXPR_NAMES[int(t[0].argmax())] == "Fear"   # AU1+AU2 → Fear theo thứ tự cột (lỗi đã ghi ở CONTEXT §3b)
    pe = torch.rand(3, 7)
    assert P.masked_expr_bce(pe, t, keep).item() == pytest.approx(ExpressionBCELoss()(pe, t).item(), rel=1e-6)


# ---------------------------------------------------------------- sampler P×K (§9.3)
def test_sampler_four_subjects_eight_frames_and_epoch_length():
    subj = np.repeat(np.arange(15), 50)
    s = D.SubjectPKSampler(subj, seed=7)
    batches = list(s)
    assert len(batches) == len(s) == int(np.ceil(750 / 32))
    for b in batches:
        groups = subj[b]
        assert len(b) == 32 and len(set(groups)) == 4 and all((groups == g).sum() == 8 for g in set(groups))
        assert all(len(set(np.array(b)[groups == g])) == 8 for g in set(groups))   # không lặp frame trong subject
    assert batches == list(D.SubjectPKSampler(subj, seed=7)) and batches != list(D.SubjectPKSampler(subj, seed=8))


# ---------------------------------------------------------------- SA-Con (§9.4)
def brute_global(z, y, s, tau=.1, h=1.):
    b, out = len(z), []
    for i in range(b):
        if y[i].sum() == 0:
            continue
        w = [L.jaccard(y[i:i + 1], y[j:j + 1]).item() * (s[i] != s[j]) if j != i else 0. for j in range(b)]
        if sum(w) == 0:
            continue
        den = sum((1 + h * ((s[i] == s[k]) and L.jaccard(y[i:i + 1], y[k:k + 1]).item() < .5))
                  * torch.exp(z[i] @ z[k] / tau) for k in range(b) if k != i)
        out.append(-sum(w[j] * (z[i] @ z[j] / tau - torch.log(den)) for j in range(b) if w[j]) / sum(w))
    return torch.stack(out).mean()


def test_global_sa_matches_definition_and_ignores_same_subject_positives():
    g = torch.Generator().manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(12, 16, generator=g), dim=1)
    y = (torch.rand(12, 8, generator=g) > .6).float()
    y[0] = 0.                                                      # frame trung tính: không làm anchor
    s = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    assert L.GlobalSALoss()(z, y, s).item() == pytest.approx(brute_global(z, y, s).item(), rel=1e-5)
    same = torch.zeros(4, dtype=torch.long)                         # mọi cặp cùng subject: không có positive
    assert L.GlobalSALoss()(z[:4], torch.ones(4, 8), same).item() == 0


def brute_node(za, ka, y, s, queue_items, tau=.1, h=1.):
    per_au = []
    for c in range(za.shape[1]):
        on_k = [(ka[j, c], s[j]) for j in range(len(y)) if y[j, c] > .5] + [(f, t) for f, t, cc, o in queue_items if cc == c and o]
        off_k = [(ka[j, c], s[j]) for j in range(len(y)) if y[j, c] <= .5] + [(f, t) for f, t, cc, o in queue_items if cc == c and not o]
        losses = []
        for i in range(len(y)):
            if y[i, c] <= .5 or not off_k:
                continue
            pos = [f for f, t in on_k if t != s[i]]
            if not pos:
                continue
            den = sum(torch.exp(za[i, c] @ f / tau) for f in pos) + sum(
                (1 + h * (t == s[i])) * torch.exp(za[i, c] @ f / tau) for f, t in off_k)
            losses.append(-sum(za[i, c] @ f / tau - torch.log(den) for f in pos) / len(pos))
        if losses:
            per_au.append(torch.stack(losses).mean())
    return torch.stack(per_au).mean()


def test_node_sa_with_queue_matches_definition():
    g = torch.Generator().manual_seed(1)
    norm = lambda x: torch.nn.functional.normalize(x, dim=-1)  # noqa: E731
    za, ka = norm(torch.randn(8, 3, 16, generator=g)), norm(torch.randn(8, 3, 16, generator=g))
    y = (torch.rand(8, 3, generator=g) > .5).float()
    s = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    q = L.PerAUQueues(3, 16, on_size=4, off_size=5)
    old_k, old_y, old_s = norm(torch.randn(6, 3, 16, generator=g)), (torch.rand(6, 3, generator=g) > .5).float(), torch.tensor([4, 4, 0, 1, 5, 5])
    q.enqueue(old_k, old_y, old_s)
    items = [(old_k[j, c], old_s[j].item(), c, old_y[j, c] > .5) for j in range(6) for c in range(3)]
    got = L.NodeSALoss()(za, ka, y, s, q)
    assert got.item() == pytest.approx(brute_node(za, ka, y, s.tolist(), items).item(), rel=1e-5)


def test_queue_ring_buffer_keeps_newest():
    q = L.PerAUQueues(1, 2, on_size=3, off_size=3)
    for start in (0, 2, 4):
        keys = torch.arange(start, start + 2, dtype=torch.float).view(2, 1, 1).expand(2, 1, 2)
        q.enqueue(keys, torch.ones(2, 1), torch.tensor([start, start + 1]))
    feats, subj = q.get("on", 0)
    assert sorted(subj.tolist()) == [3, 4, 5] and sorted(feats[:, 0].tolist()) == [3., 4., 5.]
    assert q.get("off", 0)[0].numel() == 0


# ---------------------------------------------------------------- C5 + cặp khởi tạo
def small_model():
    TC.seed_all(0)
    return T.MEFARGStage1(num_aus=8, num_expr=7, backbone="resnet50", use_contrastive=True, proj_dim=128, pretrained=False)


def test_c5_restores_model_and_rng_and_returns_alpha():
    model = small_model()
    key = L.MomentumKeyEncoder(model)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state()
    g = torch.Generator().manual_seed(3)
    batches = [(torch.randn(8, 3, 96, 96, generator=g), (torch.rand(8, 8, generator=g) > .5).float(), None,
                torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])) for _ in range(2)]
    wal = T.WeightedAsymmetricLoss(weight=torch.ones(8))
    alpha, used = L.c5_alpha(model, key, batches, wal, L.GlobalSALoss(), L.NodeSALoss(), torch.device("cpu"), n_batches=2)
    assert alpha > 0 and used == 2
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())       # kể cả BN running stats
    assert torch.equal(rng, torch.get_rng_state())


def test_variant_only_modules_do_not_touch_training_rng():
    model = small_model()
    rng = torch.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(424242)
        L.SubjectHead(256, 15)
    L.MomentumKeyEncoder(model)
    L.PerAUQueues()
    assert torch.equal(rng, torch.get_rng_state())


# ---------------------------------------------------------------- train thật trên CPU + evaluate V1
def tiny_disfa(tmp):
    """7 subject train (3 val + 4 fit, mỗi subject 8 frame), 2 subject test; ảnh nhỏ; nhãn gốc 12 AU."""
    root, labels_root = tmp / "DISFA", tmp / "ActionUnit_Labels"
    train_s, test_s = [f"SN{i:03d}" for i in range(1, 8)], ["SN008", "SN009"]
    rng = np.random.default_rng(0)
    lab12 = {}
    for s in train_s + test_s:
        (root / "img" / s).mkdir(parents=True)
        y = (rng.random((8, len(C.ALL_AUS))) > .6).astype(int)
        y[0] = 1                                                    # mọi AU đều có dương ở mọi subject
        lab12[s] = y
        (labels_root / s).mkdir(parents=True)
        for c, au in enumerate(C.ALL_AUS):
            (labels_root / s / f"{s}_au{au}.txt").write_text("\n".join(f"{t + 1},{3 * y[t, c]}" for t in range(8)))
        for t in range(8):
            Image.fromarray((rng.random((40, 40, 3)) * 255).astype(np.uint8)).save(root / "img" / s / f"{t}.png")
    (root / "list").mkdir(parents=True)
    cols = [C.ALL_AUS.index(a) for a in AU_NAMES]
    for k in (1, 2, 3):
        for part, subj in (("train", train_s), ("test", test_s)):
            paths = [f"{s}/{t}.png" for s in subj for t in range(8)]
            (root / "list" / f"DISFA_{part}_img_path_fold{k}.txt").write_text("\n".join(paths))
            rows = [" ".join(map(str, lab12[s][t, cols])) for s in subj for t in range(8)]
            (root / "list" / f"DISFA_{part}_label_fold{k}.txt").write_text("\n".join(rows))
    splits, splits2 = tmp / "splits_v2", tmp / "splits_v2_v2"
    splits.mkdir()
    for k in (1, 2, 3):
        (splits / f"fold{k}.json").write_text(json.dumps(make_manifest(root, k, val_subject_count=3)))
    with redirect_stdout(io.StringIO()):
        D.main(["--base-dir", str(splits), "--data-root", str(root), "--labels", str(labels_root), "--output", str(splits2)])
    return root, splits, splits2


def run_v2(tmp, variant, root, splits, splits2):
    out = tmp / "runs_v2" / variant / "fold2" / "seed0"
    argv = ["train", "--variant", variant, "--data-root", str(root), "--manifest", str(splits / "fold2.json"),
            "--manifest-v2", str(splits2 / "fold2.json"), "--output", str(out), "--epochs", "1", "--workers", "0",
            "--no-pretrained", "--device", "cpu"]
    cwd = os.getcwd()
    try:
        with redirect_stdout(io.StringIO()) as buf:
            T.main(argv)
    finally:
        os.chdir(cwd)
    return out, buf.getvalue()


def test_manifest_v2_cross_checks_labels(tmp_path):
    root, splits, splits2 = tiny_disfa(tmp_path)
    m, extra = D.load_manifest_v2(splits2 / "fold1.json", splits / "fold1.json", root)
    assert extra.shape == (len(m["fit_indices"]), 4)
    s = m["fit_subjects"][0]
    lab = tmp_path / "ActionUnit_Labels" / s / f"{s}_au1.txt"
    rows = lab.read_text().split("\n")
    assert rows[0] == "1,3"                                          # frame đầu: mọi AU bật
    rows[0] = "1,0"                                                  # nhãn 8 AU lệch list → phải dừng
    lab.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="khác list"):
        D.make_manifest_v2(splits / "fold1.json", root, tmp_path / "ActionUnit_Labels")


def test_train_sacon_and_base2_pair_then_v1_evaluate(tmp_path):
    root, splits, splits2 = tiny_disfa(tmp_path)
    out_s, log_s = run_v2(tmp_path, "sacon", root, splits, splits2)
    out_b, _ = run_v2(tmp_path, "base2", root, splits, splits2)
    cfg_s = json.loads((out_s / "config.json").read_text())
    assert cfg_s["alpha"] > 0 and "C5: alpha" in log_s and cfg_s["variant"] == "sacon"
    assert json.loads((out_b / "config.json").read_text())["alpha"] is None
    last_s, last_b = (torch.load(o / "last.pt", map_location="cpu", weights_only=False) for o in (out_s, out_b))
    assert last_s["initial_detector_hash"] == last_b["initial_detector_hash"]       # cặp khởi tạo
    assert last_s["key_state_dict"] is not None and last_s["queues"] is not None
    hist = json.loads((out_s / "history.json").read_text())
    assert len(hist) == 1 and {"wa", "we", "global_sa", "node_sa", "expr_kept"} <= set(hist[0]["train"])
    ev = out_s / "evaluation_val"                                          # đúng lệnh evaluate của V1
    argv = ["x", "evaluate", "--split", "val", "--checkpoint", str(out_s / "best.pt"), "--data-root", str(root),
            "--manifest", str(splits / "fold2.json"), "--output", str(ev), "--workers", "0", "--device", "cpu"]
    cwd = os.getcwd()
    try:
        os.chdir(C.V1_ROOT)
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()):
            TC.main()
    finally:
        os.chdir(cwd)
    metrics = json.loads((ev / "val_metrics.json").read_text())
    assert metrics["variant"] == "sacon" and metrics["selected_epoch"] == 1 and (ev / "val_predictions.npz").exists()


def test_resume_refuses_changed_config(tmp_path):
    root, splits, splits2 = tiny_disfa(tmp_path)
    out, _ = run_v2(tmp_path, "iat", root, splits, splits2)
    argv = ["train", "--variant", "iat", "--data-root", str(root), "--manifest", str(splits / "fold2.json"),
            "--manifest-v2", str(splits2 / "fold2.json"), "--output", str(out), "--epochs", "2", "--workers", "0",
            "--no-pretrained", "--device", "cpu", "--resume", str(out / "last.pt")]
    cwd = os.getcwd()
    try:
        with pytest.raises(ValueError, match="Resume config"), redirect_stdout(io.StringIO()):
            T.main(argv)                                              # epochs 1 → 2: khác khoá
    finally:
        os.chdir(cwd)


def test_sacon_resume_restores_key_encoder_and_queues(tmp_path):
    root, splits, splits2 = tiny_disfa(tmp_path)
    out = tmp_path / "runs_v2" / "sacon" / "fold2" / "seed0"
    base = ["train", "--variant", "sacon", "--data-root", str(root), "--manifest", str(splits / "fold2.json"),
            "--manifest-v2", str(splits2 / "fold2.json"), "--output", str(out), "--epochs", "2", "--workers", "0",
            "--no-pretrained", "--device", "cpu"]
    cwd = os.getcwd()
    try:
        with redirect_stdout(io.StringIO()):
            T.main(base + ["--stop-after", "1"])
        first = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        with redirect_stdout(io.StringIO()) as buf:
            T.main(base + ["--resume", str(out / "last.pt")])
    finally:
        os.chdir(cwd)
    assert "C5: alpha" not in buf.getvalue()                       # alpha lấy từ checkpoint, không đo lại
    final = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert final["config"]["alpha"] == first["config"]["alpha"] and final["epoch"] == 1
    assert len(json.loads((out / "history.json").read_text())) == 2
    assert int(final["queues"]["on_fill"].sum()) >= int(first["queues"]["on_fill"].sum())
