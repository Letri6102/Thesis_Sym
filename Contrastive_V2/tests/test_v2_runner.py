"""Runner V2 (pc/train_v2_run.py): khoá, manifest, hàng đợi train, quy tắc cặp, bàn giao (cùng thư mục nhận với V1)."""
import argparse
import importlib.metadata
import io
import json
import shutil
import sys
import time
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import pytest
import torch

V2 = Path(__file__).resolve().parents[1]
REPO = V2.parent
sys.path.insert(0, str(REPO / "pc"))
sys.path.insert(0, str(V2))
import train_v2_run as V  # noqa: E402
import train_18_run as PC  # noqa: E402
import train_v2 as T  # noqa: E402
import v2_common as C  # noqa: E402
import v2_data as D  # noqa: E402
from stage2_decoder.contrast_ci import LOCK as LOCK_V1, source_digest  # noqa: E402
from v2lock import LOCK_V2, VARIANTS_V2, config_problems_v2, expected_config_v2, jobs_v2  # noqa: E402

H = "a" * 64
HIST = [dict(epoch=e, val=dict(macro_f1=.7), seconds=60., train=dict(wa=.01)) for e in range(1, 21)]
TOY = dict(LOCK_V2, source=source_digest({"toy.py": "0"}))


def write_run(rd, v, k, s, lock=TOY, epochs=20, init=H, best=True, last=True):
    rd.mkdir(parents=True, exist_ok=True)
    cfg = dict(expected_config_v2(v, k, s, lock), source_hashes={"toy.py": "0"},
               alpha=.3 if lock["variants"][v]["sacon"] else None)
    (rd / "config.json").write_text(json.dumps(cfg))
    if epochs:
        (rd / "history.json").write_text(json.dumps(HIST[:epochs]))
    if last:
        torch.save(dict(history=HIST[:epochs], initial_detector_hash=init), rd / "last.pt")
    if best:
        (rd / "best.pt").write_bytes(b"x")
    (rd / "environment.json").write_text(json.dumps(dict(gpu="NVIDIA L4")))


def fake_train(calls, init=lambda v: H, lock=TOY):
    def run(cmd, log):
        assert cmd[2].endswith("train_v2.py") and cmd[3] == "train"
        a = T.parse(cmd[3:])
        calls.append(a)
        out, k = Path(a.output), int(Path(a.manifest).stem[-1])
        assert Path(a.manifest_v2).name == f"fold{k}.json" and Path(a.manifest_v2).parent.name == "splits_v2_v2"
        if a.resume:
            assert Path(a.resume).exists()
        else:
            assert not (out / "config.json").exists()
        write_run(out, a.variant, k, a.seed, lock, init=init(a.variant))
        return '"initial_detector_hash": "' + init(a.variant) + '"'
    return run


def queue(tmp, seeds=(0,), folds=(1,), init=lambda v: H, here=H, **kw):
    calls = []
    with redirect_stdout(io.StringIO()) as buf:
        left = V.train(tmp / "data", list(seeds), list(folds), out=tmp / "out", lock=TOY, run=fake_train(calls, init),
                       here=lambda s: here, machine="L4", **{"before_v1": True, **kw})
    return calls, left, buf.getvalue()


# ---------------------------------------------------------------- khoá
def test_v2_lock_matches_code():
    """Đỏ: code V2 (hoặc V1) đã đổi so với khoá V2 — không train tiếp, cập nhật khoá có ghi lý do."""
    assert source_digest(C.source_files_v2()) == LOCK_V2["source"]
    assert LOCK_V2["variants"] == T.VARIANTS and LOCK_V2["settings"] == T.COMMON
    assert LOCK_V2["manifests"] == LOCK_V1["manifests"] and LOCK_V2["env"] == LOCK_V1["env"]
    assert len(jobs_v2()) == 45 and jobs_v2()[:5] == [(v, 1, 0) for v in VARIANTS_V2]


def test_config_from_train_v2_passes_lock_and_alpha_rule(tmp_path):
    m1, m2 = tmp_path / "fold2.json", tmp_path / "v2fold2.json"
    m1.write_text("a")
    m2.write_text("b")
    lock = dict(LOCK_V2, env={k: importlib.metadata.version(k) for k in LOCK_V2["env"]},
                manifests={2: PC.sha256(m1)}, manifests_v2={2: PC.sha256(m2)})
    for v in VARIANTS_V2:
        args = argparse.Namespace(variant=v, seed=0, arc="resnet50", epochs=20, batch_size=32, workers=4, lr=1e-4,
                                  weight_decay=5e-4, no_pretrained=False, manifest=str(m1), manifest_v2=str(m2))
        cfg = T.build_config(args, {"fold": 2}, T.VARIANTS[v])
        good = dict(cfg, alpha=.3 if v == "sacon" else None)
        assert config_problems_v2(json.loads(json.dumps(good)), v, 2, 0, lock) == []
        wrong = dict(cfg, alpha=None if v == "sacon" else .3)
        assert any("alpha" in p for p in config_problems_v2(wrong, v, 2, 0, lock))


def test_manifest_command_writes_locked_bytes(tmp_path):
    from test_v2 import tiny_disfa
    root, splits, _ = tiny_disfa(tmp_path)
    shutil.copytree(splits, root / "splits_v2")
    want = {k: PC.sha256(splits / f"fold{k}.json") for k in (1, 2, 3)}
    texts = {k: json.dumps(D.make_manifest_v2(splits / f"fold{k}.json", root, tmp_path / "ActionUnit_Labels"), indent=2)
             for k in (1, 2, 3)}
    import hashlib
    from refit import run as R1
    from refit_v2 import run as RV
    refit = R1.write_manifests(splits, root, tmp_path / "probe")                 # dòng (b) cũng sinh và kiểm khoá
    refit_v2 = {k: hashlib.sha256(json.dumps(RV.make_refit_manifest_v2(
        tmp_path / "probe" / "manifests" / f"fold{k}.json", root, tmp_path / "ActionUnit_Labels"), indent=2).encode()).hexdigest()
        for k in (1, 2, 3)}
    lock = dict(TOY, manifests=want, manifests_v2={k: hashlib.sha256(t.encode()).hexdigest() for k, t in texts.items()},
                refit_manifests=refit, refit_manifests_v2=refit_v2)
    with redirect_stdout(io.StringIO()):
        out = V.manifest(root, tmp_path / "ActionUnit_Labels", lock)
    assert all(PC.sha256(out / f"fold{k}.json") == lock["manifests_v2"][k] for k in (1, 2, 3))
    assert b"\r\n" not in (out / "fold1.json").read_bytes()
    assert all((root / "refit_v2" / sub / f"fold{k}.json").exists() for sub in ("manifests", "manifests_v2") for k in (1, 2, 3))
    with pytest.raises(SystemExit, match="khác khoá"), redirect_stdout(io.StringIO()):
        V.manifest(root, tmp_path / "ActionUnit_Labels", dict(lock, manifests_v2={**lock["manifests_v2"], 2: "0" * 64}))


def test_check_probe_reads_real_v2_code(tmp_path):
    data = tmp_path / "data"
    lock = dict(TOY, source=LOCK_V2["source"], env={k: importlib.metadata.version(k) for k in LOCK_V2["env"]})
    for sub, key in (("splits_v2", "manifests"), ("splits_v2_v2", "manifests_v2")):
        (data / sub).mkdir(parents=True)
        for k in (1, 2, 3):
            (data / sub / f"fold{k}.json").write_text(f"{sub}{k}")
        lock[key] = {k: PC.sha256(data / sub / f"fold{k}.json") for k in (1, 2, 3)}
    (data / ".img_ok").write_text("{}")
    w = tmp_path / "w.pth"
    w.write_bytes(b"weights")
    with redirect_stdout(io.StringIO()):
        got = V.check(data, out=tmp_path / "out", lock=lock, weight=w, weight_prefix=PC.sha256(w)[:8], need_gpu=False)
    assert source_digest(got["src"]) == LOCK_V2["source"]


# ---------------------------------------------------------------- train
def test_train_runs_every_variant_of_a_pair_then_skips(tmp_path):
    calls, left, _ = queue(tmp_path)
    assert [(a.variant, a.seed) for a in calls] == [(v, 0) for v in VARIANTS_V2] and left == []
    assert all(a.epochs == 20 and a.batch_size == 32 and a.workers == 4 for a in calls)
    zips = sorted(p.name for p in (tmp_path / "out" / "upload").glob("*.zip"))
    assert zips == sorted(f"v2_{v}_fold1_seed0.zip" for v in VARIANTS_V2)
    again, _, _ = queue(tmp_path)
    assert again == []


def test_sibling_rule_and_pair_check(tmp_path):
    out = tmp_path / "out"
    write_run(V.run_dir(out, "iat", 1, 0), "iat", 1, 0, epochs=4, init="5" * 64)      # run dở do máy kia tạo
    calls, left, log = queue(tmp_path, init=lambda v: "5" * 64, here="6" * 64)
    assert [a.variant for a in calls] == ["iat"] and len(left) == 4 and "khởi tạo 555555555555" in log
    with pytest.raises(SystemExit, match="KHÁC nhau"):
        queue(tmp_path / "b", init=lambda v: "9" * 64 if v == "sacon" else H)


# ---------------------------------------------------------------- bàn giao + cùng thư mục nhận với V1
def test_send_receive_v2_round_trip_and_v1_zips_untouched(tmp_path):
    pc, drive = tmp_path / "pc_runs", tmp_path / "Sym"
    write_run(V.run_dir(pc, "base2", 2, 1), "base2", 2, 1)
    write_run(V.run_dir(pc, "sacon", 2, 1), "sacon", 2, 1, epochs=6)
    with redirect_stdout(io.StringIO()):
        sent = PC.send(out=pc, lock=TOY, proto=V.PROTO_V2)
    assert sorted(z.name for z in sent) == ["partial_v2_sacon_fold2_seed1.zip", "v2_base2_fold2_seed1.zip"]
    inbox = pc / "upload"
    with zipfile.ZipFile(inbox / "aug1_baseline_fold1_seed0.zip", "w") as z:     # zip của V1 nằm chung thư mục
        z.writestr("baseline/fold1/seed0/config.json", "{}")
    with redirect_stdout(io.StringIO()) as buf:
        got = PC.receive(inbox, out=drive, lock=TOY, proto=V.PROTO_V2)
    assert got == {"v2_base2_fold2_seed1": "installed", "v2_sacon_fold2_seed1": "installed"}
    assert (inbox / "aug1_baseline_fold1_seed0.zip").exists() and "tên lạ" in buf.getvalue()
    assert PC.n_epochs(V.run_dir(drive, "sacon", 2, 1)) == 6
    with redirect_stdout(io.StringIO()):                                          # V1 không đụng zip V2
        PC.receive(inbox / "done", out=drive, lock=dict(LOCK_V1, source=source_digest({"toy.py": "0"})))
    assert len(list((inbox / "done").glob("v2_*.zip"))) == 1 and len(list((inbox / "done").glob("partial_v2_*.zip"))) == 1
    calls = []                                                                  # Colab train tiếp, rồi gửi bản tóm tắt
    with redirect_stdout(io.StringIO()):
        V.train(tmp_path / "data", [1], [2], out=drive, lock=TOY, run=fake_train(calls), here=lambda s: H, pack_zip=False,
                before_v1=True)
        stubs = PC.send(out=drive, dest=drive / "handoff", complete="stub", lock=TOY, proto=V.PROTO_V2)
    assert [z.name[:8] for z in stubs] == ["v2stubs_"]
    with redirect_stdout(io.StringIO()):
        got = PC.receive(drive / "handoff", out=pc, lock=TOY, proto=V.PROTO_V2)
    assert got["v2_sacon_fold2_seed1"] == "installed" and got["v2_base2_fold2_seed1"] == "duplicate"
    assert (V.run_dir(pc, "sacon", 2, 1) / PC.STUB_FILE).exists() and PC.is_done(V.run_dir(pc, "sacon", 2, 1), 20)


def test_progress_counts_v2_runs(tmp_path):
    out = tmp_path / "out"
    write_run(V.run_dir(out, "base2", 1, 0), "base2", 1, 0)
    write_run(V.run_dir(out, "sacon", 1, 0), "sacon", 1, 0, epochs=10)
    (out / "logs").mkdir(parents=True)
    (out / "logs" / f"{time.strftime('%Y%m%d_%H%M%S')}_v2_sacon_fold1_seed0.log").write_text("epoch 11/20 step 50/100\n")
    with redirect_stdout(io.StringIO()) as buf:
        p = V.progress(out, TOY)
    assert p["pct"] == pytest.approx(100 * 30.5 / 900) and p["current"]["name"] == "sacon/fold1/seed0"
    assert "1/45 run xong" in buf.getvalue()


def test_v2_waits_for_the_18_v1_runs(tmp_path):
    with pytest.raises(SystemExit, match="Chưa đủ 18 run V1"):
        queue(tmp_path, before_v1=False)
    v1 = tmp_path / "out" / "runs_aug1"
    for v, k, s in PC.jobs():                                                    # V1 xong (một nửa là bản tóm tắt)
        rd = v1 / v / f"fold{k}" / f"seed{s}"
        rd.mkdir(parents=True)
        (rd / "config.json").write_text("{}")
        (rd / "history.json").write_text(json.dumps(HIST))
        (rd / ("best.pt" if s else PC.STUB_FILE)).write_bytes(b"x")
        (rd / "last.pt").write_bytes(b"x")
    calls, _, _ = queue(tmp_path, before_v1=False)
    assert len(calls) == 5


def test_v2_bat_files():
    for name in ("train_v2.bat", "ban_giao_v2.bat", "theo_doi_v2.bat"):
        b = (REPO / "pc" / "windows" / name).read_bytes()
        assert b.count(b"\r\n") == b.count(b"\n") and max(b) < 128, name
    run = (REPO / "pc" / "windows" / "train_v2.bat").read_bytes()
    order = [run.index(x) for x in (b"train_v2_run.py manifest", b"train_18_run.py receive", b"train_v2_run.py receive",
                                     b"train_v2_run.py smoke", b"train_v2_run.py train")]
    assert order == sorted(order)
    assert b"train_v2_run.py send --old-session-dead" in (REPO / "pc" / "windows" / "ban_giao_v2.bat").read_bytes()
    assert b"train_v2_run.py progress --watch 60" in (REPO / "pc" / "windows" / "theo_doi_v2.bat").read_bytes()


def test_v2_colab_notebook_matches_cells():
    nb = json.loads((REPO / "notebooks" / "Train_V2_Colab.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    md = (REPO / "COLAB_CELLS.md").read_text(encoding="utf-8")
    assert "IMAGES   = True" in code[0]
    assert [c.split(":")[0] for c in code[1:]] == ["# ==== Cell I2", "# ==== Cell V", "# ==== Cell L2", "# ==== Cell M2"]
    assert all(c in md for c in code[1:])
    assert "train_v2_run.py" in code[2] and "'manifest'" in code[2]
