"""Refit V2 (dòng b) và CI V2 (đề cương §9.5–9.6): manifest gộp, lệnh refit của runner, refit thật trên CPU,
bàn giao zip refit (chờ run (a)), và CI chỉ đọc test khi đủ 45 run đúng khoá."""
import hashlib
import importlib.metadata
import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import torch

V2 = Path(__file__).resolve().parents[1]
REPO = V2.parent
sys.path.insert(0, str(REPO / "pc"))
sys.path.insert(0, str(V2))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_v2_run as V  # noqa: E402
import train_18_run as PC  # noqa: E402
import train_contrastive as TC  # noqa: E402
import train_v2 as T  # noqa: E402
import v2_common as C  # noqa: E402
from refit import run as R1  # noqa: E402
from refit_v2 import run as RV  # noqa: E402
from stage2_decoder.contrast_ci import source_digest  # noqa: E402
from test_v2 import tiny_disfa  # noqa: E402
from test_v2_runner import HIST, H, TOY, write_run  # noqa: E402
from v2lock import LOCK_V2, VARIANTS_V2, expected_config_v2, jobs_v2  # noqa: E402
from v2lock import ci as CI2  # noqa: E402


def sha(b):
    return hashlib.sha256(b).hexdigest()


def tiny_refit(tmp):
    """Dữ liệu nhỏ + manifest refit (V1 derive) + manifest V2 refit; khoá đồ chơi có đúng các hash đó."""
    root, splits, splits2 = tiny_disfa(tmp)
    labels = tmp / "ActionUnit_Labels"
    base = R1.write_manifests(splits, root, tmp / "probe")
    v2 = {k: sha(json.dumps(RV.make_refit_manifest_v2(tmp / "probe" / "manifests" / f"fold{k}.json", root, labels),
                            indent=2).encode()) for k in (1, 2, 3)}
    lock = dict(TOY, manifests={k: PC.sha256(splits / f"fold{k}.json") for k in (1, 2, 3)},
                manifests_v2={k: PC.sha256(splits2 / f"fold{k}.json") for k in (1, 2, 3)},
                refit_manifests=base, refit_manifests_v2=v2)
    return root, splits, splits2, labels, lock


# ---------------------------------------------------------------- manifest refit V2
def test_refit_manifest_v2_covers_fit_and_val_and_is_locked(tmp_path):
    root, splits, _, labels, lock = tiny_refit(tmp_path)
    data = tmp_path / "data_copy"
    RV.write_manifests_v2(splits, root, labels, data, lock)
    mv = json.loads((data / "manifests_v2" / "fold2.json").read_text())
    m = json.loads((data / "manifests" / "fold2.json").read_text())
    assert mv["n_fit"] == len(m["fit_indices"]) == 7 * 8                    # 18 subject thật ↔ 7 subject đồ chơi
    with pytest.raises(SystemExit, match="khác khoá"):
        RV.write_manifests_v2(splits, root, labels, tmp_path / "other", dict(lock, refit_manifests_v2={**lock["refit_manifests_v2"], 3: "0" * 64}))


def test_real_lock_has_refit_hashes():
    assert set(LOCK_V2["refit_manifests"]) == set(LOCK_V2["refit_manifests_v2"]) == {1, 2, 3}
    assert all(len(h) == 64 for d in ("refit_manifests", "refit_manifests_v2") for h in LOCK_V2[d].values())


# ---------------------------------------------------------------- lệnh refit của runner (train giả)
def fake_refit(calls, lock, init=lambda v: H):
    def run(cmd, log):
        assert cmd[2].endswith(str(Path("refit_v2") / "run.py")) and cmd[3] == "one"
        a = T.parse(["train", *cmd[4:]])
        calls.append(a)
        k = int(Path(a.manifest).stem[-1])
        assert Path(a.manifest).parent.name == "manifests" and Path(a.manifest_v2).parent.name == "manifests_v2"
        write_run(Path(a.output), a.variant, k, a.seed, RV.refit_lock(lock, k), epochs=a.stop_after, init=init(a.variant))
        return ""
    return run


def test_runner_refit_base2_and_sacon_stop_at_E(tmp_path):
    out, data = tmp_path / "out", tmp_path / "data"
    lock = dict(TOY, refit_manifests={}, refit_manifests_v2={})
    for k in (1, 2, 3):
        for sub, key in (("manifests", "refit_manifests"), ("manifests_v2", "refit_manifests_v2")):
            (data / "refit_v2" / sub).mkdir(parents=True, exist_ok=True)
            (data / "refit_v2" / sub / f"fold{k}.json").write_text(f"{sub}{k}")
            lock[key][k] = PC.sha256(data / "refit_v2" / sub / f"fold{k}.json")
    hist = [dict(h, val=dict(macro_f1=.9 if h["epoch"] == 4 else .5)) for h in HIST]     # run (a) chọn epoch 4
    for v in VARIANTS_V2:
        write_run(V.run_dir(out, v, 1, 0), v, 1, 0, lock)
        (V.run_dir(out, v, 1, 0) / "history.json").write_text(json.dumps(hist))
    calls = []
    with redirect_stdout(io.StringIO()):
        left = V.refit(data, [0], [1], out=out, lock=lock, run=fake_refit(calls, lock), here=lambda s: H)
    assert [(a.variant, a.stop_after, a.epochs) for a in calls] == [("base2", 4, 20), ("sacon", 4, 20)] and left == []
    rec = json.loads((out / V.RUNS_REFIT / "sacon" / "fold1" / "seed0" / "refit.json").read_text())
    assert rec["E"] == 4 and rec["model"] == "last.pt"
    assert sorted(p.name for p in (out / "upload").glob("v2refit_*.zip")) == ["v2refit_base2_fold1_seed0.zip",
                                                                                 "v2refit_sacon_fold1_seed0.zip"]
    # bàn giao: zip refit chỉ nhập khi run (a) đã có ở nơi nhận
    drive = tmp_path / "Sym"
    with redirect_stdout(io.StringIO()) as buf:
        got = PC.receive(out / "upload", out=drive, lock=lock, proto=V.PROTO_V2)
    assert set(got.values()) == {"wait"} and "chưa có run (a)" in buf.getvalue()
    for v in ("base2", "sacon"):
        write_run(V.run_dir(drive, v, 1, 0), v, 1, 0, lock)
        (V.run_dir(drive, v, 1, 0) / "history.json").write_text(json.dumps(hist))
    with redirect_stdout(io.StringIO()):
        got = PC.receive(out / "upload", out=drive, lock=lock, proto=V.PROTO_V2)
    assert got == {"v2refit_base2_fold1_seed0": "installed", "v2refit_sacon_fold1_seed0": "installed"}


# ---------------------------------------------------------------- refit thật trên CPU qua wrapper
def test_real_refit_through_wrapper(tmp_path):
    root, splits, splits2, labels, lock = tiny_refit(tmp_path)
    RV.write_manifests_v2(splits, root, labels, root / "refit_v2", lock)
    out = tmp_path / "runs_refit_v2" / "sacon" / "fold2" / "seed0"
    job = dict(variant="sacon", fold=2, seed=0, E=1, run_a=str(tmp_path / "a"), out=str(out),
               manifest=str(root / "refit_v2" / "manifests" / "fold2.json"),
               manifest_v2=str(root / "refit_v2" / "manifests_v2" / "fold2.json"))
    small = dict(lock, common=dict(lock["common"], epochs=2, workers=0))
    cmd = RV.one_cmd(job, root, lock=small)
    cwd = os.getcwd()
    try:
        with redirect_stdout(io.StringIO()):
            RV.main(cmd[3:] + ["--no-pretrained", "--device", "cpu"])
    finally:
        os.chdir(cwd)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["manifest_hash"] == lock["refit_manifests"][2] and cfg["manifest_v2_hash"] == lock["refit_manifests_v2"][2]
    assert cfg["alpha"] > 0 and len(json.loads((out / "history.json").read_text())) == 1
    m = json.loads((root / "refit_v2" / "manifests" / "fold2.json").read_text())
    assert len(m["fit_indices"]) == 56 and m["refit"] is True                     # train trên đủ fit + val
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "history.json").write_text("[]")
    real = dict(small, env={k: importlib.metadata.version(k) for k in small["env"]}, source=LOCK_V2["source"])
    real["common"] = dict(real["common"], pretrained=False)
    assert RV.finish(job, real)["E"] == 1 and (out / "refit.json").exists()
    from refit.test_eval import evaluate_refit                       # dòng (b): evaluate test last.pt của refit V2
    with redirect_stdout(io.StringIO()):
        mt = evaluate_refit(out, root, job["manifest"], batch_size=4, workers=0, device="cpu")
    assert mt["refit"] is True and mt["selected_epoch"] == 1 and mt["split"] == "test" and mt["config"]["protocol"] == "V2"
    assert (out / "evaluation" / "test_predictions.npz").exists()


# ---------------------------------------------------------------- CI V2
N_SUBJ, N_FR = 3, 30


def ci_runs(tmp, lock, signal=0., init_of=lambda v, s: f"init{s}"):
    runs = tmp / "runs_v2"
    for v, k, s in jobs_v2():
        rd = runs / v / f"fold{k}" / f"seed{s}"
        rd.mkdir(parents=True)
        cfg = dict(expected_config_v2(v, k, s, lock), source_hashes={"toy.py": "0"},
                   alpha=.3 if lock["variants"][v]["sacon"] else None)
        (rd / "config.json").write_text(json.dumps(cfg))
        (rd / "history.json").write_text(json.dumps([dict(epoch=e, val=dict(macro_f1=f)) for e, f in ((1, .5), (2, .7), (3, .6))]))
        (rd / "best.pt").write_bytes(b"x")
        subj = np.repeat([f"SN{10 * k + i:03d}" for i in range(N_SUBJ)], N_FR)
        y = (np.random.default_rng(k).random((len(subj), 8)) < .3).astype(np.float32)
        noise = np.random.default_rng([k, s]).normal(0, .25, y.shape)
        p = np.clip(.3 + .3 * y + (signal if v == "sacon" else 0.) * (y - .5) + noise, 0, 1).astype(np.float32)
        ev = rd / "evaluation"
        ev.mkdir()
        np.savez_compressed(ev / "test_predictions.npz", labels=y, probabilities=p, subjects=subj,
                            paths=np.array([f"{u}/{j}.png" for j, u in enumerate(subj)]))
        (ev / "test_metrics.json").write_text(json.dumps(dict(
            TC.metrics(y, p), variant=v, fold=k, seed=s, split="test", stage=1, config=cfg, selected_epoch=2,
            selected_progress=2, initial_detector_hash=init_of(v, s), checkpoint_hash=f"{v}{k}{s}")))
    return runs


def ci_lock():
    return dict(TOY, common=dict(TOY["common"], epochs=3))


def test_ci_v2_check_only_never_reads_test_and_refuses_incomplete(tmp_path):
    lock = ci_lock()
    runs = ci_runs(tmp_path, lock)
    with redirect_stdout(io.StringIO()) as buf:
        assert CI2.main(["--runs", str(runs), "--check-only"], lock=lock) is None
    assert "45 run V2" in buf.getvalue()
    (runs / "iat" / "fold3" / "seed2" / "best.pt").unlink()
    with pytest.raises(SystemExit, match="CHƯA sẵn sàng"):
        CI2.main(["--runs", str(runs), "--output", str(tmp_path / "o.json")], lock=lock)
    assert not (tmp_path / "o.json").exists()


def test_ci_v2_report_primary_verdict_and_ablations(tmp_path):
    lock = ci_lock()
    runs = ci_runs(tmp_path, lock, signal=.6)
    out = tmp_path / "ci" / "summary.json"
    with redirect_stdout(io.StringIO()) as buf:
        rep = CI2.main(["--runs", str(runs), "--output", str(out)], lock=lock, n_subjects=N_SUBJ)
    comps = rep["comparisons"]
    assert list(comps) == ["P1", "S1", "S2", "S3"] and comps["P1"]["comparison"] == "sacon-base2"
    assert comps["P1"]["verdict"] == "ĐẠT" and all("verdict" not in comps[c] for c in ("S1", "S2", "S3"))
    assert comps["P1"]["delta"]["mean"] > 0 and comps["S1"]["delta"]["mean"] == pytest.approx(0)
    assert "TEST MACRO-F1" in buf.getvalue() and out.exists()
    with pytest.raises(SystemExit, match="không ghi đè"):
        CI2.main(["--runs", str(runs), "--output", str(out)], lock=lock, n_subjects=N_SUBJ)


def test_ci_v2_refuses_unpaired_inits(tmp_path):
    lock = ci_lock()
    runs = ci_runs(tmp_path, lock, init_of=lambda v, s: "other" if v == "iat" else f"init{s}")
    with pytest.raises(ValueError, match="khởi tạo"), redirect_stdout(io.StringIO()):
        CI2.main(["--runs", str(runs), "--output", str(tmp_path / "o.json")], lock=lock, n_subjects=N_SUBJ)
