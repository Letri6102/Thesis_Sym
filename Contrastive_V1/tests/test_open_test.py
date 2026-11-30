"""Lần mở test duy nhất (stage2_decoder.open_test): evaluate test cho refit (last.pt), Tầng 2 với λ cố định từ run (a),
chốt chặn và dấu TEST_OPENED. Dữ liệu đồ chơi, CPU."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from refit import run as R
from refit.test_eval import evaluate_refit
from stage2_decoder import build_rules, decode, open_test as OT, summarize
from stage2_decoder.core import EVAL_DIRS, digest
from stage2_decoder.decode_fixed import decode_fixed
from test_contrastive import TinyStage
from test_refit import dataset, refit_one, run_a, toy_lock, train_cli


def quiet(fn, *a, **kw):
    with redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def line_a_and_refit(tmp):
    """Run (a) baseline/fold1/seed0 → evaluate val + test → Tầng 2 (a); refit cùng run, dừng ở E."""
    root, splits = dataset(tmp)
    lock = toy_lock(splits)
    a = quiet(run_a, tmp, root, splits, lock)
    for split in ("val", "test"):
        quiet(train_cli, ["evaluate", "--split", split, "--checkpoint", str(a / "best.pt"), "--data-root", str(root),
                          "--manifest", str(splits / "fold1.json"), "--output", str(a / EVAL_DIRS[split][0]),
                          "--batch-size", "4", "--workers", "0", "--device", "cpu"])
    s2 = tmp / "stage2"
    quiet(build_rules.main, ["--data-root", str(root), "--manifest", str(splits / "fold1.json"), "--output", str(s2 / "rules")])
    quiet(decode.main, ["--run", str(a), "--rules", str(s2 / "rules" / "fold1"), "--manifest", str(splits / "fold1.json"),
                        "--data-root", str(root), "--output", str(s2 / "results"), "--n-boot", "50"])
    todo, _ = R.jobs(tmp / "runs_aug1", tmp / "runs_refit1", splits, root, lock=lock)
    job = todo[0]
    quiet(refit_one, job, root, lock)
    R.finish(job, lock=lock)
    return root, splits, lock, a, s2, job


def test_refit_test_eval_then_stage2_with_lambda_fixed_from_a(tmp_path):
    root, splits, lock, a, s2, job = line_a_and_refit(tmp_path)
    out = Path(job["out"])
    with patch("refit.test_eval.MEFARGStage1", TinyStage):
        mt = quiet(evaluate_refit, out, root, job["manifest"], batch_size=4, workers=0, device="cpu")
    assert mt["refit"] is True and mt["selected_epoch"] == job["E"] and mt["checkpoint_hash"] == digest(out / "last.pt")
    pa = np.load(a / "evaluation" / "test_predictions.npz")
    pb = np.load(out / "evaluation" / "test_predictions.npz")
    assert list(pb["paths"]) == list(pa["paths"]) and np.array_equal(pb["labels"], pa["labels"])   # cùng tập test
    stamp = (out / "evaluation" / "test_metrics.json").stat().st_mtime_ns
    assert evaluate_refit(out, root, job["manifest"]) == mt                                         # có rồi thì không chạy lại
    assert (out / "evaluation" / "test_metrics.json").stat().st_mtime_ns == stamp

    a_file = s2 / "results" / "baseline" / "fold1" / "seed0" / "decode_summary.json"
    a_sum = json.loads(a_file.read_text(encoding="utf-8"))
    res = decode_fixed(out, a_file, s2 / "rules" / "fold1", splits / "fold1.json", root, s2 / "results_refit", n_boot=50)
    assert res["refit"] is True and res["thresholds_c1"] == a_sum["thresholds_c1"]
    assert {m: r["lambda_"] for m, r in res["methods"].items()} == {m: r["lambda_"] for m, r in a_sum["methods"].items()}
    assert abs(res["methods"]["C0"]["test_f1"] - mt["macro_f1"]) < 1e-4
    assert res["fixed_from"]["sha256"] == digest(a_file) and set(res["deltas"]) == set(a_sum["deltas"])
    rep = quiet(summarize.main, ["--results", str(s2 / "results_refit"), "--variants", "baseline", "--folds", "1",
                                 "--seeds", "0", "--n-boot", "20"])
    assert rep["per_variant"]["baseline"]["methods"]["C0"]["mean"] == pytest.approx(100 * mt["macro_f1"])

    # λ, ngưỡng và luật chỉ được lấy từ ĐÚNG run (a): khác seed hoặc khác bảng luật là từ chối
    wrong = dict(a_sum, seed=1)
    (tmp_path / "wrong.json").write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="không phải kết quả test"):
        decode_fixed(out, tmp_path / "wrong.json", s2 / "rules" / "fold1", splits / "fold1.json", root, tmp_path / "x")
    val_only = dict(a_sum, val_only=True)
    (tmp_path / "val_only.json").write_text(json.dumps(val_only))
    with pytest.raises(ValueError, match="không phải kết quả test"):
        decode_fixed(out, tmp_path / "val_only.json", s2 / "rules" / "fold1", splits / "fold1.json", root, tmp_path / "x")
    other_rules = dict(a_sum, rules_mined=a_sum["rules_mined"] + ["AU1 → AU2"])
    (tmp_path / "other_rules.json").write_text(json.dumps(other_rules))
    with pytest.raises(ValueError, match="bảng luật"):
        decode_fixed(out, tmp_path / "other_rules.json", s2 / "rules" / "fold1", splits / "fold1.json", root, tmp_path / "x")


def test_evaluate_refit_refuses_model_not_stopped_at_E(tmp_path):
    root, splits, lock, a, s2, job = line_a_and_refit(tmp_path)
    out = Path(job["out"])
    rec = json.loads((out / "refit.json").read_text(encoding="utf-8"))
    (out / "refit.json").write_text(json.dumps(dict(rec, E=rec["E"] + 1)))
    with patch("refit.test_eval.MEFARGStage1", TinyStage), pytest.raises(ValueError, match="không phải model refit"):
        evaluate_refit(out, root, job["manifest"], workers=0, device="cpu")
    (out / "refit.json").write_text(json.dumps(rec))
    with patch("refit.test_eval.MEFARGStage1", TinyStage), pytest.raises(ValueError, match="không phải bản đã dùng"):
        evaluate_refit(out, root, splits / "fold1.json", workers=0, device="cpu")       # manifest gốc, không phải refit
    assert not (out / "evaluation").exists()


def test_refit_problems_tie_refit_to_current_run_a(tmp_path):
    root, splits, lock, a, s2, job = line_a_and_refit(tmp_path)
    s = dict(name="V1", runs=tmp_path / "runs_aug1", refit=tmp_path / "runs_refit1")
    lock_v2 = dict(refit_manifests={1: job["manifest_hash"]})
    assert OT.refit_problems(s, "baseline", 1, 0, lock, lock_v2) == []
    h = a / "history.json"
    h.write_bytes(h.read_bytes() + b"\n")                                   # run (a) bị thay sau khi refit
    assert any("lịch sử khác" in p for p in OT.refit_problems(s, "baseline", 1, 0, lock, lock_v2))
    assert OT.refit_problems(s, "full", 1, 0, lock, lock_v2) == ["chưa xong (thiếu refit.json, last.pt hoặc config.json)"]


def test_readiness_on_empty_drive_lists_everything_and_reads_no_test(tmp_path):
    problems = OT.readiness(tmp_path / "Sym", tmp_path / "DATA")
    assert sum(p.startswith("V1 ") and "refit" not in p for p in problems) == 18
    assert sum(p.startswith("V2 ") and "refit" not in p for p in problems) == 45
    assert sum(" refit " in p for p in problems) == 36 and sum(p.startswith("manifest ") for p in problems) == 9


def test_open_test_guard_check_only_and_marker_written_once(tmp_path):
    sym, calls = tmp_path / "Sym", []
    sym.mkdir()

    def steps(problems):
        return dict(readiness=lambda *a: problems, a=lambda *a: calls.append("a"), ci=lambda *a: calls.append("ci"),
                    b=lambda *a: calls.append("b"), report=lambda *a: calls.append("report"))
    argv = ["--sym", str(sym), "--data", str(tmp_path / "DATA"), "--commit", "abc1234"]
    with pytest.raises(SystemExit, match="CHƯA đủ điều kiện"):
        OT.main(argv, steps(["V1 baseline/fold1/seed0: thiếu best.pt"]))
    assert calls == [] and not (sym / "TEST_OPENED.json").exists()
    quiet(OT.main, argv + ["--check-only"], steps([]))
    assert calls == [] and not (sym / "TEST_OPENED.json").exists()
    quiet(OT.main, argv, steps([]))
    first = json.loads((sym / "TEST_OPENED.json").read_text(encoding="utf-8"))
    assert calls == ["a", "ci", "b", "report"] and first["commit"] == "abc1234"
    out = io.StringIO()
    with redirect_stdout(out):
        OT.main(argv[:-1] + ["zzz9999"], steps([]))                        # chạy lại: làm tiếp, không ghi lại dấu
    assert json.loads((sym / "TEST_OPENED.json").read_text(encoding="utf-8")) == first and "Test đã mở lúc" in out.getvalue()
    assert calls == ["a", "ci", "b", "report"] * 2


def test_report_reads_summaries_and_both_ci_verdicts(tmp_path):
    sym = tmp_path / "Sym"

    def summ(path, variants, c0):
        per = {v: dict(methods={m: dict(mean=c0 + i + (m == "R0"), sd=.5) for m in ("C0", "R0")}, verdict="CHƯA CHẮC")
               for i, v in enumerate(variants)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(per_variant=per)))
    summ(sym / "stage2_v2" / "summary.json", ["baseline", "full"], 60.)
    summ(sym / "stage2_v2" / "summary_refit.json", ["baseline", "full"], 62.)
    summ(sym / "stage2_v2_v2" / "summary_refit.json", ["base2", "sacon"], 63.)
    (sym / "contrast_ci").mkdir()
    (sym / "contrast_ci" / "summary.json").write_text(json.dumps(dict(verdict="KHÔNG ĐẠT")))
    (sym / "contrast_ci_v2").mkdir()
    (sym / "contrast_ci_v2" / "summary.json").write_text(json.dumps(dict(comparisons=dict(P1=dict(verdict="ĐẠT")))))
    rep = quiet(OT.report, sym, tmp_path / "DATA")
    assert set(rep["lines"]) == {"V1/baseline/(a)", "V1/full/(a)", "V1/baseline/(b)", "V1/full/(b)",
                                 "V2/base2/(b)", "V2/sacon/(b)"}
    assert rep["lines"]["V2/sacon/(b)"]["R0"]["mean"] == 65. and rep["paper_resnet50"] == 62.94
    assert rep["V1 full − baseline"] == "KHÔNG ĐẠT" and rep["V2 sacon − base2"] == "ĐẠT"
    assert json.loads((sym / "reports" / "test_opening.json").read_text(encoding="utf-8")) == rep


def test_mo_test_notebook_matches_cell_t_and_defaults_to_check_only():
    repo = Path(__file__).resolve().parents[2]
    nb = json.loads((repo / "notebooks" / "Mo_test.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    md = (repo / "COLAB_CELLS.md").read_text(encoding="utf-8")
    assert "IMAGES   = True" in code[0] and len(code) == 2 and code[1].startswith("# ==== Cell T:") and code[1] in md
    assert "OPEN_TEST = False" in code[1] and "'--check-only'" in code[1] and "'manifest'" in code[1]
    assert "stage2_decoder.open_test" in code[1] and "userdata" not in code[1]
    l2 = md[md.index("# ==== Cell L2:"):]
    assert "'--val-only'" in l2[:l2.index("```")]                                   # Tầng 2 V2 ở thiết kế: chỉ val
