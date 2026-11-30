"""Tầng 2 cho refit (dòng b): λ của từng nhánh, ngưỡng C1 và bảng luật KHÔNG chọn lại (refit không còn val sạch),
mà lấy nguyên từ kết quả Tầng 2 của run (a) cùng variant/fold/seed (decode_summary.json, chọn trên inner val).

Ghi <out>/<variant>/fold{k}/seed{s}/decode_summary.json + test_subject_counts.npz cùng định dạng decode.py, nên
summarize.py gộp được như dòng (a). Chỉ chạy trong lần mở test duy nhất (stage2_decoder.open_test).
"""
import json
from pathlib import Path

import numpy as np

from .core import AU_NAMES, Decoder, boot_delta, digest, facs_rules, load_predictions, load_split, logit, macro_f1, \
    per_subject_counts
from .decode import ARMS, COMPARISONS, PRIMARY, TEST_FILE, check_pair, rule_diag


def decode_fixed(refit_run, a_result, rules_dir, manifest, data_root, out_root, n_boot=2000):
    """refit_run: run refit đã evaluate test; a_result: decode_summary.json của run (a); rules_dir: rules/fold{k} của
    Tầng 2 dòng (a) (cùng bảng luật); manifest: manifest gốc của fold (để lấy đúng thứ tự frame test)."""
    refit_run, a_result = Path(refit_run), Path(a_result)
    a = json.loads(a_result.read_text(encoding="utf-8"))
    cfg = json.loads((refit_run / "config.json").read_text(encoding="utf-8"))
    variant, fold, seed = cfg["variant"], cfg["fold"], cfg["seed"]
    if (a["variant"], a["fold"], a["seed"]) != (variant, fold, seed) or a.get("val_only"):
        raise ValueError(f"{a_result}: không phải kết quả test của run (a) {variant}/fold{fold}/seed{seed}")
    target = Path(out_root) / variant / f"fold{fold}" / f"seed{seed}" / TEST_FILE
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    rules_meta = json.loads((Path(rules_dir) / "rules.json").read_text(encoding="utf-8"))
    rules = rules_meta["rules"]
    if rules_meta["fold"] != fold or rules_meta["manifest_hash"] != digest(manifest) \
            or [r.get("rule", "") for r in rules] != a["rules_mined"]:
        raise ValueError(f"{rules_dir}: bảng luật khác bảng run (a) đã dùng hoặc không thuộc manifest {manifest}")
    sp = load_split(manifest, data_root)
    tdir = refit_run / "evaluation"
    test = load_predictions(tdir / "test_predictions.npz")
    mt = check_pair(test, sp["test"], tdir / "test_metrics.json", "test")
    if not mt.get("refit"):
        raise ValueError(f"{tdir}: không phải dự đoán của model refit")

    decoders = {"mined": Decoder(rules), "facs": Decoder(facs_rules())}
    thr = np.array(a["thresholds_c1"], dtype=np.float64)
    bias = {"C0": np.zeros(len(AU_NAMES)), "C1": -logit(thr)}
    yt, lt = test["labels"], logit(test["probs"])
    methods, preds = {}, {}
    for name, base, src in ARMS:
        lam = float(a["methods"][name]["lambda_"])
        dec = decoders[src or "mined"]
        pt, it = dec.decode(lt + bias[base], lam)
        ft, ft_au = macro_f1(pt, yt)
        preds[name] = pt
        methods[name] = dict(lambda_=lam, bias=base, rules=src, n_rules=dec.V.shape[1] if src else 0,
                             test_f1=ft, test_f1_au=ft_au.tolist(), diag_test=rule_diag(dec, it, yt), fixed_from_a=True)
    if abs(methods["C0"]["test_f1"] - mt["macro_f1"]) > 1e-4:
        raise ValueError(f"C0 test F1 {methods['C0']['test_f1']:.6f} ≠ test_metrics.json {mt['macro_f1']:.6f}")
    subj = sorted(set(test["subjects"]))
    cnt = {k: per_subject_counts(v, yt, test["subjects"], subj) for k, v in preds.items()}
    rng = np.random.default_rng(1000 * fold + seed)
    deltas = {}
    for x, y in COMPARISONS:
        d = boot_delta(cnt[x], cnt[y], n_boot, rng)
        deltas[f"{x}-{y}"] = dict(delta=methods[x]["test_f1"] - methods[y]["test_f1"], ci_lo=float(np.percentile(d, 2.5)),
                                  ci_hi=float(np.percentile(d, 97.5)), p_gt0=float((d > 0).mean()))
    summary = dict(variant=variant, fold=fold, seed=seed, val_only=False, refit=True, n_rules=len(rules),
                   rules_mined=a["rules_mined"], rules_facs=[r["rule"] for r in facs_rules()], thresholds_c1=thr.tolist(),
                   methods=methods, deltas=deltas, primary=f"{PRIMARY[0]}-{PRIMARY[1]}", au_names=AU_NAMES,
                   checkpoint_hash=mt["checkpoint_hash"], selected_epoch=mt["selected_epoch"],
                   fixed_from=dict(path=str(a_result), sha256=digest(a_result)))
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target.parent / "test_subject_counts.npz", subjects=np.array(subj), **cnt)
    target.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
