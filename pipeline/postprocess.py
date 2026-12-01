"""Helper for pipeline/run_after_labels.ps1.

Subcommands:
  baseline   Run src/baseline.py in an isolated temp dir without touching repo results/ or models/.
  compare    Run src/compare.py in an isolated temp dir and write <out-dir>/comparison.md.
  finalize   Stamp every JSON/MD/CSV output in <out-dir> and write <out-dir>/SUMMARY.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

PROVENANCE_NOTICE = "Labels are AI-generated from opened evidence URLs and exact quotes."
EXPLORATORY_STAMP = "BELOW PRE-SET MINIMUM: EXPLORATORY"
REHEARSAL_STAMP = "PRELIMINARY REHEARSAL"
ALL_MODELS = ["roberta-tagalog", "mbert", "xlmr", "baseline-tfidf"]


def cmd_baseline(args) -> int:
    repo_root = Path(args.repo_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_base = out_dir / "baseline-tfidf"
    out_base.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg["data"]["splits_dir"] = Path(args.splits_dir).resolve().as_posix()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tmp_cfg = tmp_dir / "config.yaml"
        tmp_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        cmd = [
            sys.executable,
            str(repo_root / "src" / "baseline.py"),
            "--config",
            str(tmp_cfg),
            "--external",
            str(Path(args.external).resolve()),
        ]
        res = subprocess.run(cmd, cwd=str(tmp_dir))
        if res.returncode != 0:
            return res.returncode

        src_res = tmp_dir / "results" / "baseline-tfidf"
        for fname in (
            "external_metrics.json",
            "external_predictions.csv",
            "metrics.json",
            "test_predictions.csv",
            "metrics_fulltext.json",
        ):
            fp = src_res / fname
            if fp.exists():
                shutil.copy2(fp, out_base / fname)
    return 0


def cmd_compare(args) -> int:
    repo_root = Path(args.repo_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    repo_res = repo_root / "results"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tmp_res = tmp_dir / "results"
        tmp_res.mkdir(parents=True, exist_ok=True)

        for m in ALL_MODELS:
            dst_m = tmp_res / m
            dst_m.mkdir(parents=True, exist_ok=True)
            # Internal results from out_dir (for baseline) or repo results/ (read-only)
            for fname in ("metrics.json", "test_predictions.csv"):
                cand = (out_dir / m / fname) if (out_dir / m / fname).exists() else (repo_res / m / fname)
                if cand.exists():
                    shutil.copy2(cand, dst_m / fname)
            # External Taglish results from out_dir
            for fname in ("external_metrics.json", "external_predictions.csv"):
                cand = out_dir / m / fname
                if cand.exists():
                    shutil.copy2(cand, dst_m / fname)

        boot_ext = out_dir / "external_bootstrap_ci.json"
        if boot_ext.exists():
            shutil.copy2(boot_ext, tmp_res / "external_bootstrap_ci.json")

        res = subprocess.run([sys.executable, str(repo_root / "src" / "compare.py")], cwd=str(tmp_dir))
        if res.returncode != 0:
            return res.returncode

        comp_md = tmp_res / "comparison.md"
        if comp_md.exists():
            shutil.copy2(comp_md, out_dir / "comparison.md")
    return 0


def _stamp_json(path: Path, stamps: list[str]) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return
    data.pop("label_provenance", None)
    data.pop("run_stamps", None)
    ordered = {
        "label_provenance": PROVENANCE_NOTICE,
        "run_stamps": stamps,
        **data,
    }
    path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")


def _stamp_md(path: Path, stamps: list[str]) -> None:
    text = path.read_text(encoding="utf-8")
    banner_lines = [
        f"> **LABEL PROVENANCE:** {PROVENANCE_NOTICE}",
        f"> **RUN STAMPS:** {' | '.join(stamps) if stamps else 'STANDARD'}",
        "",
    ]
    banner = "\n".join(banner_lines)
    # Remove prior banner if re-running idempotently
    lines = text.splitlines()
    while lines and (lines[0].startswith("> **LABEL PROVENANCE:**") or lines[0].startswith("> **RUN STAMPS:**") or lines[0] == ""):
        if lines[0].startswith("> **LABEL PROVENANCE:**") or lines[0].startswith("> **RUN STAMPS:**"):
            lines.pop(0)
            while lines and lines[0] == "":
                lines.pop(0)
        else:
            break
    path.write_text(banner + "\n" + "\n".join(lines).lstrip("\n") + "\n", encoding="utf-8")


def _stamp_csv(path: Path, stamps: list[str]) -> None:
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    stamp_str = "; ".join(stamps) if stamps else "STANDARD"
    for col in ("label_provenance", "run_stamps"):
        if col not in fieldnames:
            fieldnames.append(col)
    for r in rows:
        r["label_provenance"] = PROVENANCE_NOTICE
        r["run_stamps"] = stamp_str
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_json(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _fmt_num(val, fmt: str = ".4f") -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return str(val).lower()
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return format(val, fmt)
    return str(val)


def _fmt_ci(ci: list | None, fmt: str = ".4f") -> str:
    if not ci or len(ci) != 2:
        return "null"
    return f"[{_fmt_num(ci[0], fmt)}, {_fmt_num(ci[1], fmt)}]"


def build_summary_md(
    out_dir: Path,
    stamps: list[str],
    runtime_sec: float | None,
    resamples: int | None,
    n_perm: int | None,
    n_boot: int | None,
) -> str:
    lines: list[str] = [
        f"> **LABEL PROVENANCE:** {PROVENANCE_NOTICE}",
        f"> **RUN STAMPS:** {' | '.join(stamps) if stamps else 'STANDARD'}",
        "",
        "# Taglish External Evaluation Summary",
        "",
    ]
    if runtime_sec is not None:
        lines.append(f"- Total pipeline runtime: `{runtime_sec:.2f}s` (wall-clock)")
    if resamples is not None or n_perm is not None or n_boot is not None:
        lines.append(
            f"- Resampling settings: `external_stats resamples={resamples}`, "
            f"`rank_predictors n_perm={n_perm}`, `rank_predictors n_boot={n_boot}`"
        )
    lines.append("")

    # 1. Dataset & T03 Guard
    rep = _load_json(out_dir / "taglish_test.report.json")
    if rep:
        g = rep["t03_guard"]
        lc = rep["label_counts"]
        lines.extend([
            "## 1. Test Set & T03 Guard (`taglish_test.report.json`)",
            "",
            f"- Total AI rows read: `{rep['total_ai_rows_read']}` (`taglish_test.report.json`: `total_ai_rows_read`)",
            f"- Unique AI post IDs: `{rep['unique_ai_post_ids']}` (`taglish_test.report.json`: `unique_ai_post_ids`)",
            f"- Fact-checker passages removed: `{rep['added_passages_removed']}` (`taglish_test.report.json`: `added_passages_removed`)",
            f"- Usable test rows: `{rep['rows_out']}` (`taglish_test.report.json`: `rows_out`)",
            f"- Class 0 (`not_credible`): `{lc['0_not_credible']}` (`taglish_test.report.json`: `label_counts.0_not_credible`)",
            f"- Class 1 (`credible`): `{lc['1_credible']}` (`taglish_test.report.json`: `label_counts.1_credible`)",
            f"- T03 guard (`>= {g['min_usable']}` usable, `>= {g['min_per_class']}` per class): passed = `{g['passed']}` (`taglish_test.report.json`: `t03_guard.passed`)",
            "",
        ])

    # 2. AI-Human Agreement
    agr = _load_json(out_dir / "agreement.json")
    if agr:
        lines.extend([
            "## 2. AI-Human Agreement (`agreement.json`)",
            "",
            f"- Status: `{agr['status']}` (`agreement.json`: `status`)",
        ])
        for sub_key in ("orders_1_to_60", "orders_61_plus", "all_orders"):
            sub = agr.get("subsets", {}).get(sub_key, {})
            lines.append(
                f"- `{sub_key}`: n=`{sub.get('n')}` (`agreement.json`: `subsets.{sub_key}.n`), "
                f"raw_agreement=`{_fmt_num(sub.get('raw_agreement'))}` (`agreement.json`: `subsets.{sub_key}.raw_agreement`), "
                f"cohen_kappa=`{_fmt_num(sub.get('cohen_kappa'))}` (`agreement.json`: `subsets.{sub_key}.cohen_kappa`)"
            )
            for ann_k, ann_v in (sub.get("per_annotator") or {}).items():
                lines.append(
                    f"  - `{ann_k}`: n=`{ann_v.get('n')}`, raw=`{_fmt_num(ann_v.get('raw_agreement'))}`, "
                    f"kappa=`{_fmt_num(ann_v.get('cohen_kappa'))}` (`agreement.json`: `subsets.{sub_key}.per_annotator.{ann_k}`)"
                )
        lines.append("")

    # 3. Model Metrics + Bootstrap CIs
    boot = _load_json(out_dir / "external_bootstrap_ci.json")
    lines.extend([
        "## 3. Model Performance on Taglish Set (`<model>/external_metrics.json`, `external_bootstrap_ci.json`)",
        "",
        "| Model | n | Accuracy [95% CI] | Precision (NC) | Recall (NC) | F1 (NC) [95% CI] | Macro F1 | Weighted F1 [95% CI] | CM `[[tn,fp],[fn,tp]]` | JSON Sources |",
        "|---|---:|---|---:|---:|---|---:|---|---|---|",
    ])
    for m in ALL_MODELS:
        em = _load_json(out_dir / m / "external_metrics.json")
        if not em:
            continue
        pm = (boot or {}).get("per_model", {}).get(m, {})
        acc_str = f"{_fmt_num(em['accuracy'])} {_fmt_ci(pm.get('accuracy_ci95'))}"
        f1nc_str = f"{_fmt_num(em['f1_not_credible'])} {_fmt_ci(pm.get('f1_not_credible_ci95'))}"
        wf1_str = f"{_fmt_num(em['weighted_f1'])} {_fmt_ci(pm.get('weighted_f1_ci95'))}"
        cm = em.get("confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible")
        src_note = (
            f"`{m}/external_metrics.json`: `accuracy`, `precision_not_credible`, `recall_not_credible`, "
            f"`f1_not_credible`, `macro_f1`, `weighted_f1`, `confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible`, `n`; "
            f"`external_bootstrap_ci.json`: `per_model.{m}.*`"
        )
        lines.append(
            f"| {m} | {em['n']} | {acc_str} | {_fmt_num(em['precision_not_credible'])} | "
            f"{_fmt_num(em['recall_not_credible'])} | {f1nc_str} | {_fmt_num(em['macro_f1'])} | "
            f"{wf1_str} | `{cm}` | {src_note} |"
        )
    lines.append("")
    if boot:
        lines.append(f"- Bootstrap resamples: `{boot['resamples']}` (`external_bootstrap_ci.json`: `resamples`), n=`{boot['n']}` (`external_bootstrap_ci.json`: `n`).")
        for pair, d in (boot.get("paired_accuracy_difference") or {}).items():
            lines.append(
                f"- Paired acc diff `{pair}`: mean=`{_fmt_num(d['mean'], '+.4f')}`, "
                f"CI95=`{_fmt_ci(d['ci95'])}`, excludes_zero=`{d['ci_excludes_zero']}` "
                f"(`external_bootstrap_ci.json`: `paired_accuracy_difference.{pair}`)"
            )
        lines.append("")

    # 4. McNemar
    mc = _load_json(out_dir / "external_mcnemar_holm.json")
    if mc:
        lines.extend([
            "## 4. Pairwise McNemar Tests (`external_mcnemar_holm.json`)",
            "",
            "| Pair | b | c | p-value | Holm-adjusted p | Significant (alpha=0.05) | JSON Key |",
            "|---|---:|---:|---:|---:|---|---|",
        ])
        for idx, t in enumerate(mc.get("tests", [])):
            lines.append(
                f"| {t['pair']} | {t['b']} | {t['c']} | {_fmt_num(t['p'], '.4g')} | "
                f"{_fmt_num(t.get('p_holm'), '.4g')} | `{t.get('significant_holm_0.05')}` | "
                f"`external_mcnemar_holm.json`: `tests[{idx}]` |"
            )
        lines.append("")

    # 5. Length Bins
    lb = _load_json(out_dir / "external_length_bins.json")
    if lb:
        lines.extend([
            "## 5. Results by Post Length (`external_length_bins.json`)",
            "",
            "| Model | Bin | n | n_credible | n_not_credible | Accuracy | Wilson 95% CI | Credible called NC | NC Recall | JSON Key |",
            "|---|---|---:|---:|---:|---:|---|---:|---:|---|",
        ])
        for m, bins in (lb.get("models") or {}).items():
            for bname, bv in bins.items():
                lines.append(
                    f"| {m} | {bname} | {bv['n']} | {bv['n_credible']} | {bv['n_not_credible']} | "
                    f"{_fmt_num(bv.get('accuracy'))} | {_fmt_ci(bv.get('accuracy_95ci_wilson'))} | "
                    f"{_fmt_num(bv.get('credible_called_not_credible'))} | {_fmt_num(bv.get('not_credible_recall'))} | "
                    f"`external_length_bins.json`: `models.{m}.{bname}` |"
                )
        lines.append("")

    # 6. Confidence Check
    cc = _load_json(out_dir / "external_confidence_check.json")
    if cc:
        lines.extend([
            "## 6. Confidence Check (`external_confidence_check.json`)",
            "",
            "| Model | Scale | n | Errors | Median Conf Wrong | Median Conf Right | Errors >=0.90 | Errors >=0.99 | Share >=0.99 | JSON Key |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for m, mv in (cc.get("models") or {}).items():
            for scale, rec, key_path in (
                ("raw", mv, f"models.{m}"),
                *([("calibrated", mv["calibrated"], f"models.{m}.calibrated")] if "calibrated" in mv else []),
            ):
                lines.append(
                    f"| {m} | {scale} | {rec['n']} | {rec['errors']} | "
                    f"{_fmt_num(rec.get('median_confidence_when_wrong'))} | "
                    f"{_fmt_num(rec.get('median_confidence_when_right'))} | "
                    f"{rec['errors_with_confidence_at_least_0.90']} | "
                    f"{rec['errors_with_confidence_at_least_0.99']} | "
                    f"{_fmt_num(rec.get('share_of_all_predictions_at_least_0.99'))} | "
                    f"`external_confidence_check.json`: `{key_path}` |"
                )
        lines.append("")

    # 7. Predictor Ranking
    rk = _load_json(out_dir / "predictors" / "ranking.json")
    if rk:
        lines.extend([
            "## 7. Predictor Ranking (`predictors/ranking.json`)",
            "",
            f"- Matched rows: `{rk['inputs']['n_matched']}` (`predictors/ranking.json`: `inputs.n_matched`), "
            f"not_credible(y=1)=`{rk['inputs']['label_counts_matched']['n_not_credible_y1']}`, "
            f"credible(y=0)=`{rk['inputs']['label_counts_matched']['n_credible_y0']}` (`predictors/ranking.json`: `inputs.label_counts_matched`)",
            f"- Runtime: `{rk['runtime_seconds']}`s (`predictors/ranking.json`: `runtime_seconds`)",
            "",
            "| Model | Status | n | n_not_credible | n_credible | ROC AUC | Brier | Log Loss | Accuracy | Shuffle p | JSON Key |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        shuf = rk.get("label_shuffle_tests") or {}
        for mname, mv in (rk.get("models") or {}).items():
            c = mv["counts"]
            if mv["status"] == "fitted":
                mt = mv["metrics"]
                sp = shuf.get(mname, {}).get("p_value")
                lines.append(
                    f"| {mname} | {mv['status']} | {c['n']} | {c['n_not_credible']} | {c['n_credible']} | "
                    f"{_fmt_num(mt['roc_auc'])} | {_fmt_num(mt['brier'])} | {_fmt_num(mt['log_loss'])} | "
                    f"{_fmt_num(mt['accuracy'])} | {_fmt_num(sp)} | `predictors/ranking.json`: `models.{mname}` |"
                )
            else:
                lines.append(
                    f"| {mname} | {mv['status']} | {c['n']} | {c['n_not_credible']} | {c['n_credible']} | "
                    f"— | — | — | — | — | `predictors/ranking.json`: `models.{mname}` |"
                )
        lines.append("")
        rc = rk.get("collection_route_check") or {}
        for rname, rinfo in (rc.get("label_counts_per_route") or {}).items():
            lines.append(
                f"- Route `{rname}`: n=`{rinfo['n']}`, not_credible=`{rinfo['n_not_credible']}`, "
                f"credible=`{rinfo['n_credible']}`, share_nc=`{_fmt_num(rinfo.get('share_not_credible'))}` "
                f"(`predictors/ranking.json`: `collection_route_check.label_counts_per_route.{rname}`)"
            )
        lines.append("")

    # 8. Scorecard
    sc = _load_json(out_dir / "scorecard" / "scorecard.json")
    if sc:
        lines.extend([
            "## 8. Merged Scorecard (`scorecard/scorecard.json`)",
            "",
            f"- `human_label_ranking` status: `{sc['sources_present']['human_label_ranking']}` (`scorecard/scorecard.json`: `sources_present.human_label_ranking`)",
        ])
        if sc.get("corpus_a_meta"):
            lines.append(
                f"- Corpus A total posts: `{sc['corpus_a_meta']['n_total_posts']}` "
                f"(`scorecard/scorecard.json`: `corpus_a_meta.n_total_posts`)"
            )
        if sc.get("line_c_meta"):
            lines.append(
                f"- Line C rows: `{sc['line_c_meta']['n_rows']}`, CV ROC AUC=`{_fmt_num(sc['line_c_meta']['cv_roc_auc_mean'])}` "
                f"(`scorecard/scorecard.json`: `line_c_meta.n_rows`, `line_c_meta.cv_roc_auc_mean`)"
            )
        lines.extend([
            "",
            "| Category | Taglish n | Taglish Consensus Rank | Train Rank | Human-Label Rank | JSON Key |",
            "|---|---:|---:|---:|---|---|",
        ])
        for idx, row in enumerate(sc.get("rows", [])):
            lines.append(
                f"| `{row['category']}` | {row.get('taglish_n')} | {_fmt_num(row.get('taglish_consensus_median_rank'), '.1f')} | "
                f"{row.get('training_corpus_rank')} | `{row.get('human_label_ranking')}` | `scorecard/scorecard.json`: `rows[{idx}]` |"
            )
        lines.append("")

    return "\n".join(lines)


def cmd_finalize(args) -> int:
    out_dir = Path(args.out_dir).resolve()
    rep = _load_json(out_dir / "taglish_test.report.json") or {}
    stamps = list(rep.get("run_stamps") or [])
    if args.preliminary_rehearsal and REHEARSAL_STAMP not in stamps:
        stamps.append(REHEARSAL_STAMP)
    g = rep.get("t03_guard") or {}
    if g and not g.get("passed", False) and EXPLORATORY_STAMP not in stamps:
        stamps.insert(0, EXPLORATORY_STAMP)

    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name == "SUMMARY.md":
            continue
        suf = p.suffix.lower()
        if suf == ".json":
            _stamp_json(p, stamps)
        elif suf == ".md":
            _stamp_md(p, stamps)
        elif suf == ".csv":
            _stamp_csv(p, stamps)

    summary_text = build_summary_md(
        out_dir=out_dir,
        stamps=stamps,
        runtime_sec=args.runtime_seconds,
        resamples=args.resamples,
        n_perm=args.n_perm,
        n_boot=args.n_boot,
    )
    (out_dir / "SUMMARY.md").write_text(summary_text, encoding="utf-8")
    print(f"Wrote stamped outputs and {out_dir / 'SUMMARY.md'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pipeline helper for baseline, compare, stamping, and SUMMARY.md.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_base = sub.add_parser("baseline")
    p_base.add_argument("--repo-root", required=True)
    p_base.add_argument("--config", required=True)
    p_base.add_argument("--splits-dir", required=True)
    p_base.add_argument("--external", required=True)
    p_base.add_argument("--out-dir", required=True)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--repo-root", required=True)
    p_cmp.add_argument("--out-dir", required=True)

    p_fin = sub.add_parser("finalize")
    p_fin.add_argument("--out-dir", required=True)
    p_fin.add_argument("--runtime-seconds", type=float, default=None)
    p_fin.add_argument("--resamples", type=int, default=None)
    p_fin.add_argument("--n-perm", type=int, default=None)
    p_fin.add_argument("--n-boot", type=int, default=None)
    p_fin.add_argument("--preliminary-rehearsal", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "baseline":
        return cmd_baseline(args)
    if args.cmd == "compare":
        return cmd_compare(args)
    return cmd_finalize(args)


if __name__ == "__main__":
    raise SystemExit(main())
