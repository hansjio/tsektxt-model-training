"""Join batch 1 and batch 2 into the inputs the pipeline expects. Writes only into --out-dir (private).

    python labeling/prepare_batch12.py --out-dir data/external/taglish_batch12/inputs
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    out = Path(ap.parse_args().out_dir)
    out.mkdir(parents=True, exist_ok=True)

    read = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    b1, b2 = read(EXT / "labeling" / "batch.csv"), read(EXT / "labeling" / "batch2" / "batch2.csv")
    assert list(b1.columns) == list(b2.columns) and not set(b1.order) & set(b2.order)
    pd.concat([b1, b2]).to_csv(out / "batch_all.csv", index=False, encoding="utf-8-sig")
    (out / "text_removals.csv").write_bytes((EXT / "labeling" / "text_removals.csv").read_bytes())

    imp = read(EXT / "annotation_tab_import.csv")
    new = pd.concat([read(p) for p in sorted((EXT / "batch2_raw").glob("collected_t*.csv"))])
    new = new.rename(columns={"collection date": "post_date", "factcheck_url": "factcheck_link"})
    new = new.drop_duplicates("url")
    rows = b2[["post_id", "url"]].merge(new.drop(columns=["post_id"]), on="url", how="left", validate="one_to_one")
    assert len(rows) == len(b2) and rows.text.notna().all()
    rows = rows.reindex(columns=imp.columns, fill_value="").fillna("")
    full = pd.concat([imp, rows])
    assert not full.duplicated(["post_id", "url"]).iloc[len(imp):].any()
    full.to_csv(out / "import_all.csv", index=False, encoding="utf-8-sig")
    print({"batch_rows": len(b1) + len(b2), "import_rows": len(full), "new_rows": len(rows)})


if __name__ == "__main__":
    main()
