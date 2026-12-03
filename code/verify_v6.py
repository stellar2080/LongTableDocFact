# -*- coding: utf-8 -*-
"""全量校验：页数、内容完整性、gold 与源库一致性。"""
import json
import sqlite3
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
M = json.load(open(ROOT / "dataset_v6/manifest.json"))
DOCS = ROOT / "dataset_v6/docs"
GOLD = ROOT / "dataset_v6/gold"


def norm(s):
    return "".join(str(s).split())


def row_fp(row):
    return norm("".join("" if v is None else str(v) for v in row))


def check_doc(doc):
    g = json.load(open(GOLD / (doc["doc_id"] + ".json")))
    rows = g["rows"]
    n = g["n_rows"]
    rpp = g["rows_per_page"]
    errs = []
    for cond in doc["conds"]:
        pdf = DOCS / doc["split"] / doc["doc_id"] / (cond + ".pdf")
        if not pdf.exists():
            errs.append("%s missing" % cond)
            continue
        want = 5 if cond == "P5_header_orphan" else 4
        with fitz.open(pdf) as d:
            if d.page_count != want:
                errs.append("%s pages=%d want=%d" % (cond, d.page_count, want))
                continue
            texts = [norm(p.get_text()) for p in d]
        if cond in ("base", "P1_drop_header", "P2_drop_key", "P6_col_drift"):
            pairs = [(0, 0), (0, min(rpp, n) - 1), (want - 1, n - 1)]
        else:
            pairs = [(1, 0), (want - 1, n - 1)]
        for pi, ri in pairs:
            if ri < 0 or ri >= n:
                continue
            src_row = rows[ri][1:] if cond == "P2_drop_key" else rows[ri]
            vals = [norm(v) for v in src_row if v is not None and len(norm(v)) >= 4]
            if not vals:
                continue
            hit = sum(1 for v in vals if v in texts[pi])
            if hit * 10 < len(vals) * 7:
                errs.append("%s p%d row %d hit %d/%d" % (cond, pi + 1, ri, hit, len(vals)))
    return errs


bad = 0
total_err = 0
for i, doc in enumerate(M["docs"], 1):
    e = check_doc(doc)
    if e:
        bad += 1
        total_err += len(e)
        print("%-42s %s" % (doc["doc_id"], "; ".join(e[:3])))
    if i % 40 == 0:
        print("  [%d/%d] bad=%d" % (i, len(M["docs"]), bad), flush=True)

# gold 与源库再对一次
mism = 0
for doc in M["docs"]:
    g = json.load(open(GOLD / (doc["doc_id"] + ".json")))
    con = sqlite3.connect("file:%s?mode=ro" % doc["db_path"], uri=True)
    try:
        q = 'SELECT %s FROM "%s" LIMIT ? OFFSET ?' % (
            ", ".join('"%s"' % c.replace('"', '""') for c in doc["cols"]),
            doc["table"].replace('"', '""'))
        fresh = con.execute(q, (g["n_rows"], doc["window"]["start"])).fetchall()
    finally:
        con.close()
    if [[None if v is None else str(v) for v in r] for r in fresh] != g["rows"]:
        mism += 1
        print("GOLD != SOURCE", doc["doc_id"])

print("\n%d/%d docs with problems, %d issues" % (bad, len(M["docs"]), total_err))
print("gold vs source mismatches: %d" % mism)
