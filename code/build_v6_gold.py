# -*- coding: utf-8 -*-
"""生成 gold：直接对源库 SELECT，不从渲染产物反推。

每张源表一份（8 个条件共用同一段窗口），另附每个条件的 page_map：
  page_map[p] = {page, lo, hi}，Σ(hi-lo) 必须等于 n_rows
"""
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
M = json.load(open(ROOT / "dataset_v6/manifest.json"))
GOLD = ROOT / "dataset_v6/gold"
GOLD.mkdir(parents=True, exist_ok=True)


def fetch(doc):
    con = sqlite3.connect("file:%s?mode=ro" % doc["db_path"], uri=True)
    try:
        q = 'SELECT %s FROM "%s" LIMIT ? OFFSET ?' % (
            ", ".join('"%s"' % c.replace('"', '""') for c in doc["cols"]),
            doc["table"].replace('"', '""'))
        rows = con.execute(q, (doc["window"]["n"], doc["window"]["start"])).fetchall()
        info = con.execute('PRAGMA table_info("%s")' % doc["table"].replace('"', '""')).fetchall()
    finally:
        con.close()
    return rows, info


def layouts(n, rpp):
    """Row ranges per page for every condition. Row count always sums to n."""
    pages = (n + rpp - 1) // rpp
    plain = []
    for i in range(pages):
        lo, hi = i * rpp, min((i + 1) * rpp, n)
        if lo < hi:
            plain.append({"page": i + 1, "lo": lo, "hi": hi})
    out = {"base": plain, "P1_drop_header": plain, "P2_drop_key": plain,
           "P6_col_drift": plain}
    # P5: page 1 carries only the header, data starts on page 2
    p5 = [{"page": 1, "lo": 0, "hi": 0}]
    for i in range(pages):
        lo, hi = i * rpp, min((i + 1) * rpp, n)
        if lo < hi:
            p5.append({"page": i + 2, "lo": lo, "hi": hi})
    out["P5_header_orphan"] = p5
    return out


bad = 0
for i, doc in enumerate(M["docs"], 1):
    rows, info = fetch(doc)
    rpp = int(doc.get("rows_per_page", 31))
    n = min(rpp * 4, len(rows))
    rows = rows[:n]
    order = [r[1] for r in info]
    if [c for c in doc["cols"]] != [c for c in order if c in set(doc["cols"])]:
        bad += 1
        print("COL ORDER MISMATCH", doc["doc_id"])
    lay = layouts(n, rpp)
    for k, v in lay.items():
        pl = v["pages"] if isinstance(v, dict) else v
        if sum(x["hi"] - x["lo"] for x in pl) != n:
            bad += 1
            print("PAGE MAP BAD", doc["doc_id"], k)
    json.dump({
        "doc_id": doc["doc_id"], "uid": doc["uid"], "split": doc["split"],
        "db": doc["db"], "table": doc["table"], "src": doc["src"],
        "cols": doc["cols"], "types": doc["col_types"],
        "window": {"start": doc["window"]["start"], "n": n},
        "rows_per_page": rpp,
        "n_rows": n, "n_cols": len(doc["cols"]),
        "rows": [[None if v is None else str(v) for v in r] for r in rows],
        "layouts": lay,
    }, open(GOLD / (doc["doc_id"] + ".json"), "w"), ensure_ascii=False)
    if i % 30 == 0:
        print("  [%d/%d]" % (i, len(M["docs"])), flush=True)

print("\ngold: %d files, %d problems" % (len(M["docs"]), bad))
rs = sorted(d.get("rows_per_page", 0) for d in M["docs"])
ns = sorted(min(d.get("rows_per_page", 31) * 4, d["window"]["n"]) for d in M["docs"])
print("rpp : min %d  median %d  max %d" % (rs[0], rs[len(rs) // 2], rs[-1]))
print("rows: min %d  median %d  max %d" % (ns[0], ns[len(ns) // 2], ns[-1]))
