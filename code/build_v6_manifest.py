# -*- coding: utf-8 -*-
"""v6 选表清单：筛选 -> 内容体量筛 -> 每库限流 -> 按库切分 -> 定连续窗口。

输出 dataset_v6/manifest.json，内含每张源表的：
  db_path / table / cols / window{start,n} / split
渲染器与 gold 生成器都只读这一份，保证三者同源。

筛掉「格子装散文」的表是必要的：一段 2000 字符的文本放进单元格，一页只
放得下 6 行，根本跨不成多页，也谈不上列宽漂移 / 表头重印 —— 那不是报表。

用法：python utils/build_v6_manifest.py
"""
import json
import random
import sqlite3
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_v6 import (FONT_LADDER, LANDSCAPE_W, MARGIN_LR, PORTRAIT_W,   # noqa: E402
                       layout_for, need_sum)

ROOT = Path(__file__).resolve().parent.parent
POOL = ROOT / "data/table_pool/pool_db.json"
OUT_DIR = ROOT / "dataset_v6"
MANIFEST = OUT_DIR / "manifest.json"

BIRD_ROOT = Path.home() / "data/bird/train_databases"
SPIDER_ROOT = Path.home() / "data/spider/spider_data"

MIN_ROWS = 136          # 4 pages x 34 rows/page
MIN_COLS = 4            # P6 drift / P8 spillover need width
MAX_COLS = 10           # >10 columns squeeze titles into vertical letter stacks
MAX_CELL = 50           # a cell holding prose is not a report table
CAP_PER_DB = 10         # one schema must not dominate
WIN = 136               # rows per document
SEED = 20261021
CONDS = ["base", "P1_drop_header", "P2_drop_key",
         "P5_header_orphan", "P6_col_drift"]


def resolve_db(e):
    db = e["db"]
    if e["uid"].startswith("bird."):
        cands = [BIRD_ROOT / db / (db + ".sqlite"),
                 Path.home() / "data/bird/dev_databases" / db / (db + ".sqlite")]
    else:
        cands = [SPIDER_ROOT / "database" / db / (db + ".sqlite"),
                 SPIDER_ROOT / "test_database" / db / (db + ".sqlite")]
    for p in cands:
        if p.exists():
            return p
    return None


def doc_id_of(e):
    return e["uid"].replace(".", "_")


def probe_table(path, table, cols, win, start):
    con = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
    try:
        q = 'SELECT %s FROM "%s"' % (
            ", ".join('"%s"' % c.replace('"', '""') for c in cols),
            table.replace('"', '""'))
        rows = con.execute(q + " LIMIT ? OFFSET ?", (win, start)).fetchall()
        n_total = con.execute('SELECT COUNT(*) FROM "%s"' % table.replace('"', '""')).fetchone()[0]
    finally:
        con.close()
    return rows, n_total


def main():
    pool = json.load(open(POOL))["pool"]

    # --- stage 1: shape filter ---
    shaped = []
    no_db = []
    for e in pool:
        if (e["n_rows"] < MIN_ROWS or e["n_cols"] < MIN_COLS
                or e["n_cols"] > MAX_COLS):
            continue
        p = resolve_db(e)
        if p is None:
            no_db.append(e["uid"])
            continue
        shaped.append((e, p))
    print("pool %d -> rows>=%d, %d<=cols<=%d : %d candidates (%d db files missing)"
          % (len(pool), MIN_ROWS, MIN_COLS, MAX_COLS, len(shaped), len(no_db)))

    # --- stage 2: content bulk filter + width feasibility (needs the window) ---
    cands, too_long, too_wide, broken = [], [], [], []
    for e, p in shaped:
        n = e["n_rows"]
        start = random.Random(SEED + zlib.crc32(e["uid"].encode())).randint(0, n - WIN)
        try:
            rows, n_total = probe_table(p, e["table"], e["cols"], WIN, start)
        except Exception as exc:                                  # noqa: BLE001
            broken.append((e["uid"], "%s: %s" % (type(exc).__name__, exc)))
            continue
        if len(rows) != WIN:
            broken.append((e["uid"], "window %d != %d" % (len(rows), WIN)))
            continue
        mx = max((len(str(v)) for r in rows for v in r if v is not None), default=0)
        if mx > MAX_CELL:
            too_long.append((e["uid"], mx))
            continue
        # width feasibility: every cell must fit its column at the smallest
        # allowed font, otherwise overflow:hidden silently eats content
        orient, fs = layout_for(e["n_cols"], e["cols"], rows)
        av = (LANDSCAPE_W if orient == "l" else PORTRAIT_W) - 2 * MARGIN_LR
        need_min = need_sum(e["cols"], rows, FONT_LADDER[-1])
        if need_min > av:
            too_wide.append((e["uid"], need_min, av))
            continue
        cands.append({"e": e, "p": p, "start": start, "maxlen": mx,
                      "n_total": n_total, "rows": rows,
                      "orient": orient, "font_pt": fs})
    print("content filter MAX_CELL<=%d : %d kept, %d too long, %d too wide, %d broken"
          % (MAX_CELL, len(cands), len(too_long), len(too_wide), len(broken)))
    if too_long:
        print("  dropped sample:",
              ", ".join("%s(%d)" % (u, m) for u, m in too_long[:5]))
    if too_wide:
        print("  too wide sample:",
              ", ".join("%s(%.0f>%.0fmm)" % (u, a, b) for u, a, b in too_wide[:5]))

    # --- stage 3: per-db cap, widest first ---
    cands.sort(key=lambda c: (-c["e"]["n_cols"], -c["e"]["n_rows"], c["e"]["uid"]))
    seen, kept = Counter(), []
    for c in cands:
        if seen[c["e"]["db"]] < CAP_PER_DB:
            seen[c["e"]["db"]] += 1
            kept.append(c)
    print("cap %d/db : %d tables over %d dbs" % (CAP_PER_DB, len(kept), len(seen)))

    # --- stage 4: db-disjoint split ---
    by_db = defaultdict(list)
    for c in kept:
        by_db[c["e"]["db"]].append(c)
    dbs = sorted(by_db, key=lambda d: (-len(by_db[d]), d))
    rng = random.Random(SEED)
    rng.shuffle(dbs)
    dbs.sort(key=lambda d: -len(by_db[d]))
    target = len(kept)
    budget = {"train": int(target * .60), "val": int(target * .15)}
    budget["test"] = target - budget["train"] - budget["val"]
    assign = {"train": [], "val": [], "test": []}
    for d in dbs:
        cur = {s: sum(len(by_db[x]) for x in assign[s]) for s in assign}
        best = max(assign, key=lambda s: (budget[s] - cur[s]) / max(budget[s], 1))
        assign[best].append(d)

    # --- stage 5: manifest ---
    docs = []
    for split in ("train", "val", "test"):
        for d in assign[split]:
            for c in by_db[d]:
                e = c["e"]
                docs.append({
                    "doc_id": doc_id_of(e),
                    "uid": e["uid"],
                    "split": split,
                    "src": e["uid"].split(".")[0],
                    "db": e["db"],
                    "table": e["table"],
                    "db_path": str(c["p"]),
                    "cols": list(e["cols"]),
                    "col_types": list(e["col_types"]),
                    "n_cols": e["n_cols"],
                    "n_rows_total": c["n_total"],
                    "orient": c["orient"],
                    "font_pt": c["font_pt"],
                    "window": {"start": c["start"], "n": WIN},
                    "max_cell_len": c["maxlen"],
                    "title": e.get("title") or "",
                    "conds": CONDS,
                })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json.dump({
        "meta": {
            "version": "v6", "pages_per_doc": 4, "rows_per_page": 34,
            "rows_per_doc": WIN, "min_rows": MIN_ROWS, "min_cols": MIN_COLS,
            "max_cols": MAX_COLS, "max_cell": MAX_CELL, "cap_per_db": CAP_PER_DB,
            "font_ladder": list(FONT_LADDER), "seed": SEED, "conds": CONDS,
            "n_tables": len(docs), "n_rendered": len(docs) * len(CONDS),
        },
        "docs": docs,
    }, open(MANIFEST, "w"), ensure_ascii=False, indent=1)

    print("\nwrote %s" % MANIFEST)
    print("tables %d -> rendered %d (x%d)" % (len(docs), len(docs) * len(CONDS), len(CONDS)))
    for split in ("train", "val", "test"):
        n = sum(1 for x in docs if x["split"] == split)
        ndb = len({x["db"] for x in docs if x["split"] == split})
        print("  %-5s : %3d tables / %2d dbs / %4d docs" % (split, n, ndb, n * len(CONDS)))
    print("src :", dict(Counter(x["src"] for x in docs)))
    print("cols:", dict(sorted(Counter(x["n_cols"] for x in docs).items())))
    print("dbs :", len({x["db"] for x in docs}))
    if broken:
        print("\nBROKEN %d" % len(broken))
        for u, msg in broken[:5]:
            print("  %-40s %s" % (u, msg))


if __name__ == "__main__":
    main()
