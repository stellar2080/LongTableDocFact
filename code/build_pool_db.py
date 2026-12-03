#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a table pool from real SQL databases (SQLite files).

Unlike build_pool_hitab.py this reads the *database* as the ground truth:
columns come from PRAGMA table_info, types are declared by the schema, and no
header hierarchy has to be reconstructed.  That is the whole point of the
switch: the gold structure is authored by someone else and never passes
through our own reconstruction method.

Design notes that are easy to get wrong:

1. **Auto-increment primary keys are dropped.**  A table whose first column is
   INTEGER PRIMARY KEY holds 1,2,3,...  If we render that column, a
   continuation page can be matched by "is the number one larger than the last
   row of the previous page" -- a trivial giveaway that no real PDF offers.
   We drop the column and remember its index in `pk_col` (kept for auditing).
   Tables that fall below `--min-cols` after the drop are skipped.

2. **No caption is synthesised.**  Database tables have no human title, and
   inventing one would re-introduce the "we wrote the label ourselves"
   problem this switch is meant to remove.  `title` stays empty.

3. **Values are stringified.**  SQLite happily stores bytes/blob/mixed types.
   Everything becomes a string the way a PDF would show it: None -> "",
   float -> repr trimmed of trailing zeros, bytes -> hex placeholder.

4. **Column count cap.**  A 48-column table cannot be split into panels
   meaningfully and does not look like a PDF table; default cap is 14.
"""
import argparse
import glob
import json
import os
import sqlite3

NUM_TYPES = ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC")


def sql_str(v):
    """Render one cell the way a PDF page would."""
    if v is None:
        return ""
    if isinstance(v, bytes):
        try:
            return v.decode("utf-8")
        except UnicodeDecodeError:
            return v.hex()
    if isinstance(v, float):
        s = repr(round(v, 6))
        if s.endswith(".0"):
            s = s[:-2]
        return s
    return str(v)


def is_num_type(t):
    t = (t or "").upper()
    return any(k in t for k in NUM_TYPES)


def pick_sqlite_files(root):
    """One file per db_id; prefer the largest when a name repeats."""
    files = sorted(glob.glob(os.path.join(root, "**", "*.sqlite"), recursive=True))
    best = {}
    for f in files:
        dbid = os.path.basename(f)[:-7]
        if dbid not in best or os.path.getsize(f) > os.path.getsize(best[dbid]):
            best[dbid] = f
    return best


def read_table(cur, name, keep_rows):
    """Read at most `keep_rows` rows, but report the real table size.

    Real databases are bimodal: either a handful of rows or tens of
    thousands.  Storing a 1.3e8-row table would blow up the pool file, while
    what a document actually shows is always *a slice* of it -- an annual
    report prints "2023 orders", not the whole table.  So we keep the head as
    the candidate window and remember `n_rows_total` for the write-up.
    """
    q = '"%s"' % name.replace('"', '""')
    info = cur.execute("PRAGMA table_info(%s)" % q).fetchall()
    if not info:
        return None
    n_total = cur.execute("SELECT COUNT(*) FROM %s" % q).fetchone()[0]
    if n_total == 0:
        return None
    cols = [c[1] for c in info]
    types = [c[2] or "" for c in info]
    rows = cur.execute("SELECT * FROM %s LIMIT %d" % (q, int(keep_rows))).fetchall()
    return cols, types, rows, info, n_total


def looks_like_serial(col_vals, n_rows):
    """True when a column is monotone integers with small steps.

    Two things get caught here, and both are free giveaways for the
    continuation task: a declared ``INTEGER PRIMARY KEY`` (1,2,3,...) and a
    plain business id such as ``rating_id`` that happens to arrive sorted
    (827835, 824191, 767676, ...).  The second one is what a "is this the same
    table as the previous page" heuristic would key on, so the column has to
    go even though SQLite never calls it a primary key.
    """
    if n_rows < 20:
        return False
    nums = []
    for v in col_vals:
        if v is None:
            return False
        s = str(v).strip()
        if not s:
            return False
        try:
            f = float(s.replace(",", ""))
        except ValueError:
            return False
        if f != int(f):
            return False
        nums.append(int(f))
    steps = [nums[i + 1] - nums[i] for i in range(len(nums) - 1)]
    if not steps:
        return False
    if not (all(x > 0 for x in steps) or all(x < 0 for x in steps)):
        return False
    med = sorted(abs(x) for x in steps)[len(steps) // 2]
    return med <= 10


def build_one(dbid, path, args, stats):
    out = []
    try:
        con = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
        con.text_factory = lambda b: b.decode("utf-8", "replace")
        cur = con.cursor()
        names = [r[0] for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    except Exception as e:
        stats["db_open_fail"] += 1
        print("  [skip db] %s: %s" % (dbid, e))
        return out

    for tname in names:
        stats["tables_seen"] += 1
        try:
            got = read_table(cur, tname, args.keep_rows)
        except Exception:
            stats["read_fail"] += 1
            continue
        if not got:
            stats["empty"] += 1
            continue
        cols, types, rows, info, n_total = got
        n_rows, n_cols = len(rows), len(cols)

        if n_total < args.min_rows:
            stats["too_short"] += 1
            continue
        if n_rows > args.max_rows:
            rows = rows[:args.max_rows]
            n_rows = len(rows)

        # -- drop monotone integer columns -------------------------------
        # 判据比「声明为 INTEGER 主键」宽：任何严格单调、步长小的整数列
        # 都去掉。实测 spider.sakila 的 rating_id 是 827835, 824191, 767676
        # 这样递减的，SQLite 从不把它叫主键，但续页一眼就能对上。
        mono = [j for j in range(n_cols)
                if looks_like_serial([r[j] for r in rows], n_rows)]
        if mono:
            stats["mono_dropped"] += len(mono)
            stats["tables_with_mono"] += 1
        keep = [j for j in range(n_cols) if j not in set(mono)]

        # names, types and cells must be filtered by the SAME list.  Filtering
        # only the cells (an earlier version did that) renders every value one
        # column to the left of its header: internally consistent -- every
        # downstream check agrees -- but wrong against the source database.
        cols = [cols[j] for j in keep]
        types = [types[j] for j in keep]
        body = [[sql_str(r[j]) for j in keep] for r in rows]

        n_cols2 = len(keep)
        if n_cols2 < args.min_cols:
            stats["too_few_cols"] += 1
            continue
        if n_cols2 > args.max_cols:
            stats["too_many_cols"] += 1
            continue

        n_num = sum(1 for j in range(n_cols2) if is_num_type(types[j]))
        # a column can be typed TEXT yet hold numbers; count those too
        if n_num < args.min_num_cols:
            n_num = 0
            for j in range(n_cols2):
                nz = [row[j] for row in body[:60] if row[j]]
                if not nz:
                    continue
                try:
                    for v in nz:
                        float(v.replace(",", "").replace("%", ""))
                    n_num += 1
                except ValueError:
                    pass
        if n_num < args.min_num_cols:
            stats["no_num_col"] += 1
            continue

        # a fully empty column is noise; drop it and re-check width
        nonempty = [c for c in range(n_cols2)
                    if any(row[c].strip() for row in body)]
        if len(nonempty) < args.min_cols:
            stats["too_many_empty_cols"] += 1
            continue
        if len(nonempty) < n_cols2:
            body = [[row[c] for c in nonempty] for row in body]
            cols = [cols[c] for c in nonempty]
            types = [types[c] for c in nonempty]
            n_cols2 = len(nonempty)

        out.append(dict(
            uid="%s.%s.%s" % (args.tag, dbid, tname),
            src=args.src,
            db=dbid,
            table=tname,
            cols=cols,
            col_types=types,
            rows=body,
            n_rows=n_rows,
            n_rows_total=n_total,
            n_cols=n_cols2,
            n_num_cols=n_num,
            pk_col=(mono[0] if mono else None),
            title="",
            hdr_levels=1,
            hdr_colspan_max=1,
        ))
        stats["kept"] += 1

    con.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dir holding *.sqlite")
    ap.add_argument("--out", default="data/table_pool/pool_db.json")
    ap.add_argument("--tag", default="db", help="prefix written into uid")
    ap.add_argument("--src", default="db",
                    help="src tag; 'db' makes the generator use the DB rules "
                         "(caption = table name, no sibling)")
    ap.add_argument("--min-rows", type=int, default=24)
    ap.add_argument("--max-rows", type=int, default=300,
                    help="rows kept per table; the real size goes to n_rows_total")
    ap.add_argument("--keep-rows", type=int, default=300,
                    help="SQL LIMIT when reading from the database")
    ap.add_argument("--min-cols", type=int, default=3)
    ap.add_argument("--max-cols", type=int, default=14)
    ap.add_argument("--min-num-cols", type=int, default=1)
    ap.add_argument("--only", default="", help="comma list of db ids")
    args = ap.parse_args()

    files = pick_sqlite_files(os.path.expanduser(args.root))
    if args.only:
        want = set(x.strip() for x in args.only.split(",") if x.strip())
        files = {k: v for k, v in files.items() if k in want}

    stats = dict(db=0, tables_seen=0, kept=0, empty=0, too_short=0,
                 too_long=0, too_few_cols=0, too_many_cols=0,
                 too_many_empty_cols=0, no_num_col=0, read_fail=0,
                 pk_dropped=0, mono_dropped=0, tables_with_mono=0,
                 db_open_fail=0)
    pool = []
    for dbid in sorted(files):
        stats["db"] += 1
        pool.extend(build_one(dbid, files[dbid], args, stats))

    pool.sort(key=lambda e: e["uid"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dict(n=len(pool), stats=stats, pool=pool), f,
                  ensure_ascii=False)

    print("dbs           : %d" % stats["db"])
    print("tables seen   : %d" % stats["tables_seen"])
    print("kept          : %d" % stats["kept"])
    print("skipped       : %s" % json.dumps(
        {k: v for k, v in stats.items() if k not in ("db", "tables_seen", "kept")},
        ensure_ascii=False))
    if pool:
        nr = sorted(e["n_rows"] for e in pool)
        nc = sorted(e["n_cols"] for e in pool)
        print("n_rows of kept: median %d p90 %d max %d" %
              (nr[len(nr) // 2], nr[int(len(nr) * 0.9)], nr[-1]))
        print("n_cols of kept: median %d p90 %d max %d" %
              (nc[len(nc) // 2], nc[int(len(nc) * 0.9)], nc[-1]))
    print("-> %s" % args.out)


if __name__ == "__main__":
    main()
