#!/usr/bin/env python3
"""Build a table pool from the *real* documents already in the repo.

`data/documents_json/{short,medium,long}/*.json` holds 523 OCR'd documents,
one markdown string per page.  A Wikipedia table that is longer than a page
shows up as a chain of pages that repeat the header -- which means the repo
already contains thousands of real tables *and* their true pagination.

We recover the complete table by stitching a maximal run of consecutive pages
whose tables share exactly the same header, then keep it as one pool entry.
Nothing here is synthetic: the columns, the values and the row order are what
the source document actually had.

    python utils/build_table_pool.py                       # report only
    python utils/build_table_pool.py --out data/table_pool # write pool json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DOCDIR = BASE / "v1" / "data" / "documents_json"   # v1 OCR 语料，2026-10-19 归档到 v1/

SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")


def split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def parse_md_tables(md: str):
    """Yield (cols, rows) for every markdown table in one page."""
    lines = md.splitlines()
    out, i = [], 0
    while i + 1 < len(lines):
        if lines[i].strip().startswith("|") and SEP_RE.match(lines[i + 1]):
            cols = split_row(lines[i])
            n = len(cols)
            rows, j = [], i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                r = split_row(lines[j])
                if len(r) == n and any(r):
                    rows.append(tuple(r))
                j += 1
            if n >= 2 and rows:
                out.append((cols, rows))
            i = j
        else:
            i += 1
    return out


def dedupe_cols(cols):
    seen, out = Counter(), []
    for c in cols:
        c = (c or "").strip() or f"Unnamed: {len(out)}"
        if seen[c]:
            seen[c] += 1
            out.append(f"{c}.{seen[c] - 1}")
        else:
            seen[c] += 1
            out.append(c)
    return out


def norm(cols):
    return tuple(c.strip().lower() for c in cols)


def stitch_document(path: Path):
    """Recover complete tables from the page-level fragments of one document."""
    d = json.load(open(path, encoding="utf-8"))
    pages = [p.get("markdown") or "" for p in d.get("pages", [])]

    # per page: list of table blocks
    per_page = [parse_md_tables(md) for md in pages]

    tables, run = [], None
    for pi, blocks in enumerate(per_page):
        # a stitched run only continues through pages holding exactly one table
        if len(blocks) == 1:
            cols, rows = blocks[0]
            if run is not None and norm(run["cols"]) == norm(cols):
                run["rows"].extend(rows)
                run["pages"].append(pi)
                continue
            if run is not None:
                tables.append(run)
            run = {"cols": cols, "rows": list(rows), "pages": [pi]}
        else:
            if run is not None:
                tables.append(run)
                run = None
            for cols, rows in blocks:
                tables.append({"cols": cols, "rows": list(rows), "pages": [pi]})
    if run is not None:
        tables.append(run)
    return tables


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="directory for table_pool.json")
    ap.add_argument("--min-rows", type=int, default=40)
    ap.add_argument("--min-cols", type=int, default=3)
    ap.add_argument("--max-cols", type=int, default=10)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)

    files = sorted(DOCDIR.glob("*/*.json"))
    pool, stat = [], Counter()
    row_hist, col_hist, span_hist = [], [], []

    for p in files:
        doc_id = p.stem
        try:
            tabs = stitch_document(p)
        except (json.JSONDecodeError, OSError) as e:
            print(f"skip {p}: {e}")
            continue
        n_ok = 0
        for t in tabs:
            cols = dedupe_cols(t["cols"])
            rows = t["rows"]
            n, m = len(rows), len(cols)
            stat["tables_total"] += 1
            stat[f"span_{min(len(t['pages']), 9)}"] += 1
            if n < a.min_rows:
                stat["drop_short"] += 1
                continue
            if not (a.min_cols <= m <= a.max_cols):
                stat["drop_width"] += 1
                continue
            # a table whose first column is not a key cannot be navigated
            uniq = len({r[0] for r in rows if r[0]})
            if uniq < max(3, n * 0.5):
                stat["drop_nokey"] += 1
                continue
            uid = f"{doc_id}.t{n_ok + 1}"
            pool.append({
                "uid": uid,
                "doc": doc_id,
                "pages": t["pages"],
                "cols": cols,
                "rows": rows,
                "n_rows": n,
            })
            row_hist.append(n)
            col_hist.append(m)
            span_hist.append(len(t["pages"]))
            n_ok += 1
        if n_ok:
            stat["docs_with_pool"] += 1

    print(f"documents        : {len(files)}")
    print(f"tables parsed    : {stat['tables_total']}")
    print(f"pool entries     : {len(pool)}   (from {stat['docs_with_pool']} docs)")
    print(f"dropped          : short={stat['drop_short']} width={stat['drop_width']} "
          f"nokey={stat['drop_nokey']}")
    if row_hist:
        print(f"rows/table       : median={statistics.median(row_hist):.0f} "
              f"p90={sorted(row_hist)[int(len(row_hist) * .9)]} max={max(row_hist)}")
        print(f"cols/table       : median={statistics.median(col_hist):.0f} "
              f"max={max(col_hist)}")
        print(f"pages spanned    : median={statistics.median(span_hist):.0f} "
              f"max={max(span_hist)}  (>=2 pages: {sum(1 for s in span_hist if s >= 2)})")
        print(f"rows>=120        : {sum(1 for r in row_hist if r >= 120)}")
        print(f"rows>=200        : {sum(1 for r in row_hist if r >= 200)}")
        print(f"cols>=6          : {sum(1 for c in col_hist if c >= 6)}")
    if a.verbose:
        for e in pool[:3]:
            print("\n---", e["uid"], f"{e['n_rows']}x{len(e['cols'])}", e["cols"])
            for r in e["rows"][:2]:
                print("   ", r)

    if a.out:
        outdir = Path(a.out)
        if not outdir.is_absolute():
            outdir = BASE / outdir
        outdir.mkdir(parents=True, exist_ok=True)
        with open(outdir / "table_pool.json", "w", encoding="utf-8") as fh:
            json.dump(pool, fh, ensure_ascii=False)
        print(f"\nwrote {outdir / 'table_pool.json'}  ({len(pool)} tables)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
