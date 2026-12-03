"""Where do the v2 tables actually come from, and do the two channels overlap?

Channel A: tables restored from the 523 OCR documents (data/table_pool).
Channel B: tables read straight from data/raw/{csv,sqlite} (WTQ / Spider / BIRD).

Both channels ultimately draw on the same three public corpora, so the same
logical table can appear in both.  If it does, the table pool is double counted
and -- worse -- a table can sit in train through one channel and in test
through the other, which the uid-based split check would not notice.

Read-only: opens sqlite with immutable=1 and never writes anything.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
POOL = ROOT / "data" / "table_pool" / "table_pool.json"

_WS = re.compile(r"\s+")
_NUM = re.compile(r"^[\(\-]?\$?\d[\d,\.]*\)?$")


def norm_cell(v) -> str:
    s = "" if v is None else str(v)
    s = s.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ")
    s = s.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    s = _WS.sub(" ", s).strip()
    low = s.lower()
    if low in ("nan", "none", "null", "na", "n/a"):
        return ""
    # "1,234" and "1234" are the same number; OCR also splits "6 0" into two chars
    stripped = s.replace(",", "").replace(" ", "")
    if _NUM.match(s) and stripped not in ("", "-"):
        return stripped.lstrip("$").rstrip(")")
    return low


def norm_rows(cols, rows) -> tuple[tuple[str, ...], ...]:
    out = set()
    for r in rows:
        vals = [norm_cell(v) for v in r]
        if not any(vals):
            continue
        out.add(tuple(vals))
    return tuple(sorted(out))


def read_sqlite(path: Path):
    try:
        con = sqlite3.connect(f"file:{path}?immutable=1", uri=True)
    except Exception:
        return
    try:
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")]
    except Exception:
        con.close()
        return
    for t in names:
        try:
            cur = con.execute(f'SELECT * FROM "{t}"')
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        except Exception:
            continue
        yield t, cols, rows
    con.close()


def read_csv_table(path: Path):
    try:
        with open(path, encoding="utf-8", errors="ignore", newline="") as fh:
            r = list(csv.reader(fh))
    except Exception:
        return None
    if len(r) < 3:
        return None
    return r[0], r[1:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-rows", type=int, default=8)
    ap.add_argument("--match", type=float, default=0.5,
                    help="row-set Jaccard needed to call it the same table")
    args = ap.parse_args()

    raw_tables = []           # (source, name, ncols, rowsig)
    row_index = defaultdict(set)

    def add(src, name, cols, rows):
        if not (2 <= len(cols) <= 14) or len(rows) < args.min_rows:
            return
        sig = norm_rows(cols, rows)
        if len(sig) < args.min_rows:
            return
        idx = len(raw_tables)
        raw_tables.append(dict(src=src, name=name, ncols=len(cols), sig=sig,
                               nrows=len(sig)))
        for r in sig:
            row_index[(len(cols), r)].add(idx)

    for p in sorted((RAW / "sqlite" / "database").glob("*/*.sqlite")):
        for t, cols, rows in read_sqlite(p):
            add("spider", f"{p.parent.name}.{t}", cols, rows)
    for p in sorted((RAW / "sqlite" / "dev_databases").glob("*/*.sqlite")):
        for t, cols, rows in read_sqlite(p):
            add("bird", f"{p.parent.name}.{t}", cols, rows)
    for p in sorted((RAW / "csv").rglob("*.csv")):
        r = read_csv_table(p)
        if r:
            add("wtq", p.stem, r[0], r[1])

    print(f"raw tables indexed: {len(raw_tables)}  "
          f"{dict(Counter(t['src'] for t in raw_tables))}")

    pool = json.loads(POOL.read_text(encoding="utf-8"))
    hits = Counter()
    dup_names = []
    unmatched = []
    for e in pool:
        cols = e["cols"]
        sig = norm_rows(cols, e["rows"])
        cand = Counter()
        for r in sig:
            for idx in row_index.get((len(cols), r), ()):
                cand[idx] += 1
        best, score = None, 0.0
        for idx, inter in cand.items():
            other = raw_tables[idx]["sig"]
            j = inter / (len(sig) + len(other) - inter)
            if j > score:
                best, score = idx, j
        if best is not None and score >= args.match:
            t = raw_tables[best]
            hits[t["src"]] += 1
            dup_names.append((e["uid"], t["src"], t["name"], round(score, 2),
                              len(sig), t["nrows"]))
        else:
            unmatched.append((e["uid"], len(sig),
                              raw_tables[best]["src"] if best else None,
                              round(score, 2)))

    print(f"\nproxy tables: {len(pool)}")
    print(f"  matched back to a raw table: {sum(hits.values())}  {dict(hits)}")
    print(f"  no match at Jaccard>={args.match}: {len(unmatched)}")

    print("\nsample matches (pool uid -> raw source.name, Jaccard):")
    for row in dup_names[:10]:
        print("  ", row)

    print("\nsample unmatched:")
    for row in unmatched[:10]:
        print("  ", row)

    # exact-duplicate rows inside the pool itself
    seen = Counter()
    for e in pool:
        seen[(len(e["cols"]), norm_rows(e["cols"], e["rows"]))] += 1
    inner = sum(v - 1 for v in seen.values() if v > 1)
    print(f"\nidentical tables inside the pool: {inner}")

    # ------------------------------------------------------------------
    # does the *final* usable pool use the same logical table twice?
    # channel A: restored from OCR   channel B: read straight from raw
    # ------------------------------------------------------------------
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from generate_facts_v2 import load_pool

    final = load_pool(24)
    by_uid = {e["uid"]: e for e in final}
    print(f"\nfinal usable pool: {len(final)}  "
          f"{dict(Counter(e['src'] for e in final))}")

    ocr_uids = [e["uid"] for e in final if e["src"] == "wiki"]
    raw_of_ocr = {}
    for uid, src, name, score, _, _ in dup_names:
        raw_of_ocr[uid] = (src, name)

    def db_uid_to_raw(uid: str) -> tuple[str, str] | None:
        if uid.startswith("wtq.table_"):
            return ("wtq", uid[len("wtq.table_"):])
        if "." in uid:
            src = "bird" if uid.split(".")[0] in BIRD_DBS else "spider"
            return (src, uid)
        return None

    BIRD_DBS = {p.parent.name for p in
                (RAW / "sqlite" / "dev_databases").glob("*/*.sqlite")}

    db_uids = [e["uid"] for e in final if e["src"] == "db"]
    db_raw = {u: db_uid_to_raw(u) for u in db_uids}

    cross = [(u, db_raw[u], raw_of_ocr.get(u2))
             for u in db_uids
             for u2 in ocr_uids
             if db_raw[u] and db_raw[u] == raw_of_ocr.get(u2)]

    print(f"  OCR channel: {len(ocr_uids)} | direct channel: {len(db_uids)}")
    print(f"  same logical table in BOTH channels: {len(cross)}")
    dump = ROOT / "data" / "table_pool" / "uid_to_raw.json"
    dump.write_text(json.dumps({
        "ocr": {k: list(v) for k, v in raw_of_ocr.items()},
        "db": {k: list(v) for k, v in db_raw.items() if v},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  mapping dumped to {dump}")
    for row in cross[:12]:
        print("   ", row)

    # split leakage by content rather than by uid string
    facts_path = ROOT / "dataset_sql_v2" / "facts.json"
    if facts_path.exists():
        facts = json.loads(facts_path.read_text(encoding="utf-8"))
        alias = {}
        for u in db_uids:
            if db_raw[u]:
                alias[u] = db_raw[u]
        for u in ocr_uids:
            if u in raw_of_ocr:
                alias[u] = raw_of_ocr[u]
        split_of = {}
        leak = Counter()
        for f in facts:
            a = f["source"]["table"]
            key = alias.get(a, ("uid", a))
            split_of.setdefault(key, set()).add(f["split"])
        bad = {k: v for k, v in split_of.items() if len(v) > 1}
        print(f"\n  anchor groups spanning >1 split (content level): {len(bad)}")

        by_key = Counter()
        for f in facts:
            a = f["source"]["table"]
            by_key[(alias.get(a, ("uid", a)), f["split"])] += 1
        tot = Counter(f["split"] for f in facts)
        print(f"  facts per split: {dict(tot)}")
        print("\n  leaking groups, fact counts per split:")
        for k, v in sorted(bad.items(), key=lambda kv: -sum(
                by_key[(kv[0], s)] for s in kv[1])):
            per = {s: by_key[(k, s)] for s in sorted(v)}
            print(f"    {k}  {per}  total={sum(per.values())}")

        train_keys = {k for k, v in split_of.items() if "train" in v}
        for sp in ("val", "test"):
            hit = sum(c for (k, s), c in by_key.items()
                      if s == sp and k in train_keys)
            if tot[sp]:
                print(f"\n  {sp}: {hit}/{tot[sp]} samples on a table that also "
                      f"appears in train ({hit / tot[sp]:.2%})")


if __name__ == "__main__":
    main()
