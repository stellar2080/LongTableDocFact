"""Give every table the pool can draw on a canonical identity, so that the same
logical table cannot end up in two splits under two different uids.

Why this exists
---------------
Two independent sources feed `generate_facts_v2.load_pool()`:

  1. `data/table_pool/table_pool.json` -- tables restored from the OCR documents.
     The *same* underlying WTQ table was used by several documents, so it shows
     up there under different uids (`long_00002.t1`, `long_00003.t2`).
  2. `build_base_tables()` in `generate_facts_sql.py` -- the same WTQ / Spider /
     BIRD tables read straight from `data/raw`.  Their uids look like
     `wtq.table_540`, `car_1.car_names`, `wta_1.players`.

`assign_split()` hashes the uid, so one logical table could land in train, val
and test at once.  Measured on the first version: 33% of test sat on a table
also present in train.

An earlier version of this script only covered source 1.  That left the
direct-read copy of a table as its own identity: `wtq:540` (from OCR) and
`wtq.table_540` (from raw csv) were treated as two different tables, which put
them in different splits -- 758 of 2854 facts (26.6%) touched such a pair, and
82 test facts (24.8%) shared a physical table with train.  This version merges
both sources.

Evidence used, in decreasing strength:
  1. the raw table they were matched back to (see utils/check_provenance.py);
  2. an identical normalised row set;
  3. for direct-read copies: the same column signature plus (same WTQ stem or
     a large row overlap).

The canonical id prefers the raw table name, so it stays readable in a paper.

Output: data/table_pool/table_identity.json  {"map": {uid: canon}}
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POOL = ROOT / "data" / "table_pool" / "table_pool.json"
RAW = ROOT / "data" / "table_pool" / "uid_to_raw.json"
OUT = ROOT / "data" / "table_pool" / "table_identity.json"

ROW_SAMPLE = 400      # rows used for the overlap signature
COL_MIN = 0.60        # column Jaccard needed before looking at rows
ROW_MIN = 0.50        # row Jaccard that proves "same table" without a name hit


def cell(v) -> str:
    s = "" if v is None else str(v)
    for a, b in (("\\n", " "), ("\\r", " "), ("\\t", " "),
                 ("\r", " "), ("\n", " "), ("\t", " ")):
        s = s.replace(a, b)
    s = " ".join(s.split())
    low = s.lower()
    if low in ("nan", "none", "null", "na", "n/a"):
        return ""
    return low.replace(",", "").replace("$", "")


def content_hash(cols, rows) -> str:
    body = "\x1f".join("|".join(cell(c) for c in r) for r in rows)
    head = "|".join(cell(c) for c in cols)
    return hashlib.md5((head + "\x1e" + body).encode("utf-8")).hexdigest()[:16]


def jac(a, b) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def load_direct():
    """Tables read straight from data/raw, via the same function the generator uses."""
    if str(ROOT / "utils") not in sys.path:
        sys.path.insert(0, str(ROOT / "utils"))
    try:
        import generate_facts_sql as G
        return [(n, c, [tuple(r) for r in rs]) for n, c, rs in G.build_base_tables()]
    except Exception as e:                                   # noqa: BLE001
        print(f"[warn] cannot build direct tables ({e}) -- identity covers OCR only")
        return []


def main() -> None:
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    rawmap = json.loads(RAW.read_text(encoding="utf-8")) if RAW.exists() else {}
    ocr = rawmap.get("ocr", {})
    db = rawmap.get("db", {})

    # ---- one list over both sources -------------------------------------
    entries = []                       # (uid, cols, rows, kind)
    for e in pool:
        entries.append((e["uid"], e["cols"], [tuple(r) for r in e["rows"]], "ocr"))
    n_ocr = len(entries)
    for name, cols, rows in load_direct():
        entries.append((name, cols, rows, "direct"))
    n_all = len(entries)

    uf = UF(n_all)
    by_hash = defaultdict(list)
    by_raw = defaultdict(list)
    for i, (uid, cols, rows, kind) in enumerate(entries):
        by_hash[content_hash(cols, rows)].append(i)
        if uid in ocr:
            by_raw["%s:%s" % tuple(ocr[uid])].append(i)
        elif uid in db:
            by_raw["%s:%s" % tuple(db[uid])].append(i)

    for group in list(by_hash.values()) + list(by_raw.values()):
        for j in group[1:]:
            uf.union(group[0], j)

    # ---- direct-read copies: match by column signature ------------------
    # Precompute the signatures once; 184 x 675 comparisons are then cheap.
    sig = []
    for uid, cols, rows, kind in entries:
        sig.append((frozenset(cell(c) for c in cols),
                    set("|".join(cell(c) for c in r) for r in rows[:ROW_SAMPLE])))

    linked = 0
    for i in range(n_ocr, n_all):
        uid = entries[i][0]
        stem = None
        m = re.fullmatch(r"wtq\.table_(\d+)", uid)
        if m:
            stem = m.group(1)
        ci, ri = sig[i]
        best, best_score = None, 0.0
        for j in range(n_ocr):
            uj, cj_sig, rj_sig = entries[j][0], sig[j][0], sig[j][1]
            cj = jac(ci, cj_sig)
            if cj < COL_MIN:
                continue
            name_hit = stem is not None and uj == "wtq:" + stem
            rj = jac(ri, rj_sig)
            if not (name_hit or (cj >= 0.95 and rj >= ROW_MIN)):
                continue
            score = cj + rj + (1.0 if name_hit else 0.0)
            if score > best_score:
                best, best_score = j, score
        if best is not None:
            uf.union(i, best)
            linked += 1

    # ---- canonical ids --------------------------------------------------
    comps = defaultdict(list)
    for i in range(n_all):
        comps[uf.find(i)].append(i)

    mapping = {}
    multi = 0
    for members in comps.values():
        if len(members) > 1:
            multi += 1
        names = []
        for i in members:
            uid = entries[i][0]
            if uid in ocr:
                names.append("%s:%s" % tuple(ocr[uid]))
            elif uid in db:
                names.append("%s:%s" % tuple(db[uid]))
        if names:
            canon = sorted(names)[0]
        else:
            # no provenance hit: prefer a readable direct-read uid, else a hash
            readable = sorted(entries[i][0] for i in members
                              if entries[i][0] not in ocr and entries[i][0] not in db)
            canon = (readable[0] if readable else
                     "h:" + content_hash(entries[members[0]][1], entries[members[0]][2]))
        for i in members:
            mapping[entries[i][0]] = canon

    OUT.write_text(json.dumps({
        "n_uids": n_all,
        "n_uids_ocr": n_ocr,
        "n_uids_direct": n_all - n_ocr,
        "n_canonical": len(comps),
        "merged_groups": multi,
        "direct_linked": linked,
        "map": mapping,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"uids total    : {n_all}  (ocr {n_ocr} + direct {n_all - n_ocr})")
    print(f"canonical     : {len(comps)}")
    print(f"merged groups : {multi}")
    print(f"  via content : {sum(1 for g in by_hash.values() if len(g) > 1)}")
    print(f"  via raw name: {sum(1 for g in by_raw.values() if len(g) > 1)}")
    print(f"direct linked : {linked} / {n_all - n_ocr}")
    print(f"written       : {OUT}")

    sizes = sorted((len(v) for v in comps.values()), reverse=True)
    print(f"largest groups: {sizes[:10]}")


if __name__ == "__main__":
    main()
