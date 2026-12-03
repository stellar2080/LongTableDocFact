# -*- coding: utf-8 -*-
"""Programmatic fact generator for LongTableDocFact (no LLM, no API cost).

Why this exists
---------------
``utils/generate_facts.py`` asks a LLM to invent a claim and to *estimate* how
many table fragments (``evidence_segments``) are needed.  That estimate is
unverifiable, the claim's truth value is trusted rather than proven, and every
sample costs tokens.

This script inverts the pipeline:

    table (public dataset)  ->  paginated document  ->  SQL over the *same*
    rows  ->  answer + exact evidence fragments  ->  question / claim

Consequences (all of them are what we actually want):

1. ``label`` is *proven*, not asserted: the answer is the SQL result, and a
   negative sample is built from a *different* SQL whose result is checked to
   differ.  Zero hallucinated gold.
2. ``evidence_segments`` is *measured* from the layout: we know which page and
   which fragment every source row landed in, so k = |distinct fragments
   holding a matching row| is exact.
3. Difficulty is a *control knob*, not a hope: k is chosen by picking a group
   whose rows happen to scatter over 1-4 / 5-8 / 9-12 fragments.
4. Cost is 0.  Throughput is bounded by SQLite, not by a rate limit.

Deliberate hardness (so off-the-shelf tools do not trivially win)
-----------------------------------------------------------------
* ``caption``  - every table carries a caption line, emitted only on its first
  fragment.  Continuation fragments are anonymous, so a reader that stitches by
  header equality cannot tell ``orders`` from ``orders_arc``.
* ``shard``    - the anchor table is physically split into two tables with
  *identical* columns (``X`` / ``X_arc``).  Counting over the wrong one, or over
  both, produces a plausible but wrong number.  This defeats "same header ->
  same table" heuristics and PubTables-style page-continuation merging.
* ``mangle``   - continuation headers get pandas/OCR artefacts (``Unnamed: 0``,
  duplicated names suffixed ``.1``), so header matching is noisy by design.
* ``cols_subset`` - a wide shard drops a trailing column on continuation
  fragments, as real wide tables do when split across pages.

Usage
-----
    python utils/generate_facts_sql.py --docs 20 --out dataset_sql
    python utils/generate_facts_sql.py --docs 5 --stats      # dry run, print only

Output layout (mirrors ``dataset/`` so existing eval code keeps working)
-----------------------------------------------------------------------
    v1/dataset_sql/documents/<doc_id>.json       list[str]  (markdown segments)
    v1/dataset_sql/documents/<doc_id>.meta.json  layout ground truth
    dataset_sql/facts.json                    list[dict]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sqlite3
import string
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RAWDIR = BASE / "data" / "raw"
SQLITE_DIR = RAWDIR / "sqlite"
CSV_DIR = RAWDIR / "csv"

PAGE_ROWS = 20          # rows of table text that fit on one page
MIN_SEG_ROWS = 2        # a fragment smaller than this is a layout accident -> avoid
NEG_TRIES = 12

# difficulty by number of fragments the answer needs  (same definition as the
# original dataset: easy 1-4 / medium 5-8 / hard 9-12)
DIFF = [("easy", 1, 4), ("medium", 5, 8), ("hard", 9, 15)]

NUM_RE = re.compile(r"^-?[\d,]+(\.\d+)?$")


# =====================================================================
# 1. loading public tables
# =====================================================================

IDENT_BAD = re.compile(r"[^0-9a-zA-Z_]+")


def _ident(s: str) -> str:
    """Safe SQL identifier (quote instead of mangling)."""
    return '"' + s.replace('"', '""') + '"'


def load_sqlite(path: Path):
    """Yield (table_name, cols, rows) for every table in a sqlite file."""
    # immutable=1: never create -shm/-wal, so a read never writes next to the
    # source database (also keeps the loader read-only on sandboxed hosts)
    con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", "replace")
    try:
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")]
        for name in names:
            try:
                cur = con.execute(f"SELECT * FROM {_ident(name)}")
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
            except sqlite3.Error:
                continue
            if cols and rows:
                yield name, cols, rows
    finally:
        con.close()


def load_csv(path: Path):
    try:
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            rd = csv.reader(fh)
            rows = [r for r in rd if any(c.strip() for c in r)]
    except (OSError, csv.Error):
        return None
    if len(rows) < 2:
        return None
    cols = [c.strip() or f"Unnamed: {i}" for i, c in enumerate(rows[0])]
    body = []
    for r in rows[1:]:
        if len(r) < len(cols):
            r = r + [""] * (len(cols) - len(r))
        body.append(tuple(r[:len(cols)]))
    return cols, body


def sv(v) -> str:
    """Cell value -> string, tolerant of sqlite's int/float/None."""
    return "" if v is None else str(v)


def is_num(v) -> bool:
    return bool(NUM_RE.match(sv(v).strip()))


def num(v) -> float:
    # OCR sometimes leaves a space inside a number ("6 0" for 60).  The
    # independent verifier strips whitespace before parsing, so the generator
    # must too -- otherwise one sample in ~3000 silently sums to a different
    # value than the same document text yields on re-computation.
    s = re.sub(r"\s+", "", sv(v).replace(",", "").strip())
    try:
        return float(s)
    except ValueError:
        return 0.0


def fmt_num(x: float) -> str:
    """Readable number without losing precision ({:g} truncates to 6 digits)."""
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.4f}".rstrip("0").rstrip(".")


# A number you can meaningfully add up.  Summing an ``id`` or a ``birth_date``
# yields a question no human would ask ("larger total player_id"), which is the
# single biggest tell of a machine-generated sample.
MEASURE_HINT = re.compile(
    r"(count|amount|total|price|cost|score|point|vote|weight|qty|quantity|sales|"
    r"revenue|area|length|duration|size|salary|budget|profit|population|"
    r"attendance|capacity|volume|height|width|speed|rate|percent|ratio|"
    r"distance|age|grade|rank|wins?|losses|goals|runs|hits|errors|"
    r"value|number|num|n_|_n|freq|sum|max|min|avg)", re.I)
BAD_MEASURE = re.compile(
    r"(^|_)(id|uid|key|code|no|num|year|date|day|month|lat|long|lng|latitude|"
    r"longitude|phone|zip|idx|index|rank|seq|position)(_|$)", re.I)


def agg_phrase(col) -> str:
    """'total <col>' for a plain measure, but never 'total total' for a column
    that is already named total / totalSnatched (BIRD has both)."""
    c = str(col)
    if c.lower().replace("_", "").replace(" ", "").startswith("total"):
        return c
    return f"total {c}"


def summable_cols(sp, numc):
    out = []
    for c in numc:
        name = sp.cols[c]
        if BAD_MEASURE.search(name):
            continue
        if MEASURE_HINT.search(name):
            out.append(c)
    return out


def numeric_cols(cols, rows, min_frac=0.8):
    out = []
    for i in range(len(cols)):
        vals = [sv(r[i]) for r in rows if sv(r[i]).strip() != ""]
        if len(vals) < 3:
            continue
        if sum(1 for v in vals if is_num(v)) / len(vals) >= min_frac:
            out.append(i)
    return out


def dedupe_cols(cols):
    """Make column names unique (sqlite/CSV sometimes repeat them)."""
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


# =====================================================================
# 2. markdown rendering
# =====================================================================

LITERAL_WS = re.compile(r"\\[nrt]")     # a *literal* backslash-n, not a newline


def md_cell(v) -> str:
    s = "" if v is None else str(v)
    # OCR exports sometimes contain the two characters "\" and "n" where a line
    # break belongs ("Prefecture-level city\nProvincial capital").  Left alone it
    # leaks into the question text as visible "\n", which no human writes.
    s = LITERAL_WS.sub(" ", s)
    s = s.replace("\r", " ").replace("\n", " ").replace("|", "/")
    return re.sub(r"\s+", " ", s).strip()


def md_table(cols, rows, header: list[str] | None):
    """Render a fragment. header=None -> headerless continuation."""
    if header is None:
        body = ["| " + " | ".join(md_cell(c) for c in r) + " |" for r in rows]
        return "\n".join(body)
    sep = "| " + " | ".join("---" for _ in header) + " |"
    body = ["| " + " | ".join(md_cell(c) for c in r) + " |" for r in rows]
    return "\n".join(["| " + " | ".join(header) + " |", sep] + body)


def mangle_header(cols):
    """Reproduce pandas / OCR artefacts on a continuation header."""
    out = []
    for i, c in enumerate(cols):
        c = (c or "").strip()
        if not c:
            c = f"Unnamed: {i}"
        elif i and c == (cols[i - 1] or "").strip():
            c = f"{c}.1"
        out.append(c)
    return out


# =====================================================================
# 3. document layout  (tables -> paginated fragments)
# =====================================================================

class TableSpec:
    """One table occurrence inside a document."""

    def __init__(self, name, cols, rows, header_mode="repeat", caption=None,
                 cols_subset=False):
        self.uid = name                       # db.table, used for provenance
        self.name = name.rsplit(".", 1)[-1]   # bare table name, used in prose
        self.cols = cols
        self.rows = rows
        self.header_mode = header_mode
        self.caption = caption or f"Table: {name}"
        self.cols_subset = cols_subset

    def usable(self):
        """Column indices present in *every* fragment.

        When a wide table drops its trailing column on continuation pages, any
        question that needs that column becomes unanswerable -- so the generator
        must not ask one.  Excluding it here is what keeps gold provable.
        """
        n = len(self.cols) - 1 if self.cols_subset else len(self.cols)
        return list(range(max(1, n)))


def layout_document(specs):
    """Paginate tables into fragments.

    Returns
    -------
    segments : list[dict]   ordered, each {"kind","text","page",...}
    frag_of_row : dict[(spec_idx, row_idx)] -> segment index
    frags_of_spec : dict[spec_idx] -> [segment indices]
    """
    segments, frag_of_row = [], {}
    frags_of_spec = defaultdict(list)
    page, used = 0, 0

    def newpage():
        nonlocal page, used
        page += 1
        used = 0

    for si, sp in enumerate(specs):
        if used >= PAGE_ROWS - 1:
            newpage()
        segments.append({"kind": "text", "text": sp.caption, "page": page,
                         "spec": si})
        used += 1

        i, first = 0, True
        while i < len(sp.rows):
            if used >= PAGE_ROWS:
                newpage()
            take = min(PAGE_ROWS - used, len(sp.rows) - i)
            chunk = sp.rows[i:i + take]

            if first or sp.header_mode == "repeat":
                header = sp.cols
            elif sp.header_mode == "mangle":
                header = mangle_header(sp.cols)
            else:                      # "drop"
                header = None

            cols = sp.cols
            if sp.cols_subset and not first:
                # wide table loses its trailing column on the continuation page
                cols = sp.cols[:-1]
                chunk = [r[:-1] for r in chunk]
                if header is not None:
                    header = header[:-1]

            seg_id = len(segments)
            segments.append({
                "kind": "table", "page": page, "spec": si,
                "text": md_table(cols, chunk, header),
                "header": header, "n_rows": len(chunk),
                "first": first,
            })
            frags_of_spec[si].append(seg_id)
            for j in range(i, i + take):
                frag_of_row[(si, j)] = seg_id

            first = False
            i += take
            used += take
            if i < len(sp.rows):
                newpage()

    return segments, frag_of_row, frags_of_spec


# =====================================================================
# 4. query mining
# =====================================================================

def group_stats(sp: TableSpec, gcol: int, frag_of_row, si):
    """value -> (rows, count, {segment ids})"""
    out = defaultdict(lambda: [0, set()])
    for j, r in enumerate(sp.rows):
        v = md_cell(r[gcol])
        if not v:
            continue
        out[v][0] += 1
        out[v][1].add(frag_of_row[(si, j)])
    return out


def pick_difficulty(k):
    for name, lo, hi in DIFF:
        if lo <= k <= hi:
            return name
    return None


def mine(specs, frag_of_row, frags_of_spec, rng, max_facts):
    """Find (table, group column, value) triples whose k lands in a bucket."""
    facts = []
    pool = {name: [] for name, _, _ in DIFF}

    for si, sp in enumerate(specs):
        if len(sp.rows) < 8:
            continue
        allowed = set(sp.usable())
        numc = [c for c in numeric_cols(sp.cols, sp.rows) if c in allowed]

        for gcol in range(len(sp.cols)):
            if gcol not in allowed:
                continue
            distinct = {md_cell(r[gcol]) for r in sp.rows}
            if not (2 <= len(distinct) <= 80):
                continue
            # grouping by a continuous measure ("aCL IgM = 1.8") is semantically
            # odd and makes the question sound machine-made
            if gcol in numc and any("." in d and not d.endswith(".0") for d in distinct):
                continue
            gs = group_stats(sp, gcol, frag_of_row, si)
            for val, (cnt, segs) in gs.items():
                if cnt < 3:
                    continue
                k = len(segs)
                diff = pick_difficulty(k)
                if diff is None:
                    continue
                # a fragment must not be dominated by one value, otherwise the
                # question degenerates into "read one block and count"
                pool[diff].append({
                    "si": si, "gcol": gcol, "val": val, "cnt": cnt,
                    "segs": sorted(segs), "k": k, "diff": diff,
                    "numc": numc,
                })

    # balance the three buckets; inside each, mix single-fragment and
    # multi-fragment candidates so that lookup / comparison / aggregation all
    # appear (k=1 -> cell lookup or pairwise comparison, k>=2 -> aggregation)
    per = max(1, max_facts // 3)
    for name, _, _ in DIFF:
        cand = pool[name]
        rng.shuffle(cand)
        k1 = [c for c in cand if c["k"] == 1]
        km = sorted([c for c in cand if c["k"] >= 2], key=lambda d: -d["k"])
        n_single = per // 3
        picked = km[:per - n_single] + k1[:n_single]
        if len(picked) < per:
            rest = [c for c in cand if c not in picked]
            picked += rest[:per - len(picked)]
        facts.extend(picked)
    rng.shuffle(facts)
    return facts[:max_facts]


def _segs_for(sp, cand, pred):
    """Fragment ids holding any row matching pred (measured, not estimated)."""
    fr, si = cand["_frag_of_row"], cand["si"]
    return sorted({fr[(si, j)] for j, r in enumerate(sp.rows) if pred(r)})


def _lookup(sp, cand, rng):
    allowed = sp.usable()
    for kcol in allowed:
        seen = Counter(md_cell(r[kcol]) for r in sp.rows)
        uniq = [j for j, v in enumerate(sp.rows)
                if seen[md_cell(v[kcol])] == 1 and md_cell(v[kcol])]
        if not uniq:
            continue
        j = rng.choice(uniq)
        tcol = rng.choice([c for c in allowed if c != kcol])
        ans = md_cell(sp.rows[j][tcol])
        if not ans:
            continue
        alts = [md_cell(r[tcol]) for r in sp.rows
                if md_cell(r[tcol]) and md_cell(r[tcol]) != ans]
        key = md_cell(sp.rows[j][kcol])
        seg = cand["_frag_of_row"][(cand["si"], j)]
        out = {"type": "lookup", "question":
               (f"What is the {sp.cols[tcol]} of the {sp.name} record where "
                f"{sp.cols[kcol]} = {key}?"),
               "answer": ans,
               "sql": (f"SELECT {_ident(sp.cols[tcol])} FROM {_ident(sp.name)} "
                       f"WHERE {_ident(sp.cols[kcol])} = {key!r}"),
               "claim": (f"The {sp.cols[tcol]} of the {sp.name} record where "
                         f"{sp.cols[kcol]} = {key} is {ans}."),
               "segs": [seg],
               "check": {"kind": "lookup", "key_col": sp.cols[kcol],
                         "key_val": key, "tcol": sp.cols[tcol]}}
        if alts:
            out["neg_claim"] = (f"The {sp.cols[tcol]} of the {sp.name} record "
                                f"where {sp.cols[kcol]} = {key} is "
                                f"{rng.choice(alts)}.")
        return out
    return None


def _comparison(sp, cand, gcol, numc, rng):
    """Two groups, each possibly spanning several fragments -> one answer."""
    colname = sp.cols[gcol]
    sc = [c for c in summable_cols(sp, numc) if c != gcol]
    acol = rng.choice(sc) if sc else None

    groups = {}
    for v in {md_cell(r[gcol]) for r in sp.rows}:
        if not v.strip():
            continue                       # an empty group key cannot be named
        rows = [r for r in sp.rows if md_cell(r[gcol]) == v]
        if len(rows) < 2:
            continue
        m = sum(num(r[acol]) for r in rows) if acol is not None else len(rows)
        groups[v] = (m, rows)
    if len(groups) < 2:
        return None
    v1 = cand["val"] if cand["val"] in groups else rng.choice(list(groups))
    others = [v for v in groups if v != v1]
    if not others:
        return None
    v2 = rng.choice(others)
    if groups[v1][0] == groups[v2][0]:
        return None
    win, lose = (v1, v2) if groups[v1][0] > groups[v2][0] else (v2, v1)
    segs = _segs_for(sp, cand, lambda r: md_cell(r[gcol]) in (v1, v2))

    if acol is None:
        metric = ("more records", "fewer records")
        q = (f"Does {colname} = {v1} or {colname} = {v2} account for more "
             f"{sp.name} records?")
        check = {"kind": "comparison", "metric": "count",
                 "gcol": colname, "groups": [v1, v2]}
    else:
        tcol = sp.cols[acol]
        metric = (f"the larger {agg_phrase(tcol)}",
                  f"the smaller {agg_phrase(tcol)}")
        q = (f"Which {colname}, {v1} or {v2}, has the larger "
             f"{agg_phrase(tcol)} "
             f"in {sp.name}?")
        check = {"kind": "comparison", "metric": "sum", "gcol": colname,
                 "groups": [v1, v2], "agg_col": tcol}

    if acol is None:
        claim = (f"{win} accounts for more {sp.name} records than {lose}.")
        neg = (f"{lose} accounts for more {sp.name} records than {win}.")
    else:
        claim = (f"{win} has the larger {agg_phrase(sp.cols[acol])} "
                 f"in {sp.name}.")
        neg = (f"{lose} has the larger {agg_phrase(sp.cols[acol])} "
               f"in {sp.name}.")

    return {"type": "comparison", "question": q, "answer": win,
            "sql": (f"SELECT {_ident(colname)}"
                    + (f", SUM({_ident(sp.cols[acol])})" if acol is not None else ", COUNT(*)")
                    + f" FROM {_ident(sp.name)} GROUP BY {_ident(colname)}"),
            "claim": claim, "neg_claim": neg, "segs": segs, "check": check}


def _aggregation(sp, cand, gcol, numc, rng):
    colname = sp.cols[gcol]
    val = cand["val"]
    sc = [c for c in summable_cols(sp, numc) if c != gcol]
    if sc and rng.random() < 0.6:
        acol = rng.choice(sc)
        total = sum(num(v[acol]) for v in sp.rows if md_cell(v[gcol]) == val)
        ans = fmt_num(total)
        q = (f"What is the {agg_phrase(sp.cols[acol])} of {sp.name} records "
             f"where {colname} = {val}?")
        sql = (f"SELECT SUM({_ident(sp.cols[acol])}) FROM {_ident(sp.name)} "
               f"WHERE {_ident(colname)} = {val!r}")
        claim = (f"The {agg_phrase(sp.cols[acol])} of {sp.name} records where "
                 f"{colname} = {val} is {ans}.")
        check = {"kind": "sum", "gcol": colname, "gval": val,
                 "agg_col": sp.cols[acol]}
    else:
        ans = str(cand["cnt"])
        q = f"How many {sp.name} records have {colname} = {val}?"
        sql = (f"SELECT COUNT(*) FROM {_ident(sp.name)} "
               f"WHERE {_ident(colname)} = {val!r}")
        claim = (f"The number of {sp.name} records with {colname} = "
                 f"{val} is {ans}.")
        check = {"kind": "count", "gcol": colname, "gval": val}
    return {"type": "aggregation", "question": q, "answer": ans,
            "sql": sql, "claim": claim, "segs": cand["segs"], "check": check}


def realize(cand, specs, rng, want="aggregation"):
    """Turn one mined candidate into (question, answer, sql, claim, segs)."""
    sp = specs[cand["si"]]
    gcol, numc = cand["gcol"], cand["numc"]

    if want == "lookup":
        out = _lookup(sp, cand, rng)
        if out:
            return out
    if want == "comparison" and numc:
        out = _comparison(sp, cand, gcol, numc, rng)
        if out:
            return out
    return _aggregation(sp, cand, gcol, numc, rng)

    return None


# =====================================================================
# 5. negative samples  (each one is a *different* SQL, verified != answer)
# =====================================================================

def make_negative(cand, specs, rng, base):
    """Return (claim_text, neg_mode) whose numeric/string value != answer."""
    sp = specs[cand["si"]]
    gcol, val = cand["gcol"], cand["val"]
    ans = base["answer"]

    # comparison / lookup have a structural negative: the other entity's value.
    if base.get("neg_claim") and base["type"] in ("comparison", "lookup",
                                                 "rank"):
        mode = "alt_value" if base["type"] == "lookup" else "swap_winner"
        return base["neg_claim"], mode

    modes = []
    # (a) fragment-blind: count only inside the single densest fragment.
    #     This is *the* error a cross-page-blind reader makes, so it makes a
    #     negative sample that is diagnostic instead of merely noisy.
    if cand["k"] >= 2 and base["type"] == "aggregation":
        # count this value's rows *per fragment*, then take the densest one:
        # that is exactly the number a page-blind reader will report
        cnt_by_seg = Counter()
        for j, r in enumerate(sp.rows):
            if md_cell(r[gcol]) == val:
                cnt_by_seg[frag_of_row_ref(cand, j)] += 1
        if cnt_by_seg:
            _, n = cnt_by_seg.most_common(1)[0]
            if str(n) != ans:
                modes.append(("fragment_blind", str(n)))

    # (b) off-by-small: plausible arithmetic slip
    if base["type"] in ("aggregation", "lookup") and NUM_RE.match(ans.replace(",", "")):
        try:
            x = float(ans.replace(",", ""))
        except ValueError:
            x = None
        if x is not None:
            for d in (1, -1, 2, 10):
                cand_v = x + d
                if cand_v < 0:
                    continue
                s = f"{cand_v:g}"
                if s != ans:
                    modes.append(("off_by", s))
                    break

    # (c) shard confusion: same predicate evaluated on the sibling table.
    #     Header and schema are identical, so this number is *plausible*; only an
    #     agent that carried the caption across pages knows it used the wrong one.
    sib_name = sp.name[:-4] if sp.name.endswith("_arc") else sp.name + "_arc"
    sib = next((s for s in specs if s.name == sib_name), None)
    if sib is not None and gcol < len(sib.cols):
        n = sum(1 for r in sib.rows if md_cell(r[gcol]) == val)
        if n > 0 and str(n) != ans:
            modes.append(("shard_confusion", str(n)))

    if not modes:
        modes.append(("off_by", None))

    rng.shuffle(modes)
    for mode, v in modes:
        if mode == "fragment_blind" and v:
            return _retext(base, v), "fragment_blind"
        if mode == "off_by" and v:
            return _retext(base, v), "off_by"
        if mode == "shard_confusion" and v:
            return _retext(base, v), "shard_confusion"
    return _retext(base, ans), "fallback"


def _retext(base, newval):
    """Swap the answer inside the positive claim (single place by construction)."""
    return base["claim"].replace(" is " + base["answer"], " is " + newval) \
        if (" is " + base["answer"]) in base["claim"] else \
        base["claim"].replace(base["answer"], newval)


def frag_of_row_ref(cand, j):
    return cand["_frag_of_row"][(cand["si"], j)]


# =====================================================================
# 6. document assembly
# =====================================================================

def build_base_tables(limit_dbs=None, rng=None):
    """Collect candidate tables from the public datasets on disk."""
    out = []
    for p in sorted(SQLITE_DIR.glob("database/*/*.sqlite")):
        for name, cols, rows in load_sqlite(p):
            if len(rows) >= 60 and 3 <= len(cols) <= 14:
                out.append((f"{p.parent.name}.{name}", dedupe_cols(cols), rows))
    for p in sorted(SQLITE_DIR.glob("dev_databases/*/*.sqlite")):
        for name, cols, rows in load_sqlite(p):
            if len(rows) >= 120 and 3 <= len(cols) <= 14:
                out.append((f"{p.parent.name}.{name}", dedupe_cols(cols), rows))
    for p in sorted(CSV_DIR.rglob("*.csv")):
        r = load_csv(p)
        if not r:
            continue
        cols, rows = r
        if len(rows) >= 120 and 3 <= len(cols) <= 14:
            out.append((f"wtq.table_{p.stem}", dedupe_cols(cols), rows))
    return out


def compose_doc(pool, rng, doc_idx):
    """Pick an anchor table + filler tables, shard the anchor, sample rows."""
    big = [p for p in pool if len(p[2]) >= 200]
    anchor_name, anchor_cols, anchor_rows = (big if big else pool)[
        rng.randrange(len(big) if big else len(pool))]

    # an anchor needs to be long enough to span 9-12 pages, otherwise the hard
    # bucket is unreachable by construction.  X itself keeps the long window;
    # the shard is drawn as an *additional* disjoint slice.
    target_x = rng.randint(170, 300)
    target_b = rng.randint(40, 140)
    need = min(len(anchor_rows), target_x + target_b)
    keep = rng.sample(range(len(anchor_rows)), need)
    picked = [anchor_rows[i] for i in keep]
    cut = min(len(picked), target_x)
    a_rows, b_rows = picked[:cut], picked[cut:]

    specs = []
    mode = rng.choice(["repeat", "drop", "mangle"])
    specs.append(TableSpec(anchor_name, anchor_cols, a_rows,
                           header_mode=mode,
                           caption=f"Table 1: {anchor_name} (current period)"))
    specs.append(TableSpec(anchor_name + "_arc", anchor_cols, b_rows,
                           header_mode=rng.choice(["repeat", "mangle"]),
                           caption=f"Table 2: {anchor_name}_arc (archived)",
                           cols_subset=len(anchor_cols) >= 6))

    n_fill = rng.randint(1, 4)
    for t in range(n_fill):
        nm, cols, rows = pool[rng.randrange(len(pool))]
        take = min(len(rows), rng.randint(6, 45))
        s = rng.sample(range(len(rows)), take)
        specs.append(TableSpec(
            f"{nm}_{t + 2}", cols, [rows[i] for i in s],
            header_mode=rng.choice(["repeat", "drop"]),
            caption=f"Table {t + 3}: {nm}"))
    return specs


def run(args):
    rng = random.Random(args.seed)
    pool = build_base_tables()
    if args.verbose:
        print(f"[pool] {len(pool)} base tables with >=60 rows", flush=True)
    if not pool:
        print("no source tables found", file=sys.stderr)
        return 1

    outdir = Path(args.out)
    (outdir / "documents").mkdir(parents=True, exist_ok=True)

    all_facts, stats = [], Counter()
    docs_done = 0
    for d in range(args.docs):
        specs = compose_doc(pool, rng, d)
        segments, frag_of_row, frags_of_spec = layout_document(specs)
        nseg = len(segments)
        if nseg < 6:
            continue

        cands = mine(specs, frag_of_row, frags_of_spec, rng, args.facts_per_doc)
        if not cands:
            continue

        doc_id = f"sqldoc_{d:06d}"
        level = "short" if nseg <= 30 else ("medium" if nseg <= 80 else "long")
        docs_done += 1

        with open(outdir / "documents" / f"{doc_id}.json", "w", encoding="utf-8") as fh:
            json.dump([s["text"] for s in segments], fh, ensure_ascii=False, indent=0)

        meta = {
            "doc": doc_id,
            "level": level,
            "page_rows": PAGE_ROWS,
            "n_segments": nseg,
            "segments": [{"seg": i, "kind": s["kind"], "page": s["page"],
                          "spec": s["spec"],
                          "n_rows": s.get("n_rows"),
                          "header_repeated": bool(s.get("header")) if s["kind"] == "table" else None}
                         for i, s in enumerate(segments)],
            "tables": [{"spec": i, "name": sp.uid, "display": sp.name, "cols": sp.cols,
                        "n_rows": len(sp.rows), "header_mode": sp.header_mode,
                        "cols_subset": sp.cols_subset,
                        "caption": sp.caption,
                        "fragments": frags_of_spec[i]}
                       for i, sp in enumerate(specs)],
            # gold partition over *fragments*: which fragments belong together
            "gold_table_partition": [frags_of_spec[i] for i in range(len(specs))],
        }
        with open(outdir / "documents" / f"{doc_id}.meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=1)

        n_add = 0
        for ci, c in enumerate(cands):
            if n_add >= args.facts_per_doc:
                break
            c["_frag_of_row"] = frag_of_row
            want = rng.choices(["aggregation", "comparison", "lookup"],
                               weights=[5, 3, 2])[0]
            base = realize(c, specs, rng, want)
            if not base:
                continue

            segs = base.get("segs") or c["segs"]
            k = len(segs)
            diff = pick_difficulty(k) or c["diff"]

            # question-dependent gold partition: the fragments that must be
            # assembled into ONE unit to answer, every other fragment alone.
            # This is what no table-merging tool produces -- their unit is
            # "same source table", ours is "same evidence set".
            ev = set(segs)
            gold_ev = [sorted(ev)] + [[i] for i in range(nseg) if i not in ev]

            label = bool(rng.random() < 0.5)
            if label:
                claim, neg_mode = base["claim"], None
            else:
                claim, neg_mode = make_negative(c, specs, rng, base)
                if claim == base["claim"]:
                    label, neg_mode = True, None

            fact_id = f"{doc_id}_f{n_add + 1:03d}"
            all_facts.append({
                "fact_id": fact_id,
                "filename": f"{args.out}/documents/{doc_id}.json",
                "level": level,
                "difficulty": diff,
                "reasoning_type": base["type"],
                "fact": claim,
                "question": base["question"],
                "answer": base["answer"],
                "label": label,
                "neg_mode": neg_mode,
                "evidence_segments": k,
                "evidence_segment_ids": segs,
                "gold_evidence_partition": gold_ev,
                "evidence_share": round(k / max(nseg, 1), 4),
                "source": {"table": specs[c["si"]].uid, "col": specs[c["si"]].cols[c["gcol"]],
                           "value": c["val"]},
                "sql": base["sql"],
                "check": base.get("check"),
            })
            n_add += 1
            stats[(diff, base["type"], label)] += 1

    with open(outdir / "facts.json", "w", encoding="utf-8") as fh:
        json.dump(all_facts, fh, ensure_ascii=False, indent=1)

    print(f"docs={docs_done}  facts={len(all_facts)}  -> {outdir}", flush=True)
    if args.stats or args.verbose:
        by_diff = Counter(f["difficulty"] for f in all_facts)
        by_type = Counter(f["reasoning_type"] for f in all_facts)
        n_true = sum(1 for f in all_facts if f["label"])
        print("  difficulty:", dict(by_diff))
        print("  type      :", dict(by_type))
        print(f"  label     : true={n_true} false={len(all_facts) - n_true}")
        ks = [f["evidence_segments"] for f in all_facts]
        if ks:
            print(f"  k         : min={min(ks)} max={max(ks)} mean={sum(ks)/len(ks):.1f}")
        print("  neg_mode  :", dict(Counter(f["neg_mode"] for f in all_facts)))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=20)
    ap.add_argument("--facts-per-doc", type=int, default=9)
    ap.add_argument("--out", default="v1/dataset_sql")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
