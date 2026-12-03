#!/usr/bin/env python3
"""v2 dataset generator -- L0 + L1 layout hazards on a real table pool.

Design in one paragraph
-----------------------
A document is built around **one logical table** (150-380 rows) that is
physically torn into page fragments.  The questions are asked about *the whole
table*, and the answer is computed by SQL over all of its rows -- so the fact
is correct no matter how the page breaks fell.  Difficulty comes from the fact
that the fragments no longer announce themselves: the caption appears once,
continuation pages drop or mangle their header, a wide table is cut into a
left and a right panel, one record straddles a page break, page headers and
footers are interleaved, and the same column mixes ``1,234`` with ``1234``.

Everything is derived from tables that already exist on disk:
``data/table_pool/table_pool.json`` (675 tables recovered from the 523 real
documents in this repo) plus the Spider/BIRD/WTQ tables.

    python utils/generate_facts_v2.py --docs 400 --level 1 --out dataset_sql_v2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate_facts_sql as _g1  # noqa: E402
from generate_facts_sql import (  # noqa: E402
    BASE, is_num, num, fmt_num, numeric_cols, dedupe_cols, md_cell,
    mine, realize, make_negative, build_base_tables, summable_cols,
    _ident, agg_phrase,
)

POOL_JSON = BASE / "data" / "table_pool" / "table_pool.json"
IDENT_JSON = BASE / "data" / "table_pool" / "table_identity.json"

# ``hard`` is open-ended on purpose: a comparison over two groups of 8
# fragments legitimately needs 16, and truncating at 12 would hide exactly the
# samples this dataset exists for.
DIFF = [("easy", 1, 4), ("medium", 5, 8), ("hard", 9, 10 ** 6)]

# Inverse-area row budget for one page (see page_cap).  92 reproduces v2; a
# short-table pool passes a smaller value so tables still run over pages.
CAP_ROW_BUDGET = 92

NOISE_LINES = [
    "Confidential — internal draft",
    "Annual report",
    "continued on next page",
    "Source: compiled from public records",
    "Notes: values are rounded to the nearest unit.",
    "Data as of the reported period.",
    "See the appendix for the full methodology.",
]


# =====================================================================
# 1. table pool
# =====================================================================

def _clean_rows(rows, ncol):
    out, seen = [], set()
    for r in rows:
        r = tuple("" if (c is None or str(c).strip().lower() in ("nan", "none", "")) else c
                  for c in r)
        if len(r) < ncol:
            r = r + ("",) * (ncol - len(r))
        r = r[:ncol]
        if not any(str(c).strip() for c in r):
            continue
        if r in seen:
            continue
        seen.add(r)
        out.append(r)
    return out


def group_score(cols, rows):
    """Largest number of rows sharing one value in one column.

    A table whose every column is near-unique can only produce single-cell
    lookups, and a single cell always fits on one page -- i.e. it can never
    carry a ``hard`` (k>=9) fact.  Filtering on this keeps the anchor pool
    from being dominated by such tables.
    """
    best = 0
    for c in range(len(cols)):
        cnt = Counter(md_cell(r[c]) for r in rows if md_cell(r[c]))
        d = len(cnt)
        if not (2 <= d <= 80):
            continue
        best = max(best, cnt.most_common(1)[0][1])
    return best


def key_uniqueness(rows):
    vals = [md_cell(r[0]) for r in rows if md_cell(r[0])]
    return len(set(vals)) / max(len(vals), 1)


# How wide a table may be and still go on a page.  14 is the cap that
# ``build_base_tables`` already treats as renderable; raising the pool from 10
# to 14 admits *zero* extra OCR tables (none of the stitched ones is that wide)
# and only matters for tables read straight from SQLite.
MAX_COLS = 14

# Two admission filters that used to be here are gone on purpose:
#
#   * ``3 <= len(cols) <= 10`` -- see MAX_COLS.  Nothing is gained by keeping
#     the OCR side at 10: it has no table wider than 10 anyway.
#   * ``key_uniqueness(rows) >= 0.55`` -- this was never about whether a table
#     can carry a question, it was about whether it is safe to repeat the key
#     column on the continuation page, i.e. whether ``hsplit`` may fire.
#     ``plan_panels`` already refuses hsplit below 0.9, so filtering at
#     admission only threw away long tables (sakila_1.film_actor: 5462 rows,
#     baseball_1.salary: 25575 rows) that can carry ``hard`` facts through
#     ``row_split`` + page noise just fine.
#
# Measured effect of dropping both: +55 direct-read tables, +48 of them able to
# anchor (>=100 rows and group >= 20), OCR pool unchanged.
def load_pool(min_rows=24, pool_path=None):
    """Load logical tables.

    ``pool_path`` points at an alternative pool (e.g. ``pool_hitab.json``).
    Those pools carry a header tree (``hdr`` / ``hdr_starts`` / ``hdr_levels``)
    and must be used alone: mixing them with the markdown-recovered pool would
    put two different header conventions in one dataset.
    """
    if pool_path:
        pool = []
        for e in json.loads(Path(pool_path).read_text(encoding="utf-8"))["pool"]:
            cols = [md_cell(c) for c in dedupe_cols(e["cols"])]
            if not (3 <= len(cols) <= MAX_COLS):
                continue
            rows = _clean_rows([tuple(r) for r in e["rows"]], len(cols))
            if len(rows) < min_rows:
                continue
            pool.append({
                "uid": e["uid"], "cols": cols, "rows": rows,
                "src": e.get("src") or "hitab",
                "key_uniq": round(key_uniqueness(rows), 3),
                "group": group_score(cols, rows),
                "hdr": e.get("hdr"), "hdr_starts": e.get("hdr_starts"),
                "hdr_levels": int(e.get("hdr_levels") or 1),
                "title": e.get("title") or "",
            })
        print(f"[pool] {pool_path}: {len(pool)} tables", flush=True)
        return pool

    pool, seen = [], set()

    if POOL_JSON.exists():
        for e in json.loads(POOL_JSON.read_text(encoding="utf-8")):
            cols = dedupe_cols(e["cols"])
            if not (3 <= len(cols) <= MAX_COLS):
                continue
            cols = [md_cell(c) for c in cols]
            rows = _clean_rows([tuple(r) for r in e["rows"]], len(cols))
            if len(rows) < min_rows:
                continue
            pool.append({"uid": e["uid"], "cols": cols, "rows": rows,
                         "src": "wiki", "key_uniq": round(key_uniqueness(rows), 3),
                         "group": group_score(cols, rows)})
            seen.add(e["uid"])
    else:
        print(f"[warn] {POOL_JSON} missing -- run utils/build_table_pool.py")

    for name, cols, rows in build_base_tables():
        if name in seen:
            continue
        cols = [md_cell(c) for c in dedupe_cols(cols)]
        if not (3 <= len(cols) <= MAX_COLS):
            continue
        rows = _clean_rows(rows, len(cols))
        if len(rows) < min_rows:
            continue
        pool.append({"uid": name, "cols": cols, "rows": rows,
                     "src": "db", "key_uniq": round(key_uniqueness(rows), 3),
                     "group": group_score(cols, rows)})
        seen.add(name)

    # One logical table may enter the pool several times: the same WTQ table was
    # used by more than one v1 document (different uid), and it is also read
    # straight from data/raw (yet another uid).  Give every copy the same
    # canonical id and keep only one.  Without this, assign_split() puts the
    # copies in different splits -- measured 33% of test sat on a table that was
    # also in train.
    ident = {}
    if IDENT_JSON.exists():
        ident = json.loads(IDENT_JSON.read_text(encoding="utf-8")).get("map", {})
    else:
        print(f"[warn] {IDENT_JSON} missing -- run utils/build_table_identity.py")

    keep = {}
    for p in pool:
        p["canon"] = ident.get(p["uid"], p["uid"])
        cur = keep.get(p["canon"])
        # prefer the copy with the most rows; ties go to the pristine db read
        if cur is None or (len(p["rows"]), p["src"] == "db") > (
                len(cur["rows"]), cur["src"] == "db"):
            keep[p["canon"]] = p
    return list(keep.values())


# Single source of truth for the train/val/test ratio.  It is used twice and the
# two uses must agree:
#   * assign_split() -- which tables belong to which split;
#   * the document loop -- how many documents each split gets.
# They were inconsistent once (tables 7:1:2, documents hard-coded 8:1:1), which
# left test with 102 tables but only 335 facts: it drew a tenth of the documents
# while owning a fifth of the tables, so most test tables never became an anchor.
# val gets 15% because a 10% share left it with ~280 facts and ~90 hard ones,
# which is too noisy to report a per-bucket number on.
SPLIT_RATIOS = (0.65, 0.15, 0.20)


def assign_split(key, ratios=SPLIT_RATIOS):
    """Split by canonical table id.

    The ratio is table-level, not fact-level: a long table yields ~21 facts, so
    10% of the *tables* is not 10% of the facts.  7:1:2 keeps test usable --
    with 8:1:1 test drew only 34 tables (hard facts from 10 of them), which is
    too few to support a per-bucket claim.
    """
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if h < ratios[0] else ("val" if h < ratios[0] + ratios[1] else "test")


# =====================================================================
# 2. logical table and its panels
# =====================================================================

class Spec:
    """One logical table occurrence.  Its rows may live in many fragments."""

    def __init__(self, uid, cols, rows, caption, header_mode="repeat",
                 cols_subset=False, panels=None, key_uniq=1.0, name=None,
                 hdr=None, hdr_starts=None, hdr_levels=1, title=None):
        self.uid = uid
        # wiki tables recovered from OCR have no real name (their uid is
        # "long_00041.t1"); calling them "t1" in a question is the loudest
        # machine-generated tell there is.  They are referred to by their
        # caption number instead.  Database tables keep their real name.
        self.name = name or uid.split(".")[-1]
        self.cols = cols
        self.rows = rows
        self.caption = caption
        self.header_mode = header_mode
        self.cols_subset = cols_subset
        self.panels = panels or [list(range(len(cols)))]
        self.key_uniq = key_uniq
        # Multi-level header: ``hdr[k]`` is the k-th header row as a list of
        # (text, colspan, rowspan); ``hdr_starts[k]`` is each cell's first
        # column.  Level 0 also holds the row-label columns (rowspan=n_levels).
        self.hdr = hdr
        self.hdr_starts = hdr_starts
        self.hdr_levels = int(hdr_levels or 1)
        self.title = title or ""
        # Source-table row indices kept in this occurrence (`keep` / `sub2`
        # in compose_doc).  Without it the gold grid cannot be rebuilt from
        # the pool: n_rows says how many rows, not which ones.
        self.row_idx = []

    def usable(self):
        n = len(self.cols) - 1 if self.cols_subset else len(self.cols)
        return list(range(max(1, n)))


def plan_panels(sp, rng, level):
    """L1.1 -- cut a wide table into a left and a right panel."""
    n = len(sp.cols)
    if level < 1 or n < 6 or sp.cols_subset or sp.key_uniq < 0.75:
        return [list(range(n))]
    if rng.random() > 0.95:
        return [list(range(n))]
    cut = n // 2
    if cut < 2 or n - cut < 2:
        return [list(range(n))]
    return [list(range(cut)), [0] + list(range(cut, n))]


def page_cap(ncols, rng):
    """Rows that fit on one page as a function of the panel width.

    ``CAP_ROW_BUDGET`` is the inverse-area heuristic: a page holds roughly
    ``budget / ncols`` rows.  v2 used 92; the HiTab pool is short (median 18
    rows) so 70 keeps a table of 24+ rows on two pages instead of one.
    """
    # 上限从 20 抬到 34：数据库源的表动辄上百行，需要按真实排版密度
    # （一页 20-35 行）来切，而不是为了「短表也跨页」把密度压到 8-10 行。
    return max(8, min(34, int(CAP_ROW_BUDGET / max(ncols, 3)) + 2 + rng.randint(-1, 1)))


def _id_like(name: str) -> bool:
    """Identifiers never carry thousands separators in a real document."""
    n = (name or "").strip().lower()
    return (n.endswith(("id", "code", "key", "no", "num", "number", "zip"))
            or n.startswith(("id", "code", "zip")))


def comma_fmt(v: str) -> str:
    """Thousands separators / accounting negatives -- deliberately reversible.

    Every rewrite here can be undone by a numeric parser, which is what keeps
    the fact machine-checkable.  ``1.2k`` style abbreviations are *not* used
    for exactly that reason.
    """
    t = v.strip()
    if not t or not is_num(t):
        return v
    try:
        x = float(t.replace(",", ""))
    except ValueError:
        return v
    if abs(x) < 1000:
        return v
    if abs(x - round(x)) < 1e-9:
        out = f"{abs(int(round(x))):,}"
    else:
        out = f"{abs(x):,.4f}".rstrip("0").rstrip(".")
    return f"({out})" if x < 0 else out


# =====================================================================
# 3. layout
# =====================================================================

def _cell(sp, j, c, fmt):
    v = md_cell(sp.rows[j][c])
    return comma_fmt(v) if (fmt and c in fmt) else v


def _hdr_rows(sp, pcols):
    """Header for one panel: (md_rows, struct_rows).

    ``md_rows`` are plain strings written into the markdown text (group label
    once, blanks after); ``struct_rows`` carry the real colspan/rowspan so the
    renderer can emit merged cells.  Tables without a header tree fall back to
    one row of column names -- exactly the old behaviour.
    """
    if not sp.hdr:
        names = [sp.cols[c] for c in pcols]
        return [names], [[[nm, 1, 1] for nm in names]]
    pos = {c: i for i, c in enumerate(pcols)}
    md, struct = [], []
    for lv, starts in zip(sp.hdr, sp.hdr_starts or [[]] * len(sp.hdr)):
        row = [""] * len(pcols)
        cells = []
        for (text, cs, rs), s in zip(lv, starts):
            covered = [c for c in range(s, s + cs) if c in pos]
            if not covered:
                continue
            cells.append([text, len(covered), rs])
            row[pos[covered[0]]] = text
        md.append(row)
        struct.append(cells)
    return md, struct


def _render(header, body):
    """Markdown for one fragment; ``header`` is a list of header rows or None.

    A multi-level header is written one row per level, the group label in the
    first covered column and blanks after -- the convention HiTab itself uses
    in ``texts``, so the tree stays recoverable from the text alone.
    """
    lines = []
    if header:
        for hr in header:
            lines.append("| " + " | ".join(hr) + " |")
        lines.append("| " + " | ".join("---" for _ in header[-1]) + " |")
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def layout_v2(specs, rng, level):
    """Paginate logical tables into fragments.

    Returns segments, cell_loc, row_loc, frags, split_rows, fmt_used.
    ``cell_loc[(spec,row,col)]`` is the ground truth a verifier needs, and it
    is exactly what makes horizontal splits checkable.
    """
    segments, cell_loc, row_loc = [], {}, {}
    frags = defaultdict(list)
    split_rows = set()
    page, cursor = -1, 10 ** 6
    noise_on = level >= 1

    fmt_cols, fmt_used = {}, False
    if level >= 1:
        for si, sp in enumerate(specs):
            if rng.random() < 0.6:
                nc = numeric_cols(sp.cols, sp.rows)
                # A formatted cell must never be a *group key*: the question
                # would say "Formed = 1936" while the page says "1,936", and
                # the fact stops being checkable.  Group keys are low-cardinality
                # by construction (see mine(): distinct <= 80), so restricting
                # the hazard to high-cardinality columns is enough.
                wide = [c for c in nc
                        if len({md_cell(r[c]) for r in sp.rows}) > 80
                        and not _id_like(sp.cols[c])]
                if wide:
                    fmt_cols[si] = {c for c in wide if rng.random() < 0.75}
                    fmt_used = bool(fmt_cols[si]) or fmt_used

    def newpage():
        nonlocal page, cursor
        page += 1
        cursor = 0
        if noise_on and rng.random() < 0.8:
            if rng.random() < 0.5:
                txt = rng.choice(NOISE_LINES)
            else:
                txt = f"— {page + 1} —"
                if rng.random() < 0.4:
                    txt = f"{rng.choice(NOISE_LINES)}    {txt}"
            segments.append({"kind": "noise", "text": txt, "page": page, "spec": None})
            cursor += 1

    for si, sp in enumerate(specs):
        if cursor > 0:
            newpage()
        segments.append({"kind": "caption", "text": sp.caption, "page": page, "spec": si})
        cursor += 1

        for pi, pcols in enumerate(sp.panels):
            if pi > 0:
                newpage()
            cap = page_cap(len(pcols), rng)
            i, first, pending = 0, True, None

            while i < len(sp.rows) or pending is not None:
                if cursor >= cap - 1:
                    newpage()
                    cap = page_cap(len(pcols), rng)

                take = max(0, min(cap - cursor, len(sp.rows) - i))
                chunk_idx = list(range(i, i + take))

                tail = None
                if level >= 1 and pending is None and chunk_idx and \
                        i + take < len(sp.rows) and len(pcols) >= 4 and \
                        rng.random() < 0.45:
                    j = chunk_idx[-1]
                    half = len(pcols) // 2
                    tail = (j, pcols[half:])
                    chunk_idx = chunk_idx[:-1]

                if first or sp.header_mode == "repeat":
                    header, hdr_struct = _hdr_rows(sp, pcols)
                else:
                    header, hdr_struct = None, None

                seg_id = len(segments)
                body = []
                had_carry = pending is not None

                if pending is not None:            # tail of the previous page
                    jp, cs = pending
                    row = [""] * len(pcols)
                    for c in cs:
                        if c in pcols:
                            row[pcols.index(c)] = _cell(sp, jp, c, fmt_cols.get(si))
                            cell_loc.setdefault((si, jp, c), seg_id)
                    body.append(row)
                    pending = None

                for j in chunk_idx:
                    body.append([_cell(sp, j, c, fmt_cols.get(si)) for c in pcols])
                    for c in pcols:
                        cell_loc.setdefault((si, j, c), seg_id)
                    row_loc.setdefault((si, j), seg_id)

                if tail is not None:               # cut this record
                    jt, cs = tail
                    head = pcols[:len(pcols) // 2]
                    body.append([_cell(sp, jt, c, fmt_cols.get(si)) if c in head else ""
                                 for c in pcols])
                    for c in head:
                        cell_loc.setdefault((si, jt, c), seg_id)
                    row_loc.setdefault((si, jt), seg_id)
                    pending = (jt, cs)
                    split_rows.add((si, jt))

                segments.append({
                    "kind": "table", "page": page, "spec": si, "panel": pi,
                    "text": _render(header, body),
                    "header": header is not None,
                    "header_rows": len(header) if header else 0,
                    "hdr": hdr_struct,
                    "cols": [sp.cols[c] for c in pcols],
                })
                frags[si].append({"seg": seg_id, "panel": pi,
                                  "cols": [sp.cols[c] for c in pcols],
                                  "row_start": chunk_idx[0] if chunk_idx else i,
                                  "n_rows": len(chunk_idx),
                                  "head_carry": had_carry,
                                  "tail_cut": tail is not None})

                first = False
                i += take
                cursor += max(len(body), 1)
                if i < len(sp.rows) or pending is not None:
                    newpage()
                    cap = page_cap(len(pcols), rng)

    return segments, cell_loc, row_loc, frags, split_rows, fmt_used


def _mangle_one(cols, pcols, k):
    """Pandas/OCR artefacts on a repeated header (``Unnamed: 0``, ``Time.1``)."""
    c = pcols[k]
    name = (cols[c] or "").strip()
    if k and c - 1 >= 0 and (cols[c - 1] or "").strip() == name:
        return f"{name}.1"
    return name or f"Unnamed: {k}"


# =====================================================================
# 4. evidence and blind baselines
# =====================================================================

def _rank(sp, cand, rng):
    """One table, *two* aggregation steps: GROUP BY -> ORDER BY sum DESC -> top-1.

    This is the cheapest honest way to ask a multi-step question without a
    second table: the reader must aggregate every group, then compare the
    aggregates.  A single-fragment or single-page reader cannot answer it,
    so it also exercises the cross-fragment axis.
    """
    gc = cand["gcol"]
    colname = sp.cols[gc]
    numc = cand.get("numc") or []
    sc = [c for c in summable_cols(sp, numc) if c != gc]
    if not sc:
        return None
    ac = rng.choice(sc)
    tot = {}
    for r in sp.rows:
        v = md_cell(r[gc])
        if not v.strip():
            continue
        x = num(r[ac])
        if x is None:
            continue
        tot[v] = tot.get(v, 0.0) + x
    if len(tot) < 3:
        return None
    srt = sorted(tot.items(), key=lambda kv: -kv[1])
    if srt[0][1] == srt[1][1]:
        return None                      # tie: two valid answers, unusable
    win, wval = srt[0]
    ans = fmt_num(wval)
    acol = sp.cols[ac]
    # A column already called "total"/"totalX" must not turn into "total total".
    aph = agg_phrase(acol)
    return {
        "type": "rank",
        "question": (f"Which {colname} has the largest {aph} in "
                     f"{sp.name}?"),
        "answer": win,
        "sql": (f"SELECT {_ident(colname)}, SUM({_ident(acol)}) "
                f"FROM {_ident(sp.name)} GROUP BY {_ident(colname)} "
                f"ORDER BY 2 DESC LIMIT 1"),
        "claim": f"{win} has the largest {aph} in {sp.name} ({ans}).",
        "neg_claim": f"{srt[1][0]} has the largest {aph} in {sp.name}.",
        "segs": cand["segs"],
        "check": {"kind": "rank", "gcol": colname, "agg_col": acol,
                  "answer_group": win, "answer_value": ans},
    }


def realize_mix(c, specs, rng, args):
    """Pick a reasoning type according to the run's type mix."""
    sp = specs[c["si"]]
    if rng.random() < args.rank_p:
        out = _rank(sp, c, rng)
        if out:
            return out
    weights = [args.w_agg, args.w_cmp, args.w_lkp]
    if sum(weights) <= 0:
        weights = [1, 0, 0]
    want = rng.choices(["aggregation", "comparison", "lookup"],
                       weights=weights)[0]
    return realize(c, specs, rng, want)


def dep_cells(check, sp):
    """(row, col) pairs whose *text* the answer depends on."""
    if not check:
        return []
    kind = check.get("kind")
    cols = sp.cols

    def ci(name):
        return cols.index(name) if name in cols else None

    if kind == "lookup":
        kc, tc = ci(check.get("key_col")), ci(check.get("tcol"))
        if kc is None or tc is None:
            return []
        for j, r in enumerate(sp.rows):
            if md_cell(r[kc]) == check.get("key_val"):
                return [(j, kc), (j, tc)]
        return []

    if kind == "rank":
        gc, ac = ci(check.get("gcol")), ci(check.get("agg_col"))
        if gc is None or ac is None:
            return []
        # every group must be aggregated, so every row's key + measure counts
        return ([(j, gc) for j in range(len(sp.rows))]
                + [(j, ac) for j in range(len(sp.rows))])

    gc = ci(check.get("gcol"))
    ac = ci(check.get("agg_col")) if check.get("agg_col") else None
    if gc is None:
        return []
    if kind in ("count", "sum"):
        want = {check.get("gval")}
    elif kind == "comparison":
        want = set(check.get("groups") or [])
    else:
        return []

    out = []
    for j, r in enumerate(sp.rows):
        if md_cell(r[gc]) in want:
            out.append((j, gc))
            if ac is not None:
                out.append((j, ac))
    return out


def recompute(check, rows):
    """Re-run a check block over a subset of rows -> answer string."""
    if not check:
        return None
    kind = check.get("kind")
    if kind == "count":
        return str(sum(1 for r in rows if r.get(check["gcol"]) == check["gval"]))
    if kind == "sum":
        v = [num(r.get(check["agg_col"])) for r in rows
             if r.get(check["gcol"]) == check["gval"]]
        v = [x for x in v if x is not None]
        return fmt_num(sum(v)) if v else None
    if kind == "comparison":
        sc = {}
        for g in check["groups"]:
            hit = [r for r in rows if r.get(check["gcol"]) == g]
            if check.get("metric") == "count":
                sc[g] = len(hit)
            else:
                vs = [num(r.get(check["agg_col"])) for r in hit]
                sc[g] = sum(x for x in vs if x is not None)
        if len(sc) < 2 or len(set(sc.values())) < 2:
            return None
        return max(sc, key=sc.get)
    if kind == "rank":
        tot = {}
        for r in rows:
            g = r.get(check["gcol"])
            v = num(r.get(check["agg_col"]))
            if g in (None, "") or v is None:
                continue
            tot[g] = tot.get(g, 0.0) + v
        if len(tot) < 2:
            return None
        srt = sorted(tot.items(), key=lambda kv: -kv[1])
        if srt[0][1] == srt[1][1]:
            return None
        return srt[0][0]
    return None


def blind_baselines(check, sp, cells, cell_loc, frags, same_header_specs):
    """What three cheap approximations would answer.

    single_page  : read only the single page holding the most evidence
    single_table : read only the fragments of the panel the evidence sits in
                   (i.e. what header-clustering recovers when the columns of a
                   horizontally split table do not match)
    no_caption   : ignore captions and merge every fragment whose header
                   matches -- including tables that merely share a column name
    """
    if not check or not cells:
        return {}

    def as_rows(row_ids):
        return [dict(zip(sp.cols, sp.rows[j])) for j in sorted(row_ids)]

    votes = Counter(cell_loc[(0, j, c)] for j, c in cells if (0, j, c) in cell_loc)
    out = {}

    if votes:
        best = votes.most_common(1)[0][0]
        out["single_page"] = recompute(check, as_rows(
            {j for j, c in cells if cell_loc.get((0, j, c)) == best}))

        panel = next((f["panel"] for f in frags[0] if f["seg"] == best), 0)
        psegs = {f["seg"] for f in frags[0] if f["panel"] == panel}
        out["single_table"] = recompute(check, as_rows(
            {j for j, c in cells if cell_loc.get((0, j, c)) in psegs}))

    merged = as_rows({j for j, _ in cells})
    for other in same_header_specs:
        merged += [dict(zip(other.cols, r)) for r in other.rows]
    out["no_caption"] = recompute(check, merged)

    return {k: v for k, v in out.items() if v is not None}


# =====================================================================
# 5. document assembly
# =====================================================================

class Cycler:
    """Serve each table once per round instead of sampling with replacement.

    ``rng.choice`` over 655 tables kept re-picking the same handful of long
    ones -- the exact reuse pathology v1 had (one table 34 times).
    """

    def __init__(self, tables, rng, rounds):
        self.rounds, self.rng = rounds, rng
        self.items = list(tables)
        rng.shuffle(self.items)
        self.i = self.round = 0
        self.served = Counter()

    def next(self):
        while self.round < self.rounds:
            if self.i >= len(self.items):
                self.i = 0
                self.round += 1
                self.rng.shuffle(self.items)
                continue
            t = self.items[self.i]
            self.i += 1
            if self.served[t["uid"]] >= self.rounds:
                continue
            self.served[t["uid"]] += 1
            return t
        return None


def pick_anchor(cycler, min_rows):
    for _ in range(60):
        t = cycler.next()
        if t is None:
            return None
        if len(t["rows"]) >= min_rows:
            return t
    return None


def compose_doc(anchor_cycler, filler_cycler, rng, level, min_rows,
                sibling_p=0.55):
    anchor = pick_anchor(anchor_cycler, min_rows)
    if anchor is None:
        return None

    rows, cols, n = anchor["rows"], anchor["cols"], len(anchor["rows"])
    short_src = anchor["src"] in ("hitab", "db")
    if short_src:
        # HiTab tables top out at 64 rows, so the 150-420 slice is meaningless
        # there; take most of the table and leave a tail for the sibling copy.
        take = max(8, int(round(n * rng.uniform(0.55, 0.75))))
        take = min(n, take)
        min_rest = 6
    else:
        take = min(n, rng.randint(150, 420))
        min_rest = 40
    # keep the original row order so "continuation" really is a continuation
    if anchor["src"] == "db":
        # 数据库表动辄几千上万行，文档里出现的从来只是其中一段（年报印的是
        # 「2023 年订单」，不是整张表）。取**连续窗口**而非随机抽样：
        # 抽样会让「续页 = 接着上一页的行」这个语义失效，而真实续页是连续的。
        # 窗口按目标碎片数分档，权重对齐 v2/v3 的 51:36:13。
        # 窗口长度不能拍死：一页放几行由**列数**决定（列越多行越矮），
        # 跟表长无关。所以先估每页容量，再按目标页数反推窗口，
        # 否则宽表的窗口会切出十几页、窄表只切出一页。
        cap_est = max(8, min(34, int(CAP_ROW_BUDGET / max(len(cols), 3)) + 2))
        # 权重按实测反推：实际切分比目标页数少一页左右（页高有余量），
        # 所以把 4-5 页的权重抬高，才能落到 51:36:13 的三档分布。
        pages = rng.choices([2, 3, 4, 5, 6, 8, 10],
                            weights=[8, 12, 26, 24, 14, 10, 6])[0]
        win = min(n, max(int(cap_est * pages * 1.2), cap_est * 2))
        start = rng.randint(0, n - win)
        keep = list(range(start, start + win))
        take = win
    else:
        keep = sorted(rng.sample(range(n), take))
    body = [rows[i] for i in keep]

    # DB 表没有人工标题：用表名（数据库元数据），不要用 uid —— uid 长成
    # "financial.transactions"，写进表题一眼就看得出是机器拼的。
    _tlabel = anchor.get("title") or anchor["uid"].split(".")[-1]
    cap0 = "Table 1: " + _tlabel
    nm0 = anchor["uid"].split(".")[-1] if anchor["src"] == "db" else "Table 1"
    sp0 = Spec(anchor["uid"], cols, body, name=nm0, caption=cap0,
               header_mode=rng.choices(["repeat", "drop"], weights=[5, 5])[0],
               key_uniq=anchor["key_uniq"],
               hdr=anchor.get("hdr"), hdr_starts=anchor.get("hdr_starts"),
               hdr_levels=anchor.get("hdr_levels", 1), title=anchor.get("title"))
    sp0.row_idx = list(keep)
    sp0.panels = plan_panels(sp0, rng, level)
    if len(sp0.panels) > 1:
        sp0.cols_subset = False
    else:
        sp0.cols_subset = len(cols) >= 6 and rng.random() < 0.45
    specs = [sp0]

    # L2.1 -- a sibling table with *identical* columns and disjoint rows:
    # "current period" vs "previous period".  This is what a real annual
    # report looks like, and it is exactly the case where "same header =>
    # same table" is wrong: the stitcher merges them and every cross-pair
    # becomes a false positive.
    # 数据库源不开 sibling：没有「上期/本期」的排版惯例，
    # 硬造这个标签等于自己给分组提示。
    if anchor["src"] != "db" and rng.random() < sibling_p and n - take >= min_rest:
        rest = [i for i in range(n) if i not in set(keep)]
        if len(rest) >= min_rest:
            k2 = min(len(rest), rng.randint(min_rest, 150))
            sub2 = sorted(rng.sample(rest, k2))
            nmv = nm0 + " (previous period)" if anchor["src"] == "db" else "Table 2"
            spv = Spec(anchor["uid"] + "_prev", cols, [rows[i] for i in sub2],
                       name=nmv,
                       caption=f"Table 2: {anchor.get('title') or anchor['uid']} (previous period)",
                       header_mode=rng.choices(["repeat", "drop"],
                                               weights=[5, 5])[0],
                       key_uniq=anchor["key_uniq"],
                       hdr=anchor.get("hdr"), hdr_starts=anchor.get("hdr_starts"),
                       hdr_levels=anchor.get("hdr_levels", 1))
            spv.row_idx = list(sub2)
            spv.panels = plan_panels(spv, rng, level)
            if len(spv.panels) == 1:
                spv.cols_subset = len(cols) >= 6 and rng.random() < 0.45
            specs.append(spv)

    # distractor tables; prefer ones that share a column name, so that
    # "same header => same table" is wrong for a second, independent reason.
    # A uid may appear only once per document: two panels of the same table in
    # one document are indistinguishable in `source.table` (the uid), so an
    # independent recomputation cannot tell which panel a fact came from and
    # silently rebuilds the first one.  Measured once on formula_1.races.
    used_uids = {sp.uid for sp in specs}
    n_fill = rng.randint(2, 4)
    for t in range(n_fill):
        best, best_ov = None, 0
        for _ in range(6):
            cand = filler_cycler.next()
            if cand is None:
                break
            if cand["uid"] in used_uids:
                continue
            ov = len(set(cand["cols"]) & set(cols))
            if best is None or ov > best_ov:
                best, best_ov = cand, ov
            if ov >= 2:
                break
        if best is None:
            break
        f = best
        used_uids.add(f["uid"])
        k = min(len(f["rows"]), rng.randint(10, 60))
        s = sorted(rng.sample(range(len(f["rows"])), k))
        nmf = f["uid"].split(".")[-1] if f["src"] == "db" else f"Table {len(specs) + 1}"
        spf = Spec(f["uid"], f["cols"], [f["rows"][i] for i in s], name=nmf,
                   caption=("Table %d: " % (len(specs) + 1)
                            + (f.get("title") or f["uid"].split(".")[-1])),
                   header_mode=rng.choice(["repeat", "drop"]),
                   key_uniq=f["key_uniq"],
                   hdr=f.get("hdr"), hdr_starts=f.get("hdr_starts"),
                   hdr_levels=f.get("hdr_levels", 1), title=f.get("title"))
        spf.panels = plan_panels(spf, rng, level)
        specs.append(spf)
    return specs


def pick_difficulty(k):
    for name, lo, hi in DIFF:
        if lo <= k <= hi:
            return name
    return None


def run(args):
    global CAP_ROW_BUDGET
    CAP_ROW_BUDGET = args.page_budget
    _g1.DIFF = DIFF
    rng = random.Random(args.seed)

    pool = load_pool(args.min_rows, args.pool)
    if not pool:
        print("empty table pool", file=sys.stderr)
        return 1
    for e in pool:
        e.setdefault("canon", e["uid"])      # alternative pools have no identity map
    canon_of = {e["uid"]: e["canon"] for e in pool}
    by_split = defaultdict(list)
    for e in pool:
        e["split"] = assign_split(e["canon"])
        by_split[e["split"]].append(e)

    anchor_pool = {s: [p for p in v
                       if len(p["rows"]) >= args.anchor_rows
                       and p["group"] >= args.min_group]
                   for s, v in by_split.items()}
    print(f"[pool] {len(pool)} tables  "
          f"(train={len(by_split['train'])} val={len(by_split['val'])} "
          f"test={len(by_split['test'])})", flush=True)
    print(f"[pool] anchors(>={args.anchor_rows} rows): "
          f"{ {s: len(v) for s, v in anchor_pool.items()} }", flush=True)

    anchor_cycler = {s: Cycler(v, random.Random(args.seed + 11 + i), args.max_reuse)
                     for i, (s, v) in enumerate(sorted(anchor_pool.items()))}
    filler_cycler = {s: Cycler(v, random.Random(args.seed + 101 + i), args.filler_rounds)
                     for i, (s, v) in enumerate(sorted(by_split.items()))}

    outdir = Path(args.out)
    docs_dir = outdir / "documents"
    if docs_dir.exists() and any(docs_dir.iterdir()):
        # A run writes only the documents it kept, so leftovers from an earlier
        # run stay behind and inflate every tool that globs the directory
        # (baseline_stitch saw 1479 documents for an 800-document run).  Rename
        # instead of delete: one cheap operation, and the old run stays
        # recoverable if the new one has to be rolled back.
        trash = outdir / ("_stale_documents_%d" % int(time.time()))
        docs_dir.rename(trash)
        print(f"[clean] previous documents -> {trash.name}", flush=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    facts, stats = [], Counter()
    anchor_use = Counter()
    used_facts = set()          # (uid, gcol, val, reasoning type), global
    doc_n = 0
    # Deterministic quota rather than a per-document coin flip: the three
    # ablation arms must end up with the same split sizes, otherwise the arms
    # differ in where the random draw landed and the ablation table looks
    # inconsistent for a reason unrelated to the mechanism under test.
    n_val = round(args.docs * SPLIT_RATIOS[1])
    n_test = round(args.docs * SPLIT_RATIOS[2])
    split_seq = (["val"] * n_val + ["test"] * n_test
                 + ["train"] * (args.docs - n_val - n_test))
    rng.shuffle(split_seq)

    for d, split in enumerate(split_seq):
        specs = compose_doc(anchor_cycler[split], filler_cycler[split],
                            rng, args.level, args.anchor_rows, args.sibling_p)
        if not specs:
            continue
        segments, cell_loc, row_loc, frags, split_rows, fmt_used = layout_v2(
            specs, rng, args.level)
        nseg = len(segments)
        if nseg < 8:
            continue
        # context budget: a 90k-token document is not a hard question, it is
        # an unanswerable one for a 4B model with a 32k window
        if sum(len(x["text"]) for x in segments) > args.max_chars:
            stats["skip_long"] += 1
            continue

        if args.no_facts:
            cands = []                      # documents only; no SQL yet
        else:
            cands = mine(specs, row_loc,
                         {k: [f["seg"] for f in v] for k, v in frags.items()},
                         rng, args.facts_per_doc * 8)   # deeper: dedup eats slots
            if not cands:
                continue
        # Difficulty is a *quota*, not a side effect of candidate order.
        # Without this every document came out ~75% easy: the easy bucket is
        # simply the largest, so plain interleaving still starved hard.
        buckets = {lv: [c for c in cands if c["diff"] == lv] for lv, _, _ in DIFF}
        quota = {"easy": args.q_easy, "medium": args.q_medium, "hard": args.q_hard}
        first = [c for lv, _, _ in DIFF for c in buckets[lv][:quota[lv]]]
        rest = [c for lv, _, _ in DIFF for c in buckets[lv][quota[lv]:]]
        rest.sort(key=lambda c: -c["k"])
        # two passes: honour the quota first, then fill the document up with
        # whatever is left (a failed realise must not cost a slot)
        cands = first + rest
        quota_left = dict(quota)

        doc_id = f"{split}_d{d:05d}"
        doc_n += 1
        anchor_use[specs[0].uid] += 1
        level_name = "short" if nseg <= 30 else ("medium" if nseg <= 80 else "long")

        (outdir / "documents" / f"{doc_id}.json").write_text(
            json.dumps([s["text"] for s in segments], ensure_ascii=False, indent=0),
            encoding="utf-8")

        hazards = []
        if any(len(sp.panels) > 1 for sp in specs):
            hazards.append("hsplit")
        if any(sp.uid.endswith("_prev") for sp in specs):
            hazards.append("sibling")
        if any(s["kind"] == "noise" for s in segments):
            hazards.append("page_noise")
        if split_rows:
            hazards.append("row_split")
        if fmt_used:
            hazards.append("numfmt")

        meta = {
            "doc": doc_id, "split": split, "level": args.level,
            "hazards": hazards, "n_segments": nseg,
            "n_pages": max(s["page"] for s in segments) + 1,
            "segments": [{"seg": i, "kind": s["kind"], "page": s["page"],
                          "spec": s["spec"], "panel": s.get("panel"),
                          "cols": s.get("cols"), "header": bool(s.get("header")),
                          "header_rows": s.get("header_rows") or 0,
                          "hdr": s.get("hdr")}
                         for i, s in enumerate(segments)],
            "tables": [{"spec": i, "name": sp.uid, "cols": sp.cols,
                        "n_rows": len(sp.rows), "header_mode": sp.header_mode,
                        "hdr_levels": sp.hdr_levels,
                        "hdr_colspan_max": max((cs for lv in (sp.hdr or [])
                                                for _t, cs, _r in lv), default=1),
                        "cols_subset": sp.cols_subset, "caption": sp.caption,
                        "row_idx": sp.row_idx,
                        "panels": [{"cols": [sp.cols[c] for c in p]} for p in sp.panels],
                        "fragments": frags[i]}
                       for i, sp in enumerate(specs)],
            "gold_table_partition": [[f["seg"] for f in frags[i]]
                                     for i in range(len(specs))],
        }
        (outdir / "documents" / f"{doc_id}.meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

        n_add = 0
        for c in cands:
            if n_add >= args.facts_per_doc:
                break
            sp = specs[c["si"]]
            if c["k"] < args.min_k:
                continue
            # A record whose row was cut across a page boundary is ambiguous to
            # any reader that cannot tell the halves apart -- and on a *filler*
            # table nothing marks the halves as the same record at all.  Skip
            # the group for every spec, not just the anchor (si == 0): a
            # filler-table sum was the one fact out of 3010 that failed
            # independent recomputation.
            if any((c["si"], j) in split_rows
                   for j in range(len(sp.rows))
                   if md_cell(sp.rows[j][c["gcol"]]) == c["val"]):
                continue

            # a placeholder is not a category: "bond_type = -" is not a
            # question anyone asks
            if c["val"].strip(" .") in ("-", "—", "–", "N/A", "n/a", "NA",
                                        "?", "Unknown", "unknown", "None",
                                        "nan", "NaN"):
                continue

            # a placeholder is not a category: "bond_type = -" is not a
            # question anyone asks
            if c["val"].strip(" .") in ("-", "—", "–", "N/A", "n/a", "NA",
                                        "?", "Unknown", "unknown", "None",
                                        "nan", "NaN"):
                continue

            # Grouping by a measure gives "does weight 168 or 174 have the
            # larger total height" -- no human asks that.  Only categorical
            # columns (or very low-cardinality numeric ones such as Year) are
            # allowed to key a group.
            if c["gcol"] in c["numc"] and \
                    len({md_cell(r[c["gcol"]]) for r in sp.rows}) > 12:
                continue

            c["_frag_of_row"] = row_loc
            lv = c["diff"]
            if quota_left.get(lv, 0) <= 0 and n_add < args.facts_per_doc * 0.9:
                # keep a little room for the backfill pass
                if quota_left.get(lv, 0) <= 0 and any(quota_left.values()):
                    continue
            base = realize_mix(c, specs, rng, args)
            if not base:
                continue

            chk = base.get("check") or {}
            cells = dep_cells(chk, sp)
            if not cells:
                continue
            segs = sorted({cell_loc[(c["si"], j, cc)] for j, cc in cells
                           if (c["si"], j, cc) in cell_loc})
            if not segs:
                continue
            k = len(segs)
            if k > args.max_k:          # beyond the context budget: the
                continue                # difficulty would be truncation
            diff = pick_difficulty(k)
            if diff is None:
                continue

            ev = set(segs)
            gold_ev = [sorted(ev)] + [[i] for i in range(nseg) if i not in ev]

            label = rng.random() < (stats["n_false"] + 1) / (stats["n_true"] +
                                                             stats["n_false"] + 2)
            if label:
                claim, neg_mode = base["claim"], None
            else:
                claim, neg_mode = make_negative(c, specs, rng, base)
                if claim == base["claim"]:
                    label, neg_mode = True, None

            # A (table, group column, value, reasoning type) may be asked at most
            # once per polarity.  Without this, reusing an anchor 6 times produced
            # ~45% duplicate samples: the miner always ranks the same candidates
            # first, so the 2nd..6th reuse re-asked the same thing.  The key
            # includes the label because "is it 1433?" and "is it 1493?" are two
            # genuinely different training items, not a paraphrase.
            dkey = (sp.uid, sp.cols[c["gcol"]], c["val"], base["type"], label)
            if dkey in used_facts:
                continue
            used_facts.add(dkey)

            same_hdr = [s for s in specs if s is not sp and s.cols == sp.cols]
            blind = blind_baselines(chk, sp, cells, cell_loc, frags, same_hdr)

            facts.append({
                "fact_id": f"{doc_id}_f{n_add + 1:03d}",
                "filename": f"{args.out}/documents/{doc_id}.json",
                "split": split, "level": level_name,
                "difficulty": diff,
                "difficulty_level": "L1" if hazards else "L0",
                "layout_hazards": hazards,
                "reasoning_type": base["type"],
                "fact": claim, "question": base["question"],
                "answer": base["answer"], "label": label, "neg_mode": neg_mode,
                "evidence_segments": k,
                "evidence_segment_ids": segs,
                "gold_evidence_partition": gold_ev,
                "evidence_share": round(k / max(nseg, 1), 4),
                # A sibling panel (`<anchor_uid>_prev`) is generated inside the
                # document and is never in the pool, so a plain lookup would
                # leak the raw uid into `canon` (`wtq.table_443_prev`) and make
                # the identity column look like there are extra tables.  Carry
                # the anchor's canonical id and just mark the suffix.
                "source": {"table": sp.uid, "spec": c["si"],
                           "canon": (canon_of[sp.uid[:-5]] + "_prev"
                                     if sp.uid.endswith("_prev") and sp.uid[:-5] in canon_of
                                     else canon_of.get(sp.uid, sp.uid)),
                           "col": sp.cols[c["gcol"]], "value": c["val"]},
                "sql": base["sql"], "check": chk, "blind_baselines": blind,
            })
            n_add += 1
            quota_left[lv] = max(0, quota_left.get(lv, 0) - 1)
            stats["n_true" if label else "n_false"] += 1
            stats[(diff, base["type"])] += 1

    (outdir / "facts.json").write_text(
        json.dumps(facts, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"docs={doc_n}  facts={len(facts)} -> {outdir}")
    if args.stats:
        print("  split     :", dict(Counter(f["split"] for f in facts)))
        print("  difficulty:", dict(Counter(f["difficulty"] for f in facts)))
        print("  type      :", dict(Counter(f["reasoning_type"] for f in facts)))
        print(f"  label     : true={stats['n_true']} false={stats['n_false']}")
        ks = [f["evidence_segments"] for f in facts]
        if ks:
            print(f"  k         : min={min(ks)} max={max(ks)} mean={sum(ks)/len(ks):.1f}")
        print("  neg_mode  :", dict(Counter(f["neg_mode"] for f in facts)))
        print("  hazards   :", dict(Counter(h for f in facts for h in f["layout_hazards"])))
        for name in ("single_page", "single_table", "no_caption"):
            hit = tot = 0
            for f in facts:
                v = (f.get("blind_baselines") or {}).get(name)
                if v is None:
                    continue
                tot += 1
                hit += int(str(v) == str(f["answer"]))
            if tot:
                print(f"  blind[{name:<12}]: acc={hit/max(tot,1):.3f}  (n={tot})")
        if anchor_use:
            v = list(anchor_use.values())
            print(f"  reuse     : tables={len(v)} max={max(v)} "
                  f"mean={sum(v)/len(v):.2f}")
        # split hygiene: no table may appear in two splits
        by_s = defaultdict(set)
        for f in facts:
            by_s[f["split"]].add(f["source"].get("canon", f["source"]["table"]))
        for a in sorted(by_s):
            for b in sorted(by_s):
                if a < b:
                    ov = by_s[a] & by_s[b]
                    print(f"  overlap {a}/{b}: {len(ov)}"
                          + (f"  !! {sorted(ov)[:3]}" if ov else ""))
        for sp_ in ("train", "val", "test"):
            sub = [f for f in facts if f["split"] == sp_]
            if not sub:
                continue
            kd = Counter(f["difficulty"] for f in sub)
            td = Counter(f["reasoning_type"] for f in sub)
            print(f"  [{sp_:5}] n={len(sub):4d} "
                  f"easy={kd['easy']} medium={kd['medium']} hard={kd['hard']}  "
                  f"agg={td['aggregation']} cmp={td['comparison']} "
                  f"look={td['lookup']}")
    return 0


def main(argv=None):
    global DIFF
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=100)
    ap.add_argument("--facts-per-doc", type=int, default=9)
    ap.add_argument("--out", default="dataset_sql_v2")
    ap.add_argument("--level", type=int, default=0, choices=[0, 1])
    ap.add_argument("--min-rows", type=int, default=24)
    ap.add_argument("--anchor-rows", type=int, default=150)
    ap.add_argument("--max-reuse", type=int, default=3)
    ap.add_argument("--filler-rounds", type=int, default=12)
    ap.add_argument("--sibling-p", type=float, default=0.55)
    ap.add_argument("--max-k", type=int, default=24)
    ap.add_argument("--max-chars", type=int, default=80000)
    ap.add_argument("--q-easy", type=int, default=3)
    ap.add_argument("--q-medium", type=int, default=3)
    ap.add_argument("--q-hard", type=int, default=3)
    ap.add_argument("--min-group", type=int, default=30,
                    help="min rows sharing one value, i.e. can k>=9 ever happen")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", default=None,
                    help="alternative pool json (e.g. data/table_pool/pool_hitab.json)")
    ap.add_argument("--page-budget", type=int, default=92,
                    help="rows*cols budget per page; 92 = v2, smaller = more fragments")
    ap.add_argument("--diff-breaks", default="",
                    help="k upper bounds for easy/medium, e.g. '4,8' (v2) or '2,4' (short tables)")
    ap.add_argument("--min-k", type=int, default=1,
                    help="require at least this many evidence fragments")
    ap.add_argument("--rank-p", type=float, default=0.0,
                    help="probability of a two-step rank question")
    ap.add_argument("--w-agg", type=int, default=5)
    ap.add_argument("--w-cmp", type=int, default=4)
    ap.add_argument("--w-lkp", type=int, default=1)
    ap.add_argument("--no-facts", action="store_true",
                    help="write documents + meta only, skip question/SQL mining")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args(argv)
    if args.diff_breaks:
        a, b = [int(x) for x in args.diff_breaks.split(",")]
        DIFF = [("easy", 1, a), ("medium", a + 1, b), ("hard", b + 1, 10 ** 6)]
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
