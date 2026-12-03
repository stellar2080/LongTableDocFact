#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""内容一第一实验：把真实 OCR 表格修成「能建 DDL、且列名可语义引用」的结构。

输入：OCRFlux-bench-cross 的 md_elem_list（真实港交所年报，1,681 张 HTML 表）
      —— 与 diag_exec_gap.py 同一数据，但那支只统计了失败率，这支做修复。

修复链（每一步都可单独关掉，便于消融）：
  L1 表头分层   合并单元格展开后，把多级表头拼成单层列名（`期末余额` + `2025`）
  L2 空名补齐   仍为空的用上一级/左边最近的非空名补齐，最终兜底 col_N
  L3 重名消歧   表内重名加 _2/_3 后缀
  L4 值规范化   NFKC、去千分位、括号负数、去掉货币/百分号

度量（核心不是「建表成功」而是「列名还能不能被人/模型引用」）：
  ddl_ok        修复后能否 CREATE TABLE + INSERT
  unique        列名表内唯一
  fallback      兜底 col_N 的列占比 —— 这些列在有语义的查询里不可引用
  header_rows   识别出的表头行数分布（1 是正常，>1 说明有合并表头）
"""
import json, re, sqlite3, collections, html as htmllib, unicodedata

PATH = "/home/zhuzhixing/data/OCRFlux-bench-cross/data.jsonl"

TBL_RE = re.compile(r"<table\b.*?</table>", re.S | re.I)
ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.S | re.I)
CELL_RE = re.compile(r"<t([dh])\b([^>]*)>(.*?)</t\1>", re.S | re.I)
SPAN_RE = re.compile(r"(row|col)span\s*=\s*[\"']?(\d+)", re.I)
BR_RE = re.compile(r"<br\s*/?>", re.I)
ANYTAG = re.compile(r"<[^>]+>")
WS = re.compile(r"\s+")
NUMERIC = re.compile(r"^[(\-–—]?\s*(HK\$|US\$|\$|RMB|¥)?\s*[\d,]+(\.\d+)?\s*[)\-–—]?\s*%?$")


def clean(s):
    s = BR_RE.sub(" ", s)
    s = ANYTAG.sub("", s)
    s = htmllib.unescape(s)
    return WS.sub(" ", s).strip()


def is_numeric_cell(s):
    t = s.strip()
    if not t or t in {"-", "—", "–", "n/a", "N/A", "Nil", "nil"}:
        return False
    return bool(NUMERIC.match(t))


def parse_html_table(t):
    """展开 rowspan/colspan，返回 grid（每行等长）。"""
    grid, n_span = [], 0
    raw = []
    for rm in ROW_RE.finditer(t):
        row = []
        for cm in CELL_RE.finditer(rm.group(1)):
            txt = clean(cm.group(3))
            cs = rs = 1
            for m in SPAN_RE.finditer(cm.group(2)):
                if m.group(1).lower() == "col":
                    cs = int(m.group(2))
                else:
                    rs = int(m.group(2))
            if cs > 1 or rs > 1:
                n_span += 1
            row.append((txt, cs, rs))
        if row:
            raw.append(row)
    if not raw:
        return None, 0

    out, pending = [], {}          # pending: col -> (剩余行数, 文本)
    for row in raw:
        line, ci, cells = [], 0, list(row)
        while cells:
            while ci in pending:   # 先填上方的 rowspan
                rem, t0 = pending[ci]
                line.append(t0)
                if rem - 1 <= 0:
                    del pending[ci]
                else:
                    pending[ci] = (rem - 1, t0)
                ci += 1
            txt, cs, rs = cells.pop(0)
            for _ in range(cs):
                line.append(txt)
                if rs > 1:
                    pending[ci] = (rs - 1, txt)
                ci += 1
        while ci in pending:
            rem, t0 = pending[ci]
            line.append(t0)
            if rem - 1 <= 0:
                del pending[ci]
            else:
                pending[ci] = (rem - 1, t0)
            ci += 1
        out.append(line)
    w = max(len(r) for r in out)
    out = [(r + [""] * w)[:w] for r in out]
    return out, n_span


YEAR_CELL = re.compile(r"^\(?'?((?:19|20)\d{2})\)?'?年?$")
YEARISH_CELL = re.compile(
    r"^(?:\d{1,2}\s+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+'?((?:19|20)\d{2})$",
    re.I)


def year_of(cell):
    """格子的年份值（纯年份或「31 December 2020」这类），否则 None。"""
    t = unicodedata.normalize("NFKC", str(cell)).strip()
    m = YEAR_CELL.match(t) or YEARISH_CELL.match(t)
    return int(m.group(1)) if m else None


def is_year_header_row(row):
    """首行是否为「横排年份」表头。

    财报最典型的表头就是裸年份（`['', '2020', '2019']`）。它会被
    「数值格多 → 判无表头」的规则吃掉，因为 2020/2019 也是数字。
    区分点是**排列方向**：表头的年份横排且单调（2021, 2020），
    而数据里的年份在同一列纵向排列，行内不会出现 2 个单调年份。
    """
    yrs = [(j, v) for j, v in enumerate(year_of(c) for c in row) if v is not None]
    if len(yrs) < 2:
        return False
    seq = [v for _, v in yrs]
    inc = all(b > a for a, b in zip(seq, seq[1:]))
    dec = all(b < a for a, b in zip(seq, seq[1:]))
    return inc or dec


def detect_header_rows(grid, max_h=3):
    """表头行数。判据：首行若是数据（数值格多）则无表头；否则看第 2 行是否仍是标签。"""
    if not grid:
        return 0
    r0 = grid[0]
    if sum(is_numeric_cell(c) for c in r0) >= max(2, len(r0) * 0.5):
        # 例外：横排单调年份是表头，不是数据（港交所年报典型形态）
        if not is_year_header_row(r0):
            return 0                          # 整表无表头，首行就是数据
    h = 1
    while h < max_h and h < len(grid):
        nxt = grid[h]
        nd = sum(is_numeric_cell(c) for c in nxt)
        nonblank = sum(1 for c in nxt if c.strip())
        blank = len(nxt) - nonblank
        prev = grid[h - 1]
        same = sum(1 for a, b in zip(nxt, prev) if a.strip() and a.strip() == b.strip())
        labelish = nd <= max(1, len(nxt) * 0.34)
        # 表头行必须是「结构行」：至少 2 个非空，或与上一行有 ≥2 处同名（跨列合并）。
        # 否则是「首列有标签、其余空」的稀疏数据行，例如 ['At 1 January 2020','','','']
        structural = nonblank >= 2 or same >= 2
        if labelish and structural and (blank >= 1 or same >= 1):
            h += 1
        else:
            break
    return h


def compose_names(grid, h, use_layers=True, blank_fill=True, short=False):
    """把 h 行表头拼成单层列名。short=True 只取最下一级（引用成本最低）。"""
    w = len(grid[0]) if grid else 0
    if h == 0:
        return [f"col_{j+1}" for j in range(w)]
    names = []
    for j in range(w):
        if short:
            nm = ""
            for i in range(h - 1, -1, -1):
                if grid[i][j].strip():
                    nm = grid[i][j].strip()
                    break
        elif use_layers:
            parts = []
            for i in range(h):
                v = grid[i][j].strip()
                if v and (not parts or parts[-1] != v):   # 合并单元格会重复同名
                    parts.append(v)
            nm = " ".join(parts)
        else:
            nm = grid[0][j].strip() or (grid[1][j].strip() if h > 1 else "")
        nm = unicodedata.normalize("NFKC", nm)
        nm = WS.sub(" ", nm).strip(" .:：")
        names.append(nm)

    if blank_fill:
        last = ""
        for j in range(w):
            if names[j]:
                last = names[j]
            elif last:
                names[j] = last                       # 用左边最近的非空名补
    for j in range(w):
        if not names[j] or NUMERIC.match(names[j]):
            names[j] = f"col_{j+1}"
    return names


def dedupe(names):
    # SQLite 的列名大小写不敏感：`N` 与 `n` 同时存在时 CREATE TABLE 直接报
    # duplicate column name。所以按 casefold 记重，输出的仍是原名。
    seen, out = collections.Counter(), []
    for nm in names:
        k = nm.casefold()
        if seen[k] == 0:
            out.append(nm)
        else:
            out.append(f"{nm}_{seen[k]+1}")
        seen[k] += 1
    return out


def norm_value(v):
    """把「一个单元格的数值外观」压成纯数字串；不是数字就原样返回。

    顺序很重要（这里踩过两次）：
      1. **先展开括号负数，再剥货币符号** —— 否则 `($1,234)` 会变成 `-$1234`，
         前缀正则 `^(HK|US|RMB)?\\$` 匹配不到，float 失败，整列退回 NULL。
      2. **逗号最后去** —— 前面任何一步都可能再引入逗号。
    实测：按旧顺序，括号+货币组合会让 SUM 少加该行（静默偏小）。
    """
    s = unicodedata.normalize("NFKC", str(v)).strip()
    if not s:
        return ""
    t = s.replace(" ", "")
    neg = False
    if t.startswith("(") and t.endswith(")"):
        neg, t = True, t[1:-1].strip()
    t = t.replace("–", "-").replace("—", "-")
    # 货币前缀：`RMB` 后面不一定带 `$`（真实年报里 `RMB99,999,999` 很常见），
    # 旧正则写成 `^(HK|US|RMB)?\$` 强制要 `$`，导致这类格全部解析失败。
    t = re.sub(r"^(?:HK|US)?\$|^(?:RMB|HKD|USD|CNY|NT)\s*\$?|^[¥￥]", "", t,
               flags=re.I).strip()
    t = t.rstrip("%").strip()
    t = t.replace(",", "")
    # 会计表里的 `18.` / `.99` 是同一格的两种写法，规范化成 `18` / `0.99`
    if re.fullmatch(r"-?\d+\.", t):
        t = t[:-1]
    elif re.fullmatch(r"-?\.\d+", t):
        t = t.replace(".", "0.", 1)
    if not re.fullmatch(r"-?\d+(\.\d+)?", t):
        return s
    if neg and not t.startswith("-"):
        t = "-" + t
    return t


def try_build(names, rows):
    con = sqlite3.connect(":memory:")
    try:
        con.execute('CREATE TABLE "t" (%s)' % ", ".join(f'"{n}" TEXT' for n in names))
        if rows:
            con.executemany('INSERT INTO "t" VALUES (%s)' % ",".join("?" * len(names)), rows)
        return True, ""
    except Exception as ex:
        return False, type(ex).__name__
    finally:
        con.close()


def main():
    stats = collections.defaultdict(collections.Counter)
    lens = collections.defaultdict(list)
    tot = collections.Counter()
    header_hist = collections.Counter()
    fb_by_h = collections.defaultdict(lambda: [0, 0])
    examples = []

    with open(PATH) as f:
        for line in f:
            d = json.loads(line)
            for key in ("md_elem_list_1", "md_elem_list_2"):
                for e in (d.get(key) or []):
                    if not isinstance(e, str):
                        continue
                    for t in TBL_RE.findall(e):
                        grid, n_span = parse_html_table(t)
                        if not grid:
                            continue
                        tot["tables"] += 1
                        if n_span:
                            tot["merged"] += 1
                        h = detect_header_rows(grid)
                        header_hist[h] += 1
                        rows = [[norm_value(c) for c in r] for r in grid[h:]]
                        rows_full = [[norm_value(c) for c in r] for r in grid[1:]]

                        variants = {
                            # true_raw 完全复刻 diag_exec_gap.py 的口径：grid[0] 直接当列名，
                            # 不做 h 检测、不做 NFKC。用于与「32.6% 失败」对齐。
                            "true_raw": ([WS.sub(" ", c).strip() for c in grid[0]], False, rows_full),
                            "raw": (compose_names(grid, h, False, False), False, rows),
                            "layers": (compose_names(grid, h, True, True), False, rows),
                            "layers+dedupe": (compose_names(grid, h, True, True), True, rows),
                            "short+dedupe": (compose_names(grid, h, short=True), True, rows),
                        }
                        for tag, (names, do_dd, rws) in variants.items():
                            if do_dd:
                                names = dedupe(names)
                            ok, why = try_build(names, rws)
                            st = stats[tag]
                            st["n"] += 1
                            st["ddl_ok"] += int(ok)
                            if not ok:
                                st["fail_" + why] += 1
                            uniq = len(set(names)) == len(names)
                            st["unique"] += int(uniq)
                            fb = sum(1 for n in names if re.fullmatch(r"col_\d+", n))
                            st["ncol"] += len(names)
                            st["fallback"] += fb
                            lens[tag].extend(len(n) for n in names)
                            if not uniq:
                                st["dup_tables"] += 1
                        if len(examples) < 5 and h >= 2:
                            examples.append((h, grid[:h],
                                             compose_names(grid, h, True, True)[:6],
                                             compose_names(grid, h, short=True)[:6]))
                        nm_full = dedupe(variants["layers+dedupe"][0])
                        fb_by_h[h][0] += sum(1 for n in nm_full if re.fullmatch(r"col_\d+", n))
                        fb_by_h[h][1] += len(nm_full)

    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(len(xs) * p))] if xs else 0
    print(f"tables={tot['tables']}  merged_cells={tot['merged']} "
          f"({tot['merged']/max(1,tot['tables']):.3f})")
    print(f"表头行数分布: {dict(sorted(header_hist.items()))}")
    print(f"h=0（无表头，列名全靠兜底）: {header_hist[0]} "
          f"({header_hist[0]/max(1,tot['tables']):.3f})")

    print(f"\n{'variant':<16}{'n':>6}{'ddl_ok':>9}{'unique':>9}{'fallback':>10}"
          f"{'len_p50':>9}{'len_p90':>9}")
    for tag in ("true_raw", "raw", "layers", "layers+dedupe", "short+dedupe"):
        st = stats[tag]
        n = max(1, st["n"])
        print(f"{tag:<16}{st['n']:>6}{st['ddl_ok']/n:>9.4f}{st['unique']/n:>9.4f}"
              f"{st['fallback']/max(1,st['ncol']):>10.4f}"
              f"{q(lens[tag], .5):>9}{q(lens[tag], .9):>9}")
        if st["ddl_ok"] < st["n"]:
            print("    failures:", {k: v for k, v in st.items() if k.startswith("fail_")})

    print("\n兜底列占比（layers+dedupe）按表头行数:")
    for h in sorted(fb_by_h):
        a, b = fb_by_h[h]
        print(f"  h={h}  fallback={a/max(1,b):.4f}  ({a}/{b})")

    print("\n多级表头样例（全路径 vs 短名）:")
    for h, hdr, full, short in examples:
        print(f"  h={h}")
        for r in hdr:
            print("    ", r[:6])
        print("    full :", full)
        print("    short:", short)


if __name__ == "__main__":
    main()
