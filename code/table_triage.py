#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""内容一：表格块分诊（triage）—— 进候选池之前先问「它能干什么」。

上一版把版式表当二分类，用「有无数值列」做代理交叉验证，
结果发现这个代理本身有假阳性：目录页 `APPROACH | 2`、`釋義 | 85`
的第二列是页码，被当成可聚合数值。

所以改成**分诊**：不是「是/不是表」，而是「这张表能回答哪类问题」。
下游主实验的三类题型正好对应三个能力：

    aggregate  count / sum / comparison 都需要数值列
    lookup     只需要文本列（`Name in Chinese | 国泰君安`）
    toc        目录/索引 —— 两列，第二列是页码，没有任何可比较实体
    empty      数据行 < 2，建库成功但答不出任何东西
    not_table  表头是整段正文（版式表格），根本不是数据

顺序有意义：先挡「不是表」，再挡「空壳」，再挡「目录」，最后才看有没有数值列。

用法：
    from table_triage import triage
    kind = triage(grid)["kind"]
"""
from __future__ import annotations

import re

from repair_schema import (
    compose_names, dedupe, detect_header_rows, is_numeric_cell)

SENT = re.compile(r"[.。;；]\s|\s(and|the|of|that|which|are|is|include)\s", re.I)
INT = re.compile(r"^\d{1,3}$")


def blank_ratio(rows):
    if not rows:
        return 1.0
    tot = sum(len(r) for r in rows)
    nb = sum(1 for r in rows for c in r if c.strip())
    return 1 - nb / max(1, tot)


def num_cols(body, thr=0.6):
    """返回可聚合的数值列下标列表（宽松：允许括号负数/货币/百分号）。"""
    if len(body) < 2:
        return []
    out = []
    w = max(len(r) for r in body)
    for j in range(w):
        vals = [r[j] for r in body if j < len(r) and r[j].strip()]
        if len(vals) < 2:
            continue
        num = sum(1 for v in vals if is_numeric_cell(v))
        if num >= 2 and num / len(vals) >= thr:
            out.append(j)
    return out


def looks_toc(body):
    """目录/索引：末列是 1–500 的页码且大体递增，前面的列是短标题。

    上一版要求「2 列 + 首列不含数字」，把 `IFRS 17 | 修订 | 120` 这类
    会计准则编号挡掉了，只抓到 3 张（0.18%），明显低估。
    放宽：2–3 列、末列是页码、首列不是纯数字、标题不过长。
    """
    if len(body) < 4:
        return False
    widths = {len(r) for r in body if any(c.strip() for c in r)}
    if len(widths) != 1:
        return False
    w = widths.pop()
    if not (2 <= w <= 3):
        return False
    pages, heads = [], []
    for r in body:
        b = r[-1].strip() if r else ""
        if not b:
            continue
        if not INT.match(b.replace(",", "")):
            return False
        p = int(b.replace(",", ""))
        if not (1 <= p <= 500):
            return False
        pages.append(p)
        heads.append(r[0].strip() if r else "")
    if len(pages) < 4:
        return False
    if any(re.fullmatch(r"[\d,.\s]+", h) for h in heads if h):
        return False                      # 首列是纯数字 -> 不是标题
    if any(len(h) > 80 for h in heads):
        return False
    inc = sum(1 for x, y in zip(pages, pages[1:]) if y >= x)
    return inc / max(1, len(pages) - 1) >= 0.8


def triage(grid):
    """返回 kind 及关键统计。"""
    h = detect_header_rows(grid)
    hdr = grid[:h] if h else grid[:1]
    body = grid[h:]
    hlens = [len(c) for r in hdr for c in r if c.strip()]
    mx = max(hlens) if hlens else 0
    avg = sum(hlens) / len(hlens) if hlens else 0
    ncol = len(grid[0]) if grid else 0
    info = dict(
        h=h, ncol=ncol, nrow=len(body), max_head=mx, avg_head=avg,
        blank=blank_ratio(body), numeric=num_cols(body),
    )

    # 1 目录/索引页（必须在 empty 之前：短目录片段行数少，会被 empty 先吃掉）
    if looks_toc(body):
        info["kind"] = "toc"
        info["why"] = "末列是页码且递增"
        return info

    # 2 空壳：数据行不够，或整片空白且没有任何数值列
    #
    # 不能用「空白率 > 阈值」单独判空：会计权益变动表天生稀疏
    # （`一、上年期末余额 | 51,000,000 | | | | 154,637,328 |`），
    # 合并单元格展开后空白率 0.62–0.87，却有 3–7 个数值列。
    # 实测 292 张 empty 里 24 张（8.2%）属于这种误杀，改判据后归位。
    filled = sum(1 for r in body for c in r if c.strip())
    if len(body) < 2 or (not info["numeric"] and filled < 4):
        info["kind"] = "empty"
        info["why"] = f"数据行={len(body)} 填充={filled} 空白={info['blank']:.2f}"
        return info

    # 3 不是表：表头就是整段正文（版式表格）
    texty = mx > 200 or (avg > 60 and any(SENT.search(c) for r in hdr for c in r))
    if texty and not info["numeric"]:
        info["kind"] = "not_table"
        info["why"] = f"表头最长={mx} 均长={avg:.0f}"
        return info

    # 4 纯文本表：只能做 lookup
    if not info["numeric"]:
        info["kind"] = "text_only"
        info["why"] = "无数值列"
        return info

    info["kind"] = "aggregate"
    info["why"] = f"{len(info['numeric'])} 个数值列"
    return info
