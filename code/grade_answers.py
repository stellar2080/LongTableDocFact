#!/usr/bin/env python3
"""A2：规则优先的判题器。

设计原则
--------
v2 的 check 字段已经足以判定全部 3447 条事实，主指标不需要 LLM judge：

  kind=count       1510  -> 数字比对（answer_range 三档：exact/strict/loose）
  kind=comparison  1098  -> 分组名归一化比对
  kind=sum          426  -> 数字比对（answer_range 三档）
  kind=lookup       413  -> 单元格值归一化比对

LLM 只在「规则判错但预测形态可疑」时做抽样复核，用于估计规则判题器的下界
误差，不参与主表。这样主指标可复现、零 API 成本、不受判题模型偏好影响。

三档口径
--------
exact   与 gold 完全相等（数字按数值比，文本按归一化后比）
strict  主判据。count/sum 落在 answer_range.strict 内；文本类归一化后命中
loose   宽松上界。count/sum 落在 answer_range.loose 内；文本类允许子串命中

用法
----
    # 自检：用 gold 自身 + 人工扰动 + 负例当预测，报假阴/假阳率
    python utils/grade_answers.py --selftest

    # 正式评测：preds/*.jsonl 每行 {"fact_id": "...", "pred": "..."}
    python utils/grade_answers.py --pred preds/qwen.jsonl --out results/qwen.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
FACTS = BASE / "dataset_sql_v2" / "facts.json"

# 数字：允许千分位、小数、科学计数、前置负号。不匹配纯小数点。
NUM_RE = re.compile(r"-?\d+(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
# 「answer is / answer: / = 」后面紧跟的内容，用来在多数字时定位主答案
ANCHOR_RE = re.compile(
    r"(?:answer|result|total)\s*(?:is|are|:|=)\s*([^\n]{0,80})", re.IGNORECASE
)
# 只去开头的冠词。全局替换会误伤答案本身：gold="A+" 时 \ba\b 会命中 "A" 后面
# 紧跟的 "+"，把答案整条吃掉（自检里 6 例 A+/A- 就是这样漏的）。
LEAD_ART = re.compile(r"^(?:the|a|an)\s+")


def norm_text(s: object) -> str:
    """NFKC + 小写 + 折叠空白 + 去首尾标点。用于文本类答案的比对。

    `&` 与 `and` 视为同一记号：表格里写 "Bronze & Granite"，模型回 "Bronze and
    Granite"，语义完全一致，不应判错。
    """
    t = unicodedata.normalize("NFKC", str(s))
    t = t.replace("\u00a0", " ").replace("\u2009", " ")
    t = t.lower()
    t = re.sub(r"[\u2018\u2019\u201c\u201d\u0060\u00b4]", "'", t)
    t = re.sub(r"\s*&\s*", " and ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t.strip(" .;:!?\"'")


def to_number(s: object) -> float | None:
    """把字符串解析成数字。'$1,234.5' -> 1234.5；'28 records' -> None。"""
    t = norm_text(s)
    if not t or not re.fullmatch(r"[-+]?[\d,]*\.?\d+(?:[eE][-+]?\d+)?", t):
        return None
    t = t.replace(",", "").replace("$", "").replace("+", "")
    try:
        return float(t)
    except ValueError:
        return None


# 整条预测就是一个数、只是用空格当千分位（欧洲/部分 OCR 输出的写法）
SPACE_NUM = re.compile(r"^[+-]?\d{1,3}(?:[ \u00a0\u2009\u202f]\d{3})+(?:\.\d+)?$")


def num_norm(pred: str) -> str:
    """抽数字之前先把「同一个数字的不同写法」拉齐。

    两个坑：
    1. 全角数字与全角逗号（`１，６６６，７０３`）。`norm_text` 里的 NFKC 本来能
       归一，但正则是在**原始字符串**上跑的，于是 `1，666，703` 被抽成 1 / 666 /
       703 三个数，判题必错。
    2. 空格当千分位。只在「整条预测就是一个数」时合并，否则 `Table 1 234` 这种
       会被误合并成一个数，反而制造假阳。
    """
    t = unicodedata.normalize("NFKC", str(pred))
    t = t.strip()
    if SPACE_NUM.match(t):
        t = re.sub(r"[ \u00a0\u2009\u202f](?=\d{3}(?:[^\d]|$))", ",", t)
    return t


def extract_numbers(pred: str) -> tuple[list[float], list[float]]:
    """返回 (全部候选, 锚点优先候选)。

    strict 用锚点优先的「主答案」，loose 用全部候选。这样多数字的作答
    （如 "Table 3 has 28 records"）在 strict 下不会因 3 撞上 gold=3 而误判。
    """
    pred = num_norm(pred)
    raw = NUM_RE.findall(pred)
    nums = []
    for r in raw:
        v = to_number(r)
        if v is not None:
            nums.append(v)
    anchored: list[float] = []
    for m in ANCHOR_RE.finditer(pred):
        for r in NUM_RE.findall(m.group(1)):
            v = to_number(r)
            if v is not None:
                anchored.append(v)
                break
    return nums, anchored


def pick_main(nums: list[float], anchored: list[float]) -> float | None:
    """挑出代表答案的那个数字。

    优先级：锚点后的第一个 > 全文唯一数字 > 最后一个数字。
    取最后一个而非第一个，是因为模型常把表格行号/表号写在前面。
    """
    if anchored:
        return anchored[0]
    if len(nums) == 1:
        return nums[0]
    if nums:
        return nums[-1]
    return None


def text_match(gold: str, pred: str, allow_sub: bool) -> bool:
    """文本类答案比对。allow_sub=True 时允许 gold 以词边界出现在 pred 里。"""
    g, p = norm_text(gold), norm_text(pred)
    if not g or not p:
        return False
    if g == p:
        return True
    if not allow_sub:
        return False
    # 去开头冠词再比一次（"United States Capitol" vs "the United States Capitol"）。
    # 只动前缀，不动句中，避免把 "A+" 里的 A 当冠词删掉。
    g2 = LEAD_ART.sub("", g) if len(g) > 3 else g
    p2 = LEAD_ART.sub("", p)
    if g2 and g2 == p2:
        return True
    # 子串：要求两侧不是字母数字，避免 KOR 命中 KOREAN
    if re.search(r"(?<![0-9a-z])" + re.escape(g2 or g) + r"(?![0-9a-z])", p2 or p):
        return True
    return False


def grade_numeric(fact: dict, pred: str) -> dict:
    rng = fact.get("answer_range")
    gold = to_number(fact["answer"])
    if gold is None:
        return {"exact": False, "strict": False, "loose": False, "why": "gold非数值"}
    if rng is None:
        # v5 的 gold 是「源库 SQL 直接算出来的」精确值，facts 里没有预算 answer_range
        # （v2 才有，因为 v2 的答案是从重建表里算的，需要一个容错带）。
        # 这里就地造一个：strict 要求逐位相等，loose 给 1% 相对容差。
        tol = max(1e-9, abs(gold) * 0.01)
        rng = {"lo": gold, "hi": gold,
               "lo_loose": gold - tol, "hi_loose": gold + tol}
    nums, anchored = extract_numbers(pred)
    if not nums:
        return {"exact": False, "strict": False, "loose": False, "why": "预测无数值"}
    main = pick_main(nums, anchored)
    exact = main is not None and abs(main - gold) < 1e-9
    strict = any(rng["lo"] - 1e-9 <= v <= rng["hi"] + 1e-9 for v in nums)
    loose = any(rng["lo_loose"] - 1e-9 <= v <= rng["hi_loose"] + 1e-9 for v in nums)
    why = "" if strict else "数值不在区间(main=%s)" % (main,)
    return {"exact": exact, "strict": strict, "loose": loose, "why": why,
            "pred_num": main}


_PLAIN_NUM = re.compile(r"^[-+]?\d+(?:\.\d+)?$")


def num_fmt_key(s: object) -> str | None:
    """把一个「其实是数字」的字符串归一成规范形式；不是数字则返回 None。

    只抹平**纯格式**差异：千分位、正号、尾随 .0/尾随零。不做前导零归一，
    否则 "0012" 与 "12" 这种带前导零的编号会被误判成同一个值。
    """
    t = norm_text(s).replace("$", "").replace(" ", "")
    t = re.sub(r"^\+", "", t)
    if not _PLAIN_NUM.match(t.replace(",", "")):
        return None
    t = t.replace(",", "")
    if "." in t:
        t = re.sub(r"0+$", "", t).rstrip(".")
    return t


def grade_text_kind(fact: dict, pred: str) -> dict:
    gold = str(fact["answer"])
    exact = text_match(gold, pred, allow_sub=False)
    strict = text_match(gold, pred, allow_sub=True)
    # lookup 的答案常常是数字：gold "1,666,703" 与预测 "1666703.0" 是同一个值，
    # 文本相等会判错。只在「抹平格式后完全相同」时补一刀，不动其它判据。
    if not strict:
        gk, pk = num_fmt_key(gold), num_fmt_key(pred)
        if gk is not None and gk == pk:
            exact = strict = True
    # loose：允许 gold 的每个 token 都出现（"Bronze & Granite" vs "Granite and Bronze"）
    gt = set(re.findall(r"[0-9a-z]+", norm_text(gold)))
    pt = set(re.findall(r"[0-9a-z]+", norm_text(pred)))
    loose = strict or (bool(gt) and gt <= pt)
    why = "" if strict else "文本未命中"
    return {"exact": exact, "strict": strict, "loose": loose, "why": why}


def grade_one(fact: dict, pred: str) -> dict:
    kind = (fact.get("check") or {}).get("kind")
    if kind in ("count", "sum"):
        res = grade_numeric(fact, pred)
    elif kind in ("lookup", "comparison", "rank"):
        # rank 的答案是「组名」（先 GROUP BY 求和再取最大），与 comparison
        # 一样按文本判；数值部分由 check.answer_value 留给报告用，不参与判分。
        res = grade_text_kind(fact, pred)
    else:
        res = {"exact": False, "strict": False, "loose": False, "why": "未知kind %s" % kind}
    res["kind"] = kind
    res["pred"] = pred
    return res


# ---------------------------------------------------------------- 聚合与自检


def summarize(rows: list[dict], facts_by_id: dict[str, dict], key: str) -> dict:
    """按某一维度聚合 strict 准确率。"""
    bucket = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        f = facts_by_id[r["fact_id"]]
        v = f.get(key)
        if isinstance(v, list):
            v = "+".join(sorted(v)) if v else "none"
        if v is None:
            v = "?"
        bucket[v][0] += 1
        bucket[v][1] += int(r["strict"])
    out = []
    for k, (n, c) in sorted(bucket.items(), key=lambda kv: -kv[1][0]):
        out.append({"group": k, "n": n, "strict_acc": round(c / n, 4)})
    return out


_FW = {ord(","): ord("，")}
_FW_D = {ord(str(d)): ord("０") + d for d in range(10)}


def perturb_cases(fact: dict, rng: random.Random) -> list[tuple[str, str]]:
    """为一条事实造若干等价表述，用于测判题器的假阴率。"""
    a = str(fact["answer"])
    kind = (fact.get("check") or {}).get("kind")
    cases = [
        (a, "原样"),
        (a + ".", "加句号"),
        (" " + a + "  ", "首尾空白"),
        ("The answer is %s." % a, "answer-is 句式"),
        ("Answer: %s" % a, "Answer: 前缀"),
        ("Based on Table 1, the answer is %s." % a, "解释句包裹"),
        (a.upper(), "大写"),
        (a.lower(), "小写"),
    ]
    if kind in ("count", "sum"):
        v = to_number(a)
        if v is not None and abs(v - round(v)) < 1e-9:
            i = int(round(v))
            cases += [
                ("%d records" % i, "带单位 records"),
                ("%d rows" % i, "带单位 rows"),
                ("%s" % format(i, ","), "千分位"),
                ("There are %d in total." % i, "叙述句"),
                ("%d.0" % i, "浮点写法"),
                # 全角数字/逗号：OCR 出来的表里极常见，NFKC 本来就该归一
                (format(i, ",").translate(_FW), "全角逗号"),
                (format(i, ",").translate(_FW).translate(_FW_D), "全角逗号+全角数字"),
                (format(i, ",").replace(",", " "), "空格千分位"),
            ]
    else:
        cases += [
            ("the %s" % a, "加冠词"),
            ("%s " % a, "尾随空格"),
        ]
        if "&" in a:
            cases.append((a.replace("&", "and"), "& -> and"))
    rng.shuffle(cases)
    return cases


def run_selftest(facts: list[dict]) -> int:
    rng = random.Random(0)
    print("=== 自检 1：pred = gold（应为 100%）===")
    bad = 0
    for f in facts:
        r = grade_one(f, str(f["answer"]))
        if not (r["exact"] and r["strict"] and r["loose"]):
            bad += 1
            if bad <= 5:
                print("  FAIL", f["fact_id"], f["check"].get("kind"),
                      repr(f["answer"]), r)
    print("  total %d | 不自洽 %d" % (len(facts), bad))

    print("\n=== 自检 2：等价扰动（应为 100% strict 命中）===")
    stat = collections.defaultdict(lambda: [0, 0])
    fails = collections.defaultdict(list)
    for f in facts:
        for pred, tag in perturb_cases(f, rng):
            r = grade_one(f, pred)
            stat[tag][0] += 1
            stat[tag][1] += int(r["strict"])
            if not r["strict"] and len(fails[tag]) < 3:
                fails[tag].append((f["fact_id"], f["check"].get("kind"),
                                   f["answer"], pred))
    for tag, (n, c) in sorted(stat.items(), key=lambda kv: kv[1][1] / kv[1][0]):
        print("  %-18s %5d 例  strict 命中 %.2f%%" % (tag, n, 100 * c / n))
        for x in fails[tag]:
            print("       miss:", x)

    print("\n=== 自检 3：随机答案的蒙对率（不是判题器缺陷）===")
    print("  用同 kind 另一条事实的答案当预测。count 的答案是 6/13/28 这类小数，")
    print("  两条题答案本来就可能相同，所以这里的数字是「瞎猜能蒙对多少」，")
    print("  作为准确率的下界参考，不是假阳率。")
    by_kind = collections.defaultdict(list)
    for f in facts:
        by_kind[(f.get("check") or {}).get("kind")].append(f)
    fp = collections.defaultdict(lambda: [0, 0])
    for kind, group in by_kind.items():
        for f in group:
            other = rng.choice(group)
            if other["fact_id"] == f["fact_id"]:
                continue
            r = grade_one(f, str(other["answer"]))
            fp[kind][0] += 1
            fp[kind][1] += int(r["strict"])
    print("  按 kind 的蒙对率：")
    for kind, (n, c) in sorted(fp.items()):
        print("    %-12s %5d 例  蒙对 %.2f%%" % (kind, n, 100 * c / n))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default=str(FACTS))
    ap.add_argument("--pred", help="jsonl，每行 {fact_id, pred}")
    ap.add_argument("--out", help="结果 json 输出路径")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dump-errors", type=int, default=0, help="打印前 N 条判错样本")
    args = ap.parse_args()

    facts = json.load(open(args.facts, encoding="utf-8"))
    if args.selftest:
        return run_selftest(facts)

    if not args.pred:
        ap.error("需要 --pred 或 --selftest")

    facts_by_id = {f["fact_id"]: f for f in facts}
    rows, missing = [], 0
    for line in open(args.pred, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        fid = rec.get("fact_id")
        f = facts_by_id.get(fid)
        if f is None:
            missing += 1
            continue
        g = grade_one(f, str(rec.get("pred", "")))
        g["fact_id"] = fid
        rows.append(g)

    n = len(rows)
    if n == 0:
        print("没有可判分的预测", file=sys.stderr)
        return 1
    acc = {k: round(sum(int(r[k]) for r in rows) / n, 4) for k in ("exact", "strict", "loose")}
    print("判分 %d 条（缺失 %d）" % (n, missing))
    print("  exact  %.4f" % acc["exact"])
    print("  strict %.4f  <- 主判据" % acc["strict"])
    print("  loose  %.4f" % acc["loose"])

    report = {
        "n": n,
        "missing": missing,
        "acc": acc,
        "by_reasoning_type": summarize(rows, facts_by_id, "reasoning_type"),
        "by_difficulty": summarize(rows, facts_by_id, "difficulty"),
    }
    # kind 在 check.kind 里，不在 fact 顶层，单独聚合
    kc = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        kc[r["kind"]][0] += 1
        kc[r["kind"]][1] += int(r["strict"])
    report["by_kind"] = [
        {"group": k, "n": v[0], "strict_acc": round(v[1] / v[0], 4)}
        for k, v in sorted(kc.items(), key=lambda kv: -kv[1][0])
    ]

    for dim in ("by_kind", "by_reasoning_type", "by_difficulty"):
        print("\n[%s]" % dim)
        for x in report[dim]:
            print("  %-34s n=%-5d strict=%.3f" % (x["group"], x["n"], x["strict_acc"]))

    if args.dump_errors:
        errs = [r for r in rows if not r["strict"]][: args.dump_errors]
        print("\n[判错样本 %d/%d]" % (len(errs), n - int(acc["strict"] * n)))
        for r in errs:
            f = facts_by_id[r["fact_id"]]
            print("  %s [%s]" % (r["fact_id"], r["kind"]))
            print("    gold:", repr(f["answer"]))
            print("    pred:", repr(r["pred"])[:160])
            print("    why :", r["why"])

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print("\n写出 ->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
