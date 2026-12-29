"""README blocks for the column-generation experiment (called by check_readme.py).

Every number comes from results/colgen.json, results/colgen_example.json, results/colgen_mutation.json
or data/optima; nothing is typed by hand.
"""
from __future__ import annotations

import json
import math

import numpy as np
from common import RESULTS

from vrptw.optima import published

FAMS = ["C1", "C2", "R1", "R2", "RC1", "RC2"]


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def pct(x, nd=2):
    return f"{round(float(x), nd) + 0.0:.{nd}f}%"


def runs(d, stage):
    return {r["instance"]: r for r in d["stages"][stage]["runs"]}


def gap(value, optimum):
    """How far below (bounds) or above (plans) the optimum, in percent of the optimum."""
    return abs(value - optimum) / optimum * 100


def up(x):
    """Round up to one decimal, as the published bounds are."""
    return round(math.ceil(x * 10 - 1e-4) / 10, 1)


def summary(d):
    """All headline numbers in one place; the tests check them again from the raw records."""
    bp, arc, alns, copt = (runs(d, s) for s in ("bp25", "arc25", "alns25", "bp25_copt"))
    bp50, alns50, arc50 = runs(d, "bp50"), runs(d, "alns50"), runs(d, "arc50_relaxation")
    p25, p50 = published(25), published(50)
    solved = [n for n in bp if bp[n]["optimal"]]
    solved50 = [n for n in bp50 if bp50[n]["optimal"]]
    both = [n for n in solved if copt[n]["optimal"]]
    ten = d["stages"]["solvers10"]["runs"]
    hits = [n for n in alns if min(a["distance"] for a in alns[n]["alns"]) <= p25[n]["optimum"] + 1e-6]
    return {
        "n25": len(bp), "bp": len(solved), "arc": sum(r["optimal"] for r in arc.values()),
        "match": sum(abs(bp[n]["distance"] - p25[n]["optimum"]) < 1e-6 for n in solved),
        "arc_match": sum(abs(arc[n]["distance"] - p25[n]["optimum"]) < 1e-6 for n in arc if arc[n]["optimal"]),
        "bp_gap": float(np.mean([gap(bp[n]["root_bound"], p25[n]["optimum"]) for n in bp])),
        "bp_gap_max": max((gap(bp[n]["root_bound"], p25[n]["optimum"]), n) for n in bp),
        "arc_open": sum(not r["optimal"] for r in arc.values()),
        "arc_open_gap": float(np.mean([gap(arc[n]["bound"], p25[n]["optimum"]) for n in arc if not arc[n]["optimal"]])),
        "arc_gap": float(np.mean([gap(arc[n]["relaxation"], p25[n]["optimum"]) for n in arc])),
        "tight": sum(abs(bp[n]["root_bound"] - p25[n]["optimum"]) < 1e-4 for n in bp),
        "root_same": sum(up(bp[n]["root_bound"]) == p25[n]["root_bound"] for n in bp),
        "alns_hit": len(hits), "alns_miss": sorted(set(alns) - set(hits)),
        "alns_miss_unproven": [n for n in alns if n not in hits and not arc[n]["optimal"]],
        "alns_gap": float(np.mean([gap(a["distance"], p25[n]["optimum"]) for n in alns for a in alns[n]["alns"]])),
        "alns_worst": max((gap(a["distance"], p25[n]["optimum"]), n) for n in alns for a in alns[n]["alns"]),
        "n50": len(bp50), "bp50": len(solved50),
        "match50": sum(abs(bp50[n]["distance"] - p50[n]["optimum"]) < 1e-6 for n in solved50),
        "bp50_gap": float(np.mean([gap(bp50[n]["root_bound"], p50[n]["optimum"]) for n in bp50 if bp50[n]["root_bound"]])),
        "arc50_gap": float(np.mean([gap(arc50[n]["relaxation"], p50[n]["optimum"]) for n in arc50])),
        "root_same50": sum(up(bp50[n]["root_bound"]) == p50[n]["root_bound"] for n in bp50 if bp50[n]["root_bound"]),
        "root_low50": [n for n in bp50 if up(bp50[n]["root_bound"]) < p50[n]["root_bound"]],
        "root_low50_max": max((p50[n]["root_bound"] - up(bp50[n]["root_bound"]) for n in bp50), default=0.0),
        "open50": sorted(n for n in bp50 if not bp50[n]["optimal"]),
        "alns50_hit": sum(min(a["distance"] for a in alns50[n]["alns"]) <= p50[n]["optimum"] + 1e-6 for n in alns50),
        "alns50_gap": float(np.mean([gap(a["distance"], p50[n]["optimum"]) for n in alns50 for a in alns50[n]["alns"]])),
        "copt_both": len(both), "copt_same": sum(abs(bp[n]["distance"] - copt[n]["distance"]) < 1e-6 for n in both),
        "copt_root_same": sum(abs(bp[n]["root_bound"] - copt[n]["root_bound"]) < 1e-3 for n in copt),
        "ten": len(ten), "ten_same": sum(r["highs"]["optimal"] and r["copt"]["optimal"]
                                         and abs(r["highs"]["distance"] - r["copt"]["distance"]) < 1e-6 for r in ten),
    }


# ----------------------------------------------------------------------------- blocks

def block_lead(d):
    s = summary(d)
    return (f"最近加入的部分：用列生成（一条路线当作一个变量，边算边添路线）求解同一个问题。25 个客户的 {s['n25']} 个公开算例，"
            f"计算时间上限相同（每个 {d['cpu_limit_seconds']:.0f} 秒），原来的整数规划证明最优 {s['arc']} 个，列生成证明 {s['bp']} 个，"
            f"其中 {s['match']} 个与文献公布的最优值相同。那个整数规划是本项目自己写的基本写法，没有另加割平面，"
            f"所以比的是两种写法，不是求解器的好坏。这一部分是纯 Python 跑的，50 个客户只做了时间窗窄的 {s['n50']} 个，"
            f"证明了 {s['bp50']} 个；详见[下文](#1c-列生成把一条路线当作一个变量)。之后把最慢的一步改用 Rust 写，并用两版都做了时间窗宽的 50 客户算例，"
            "见 [1d](#1d-最花时间的一步改用-rust--the-slowest-step-rewritten-in-rust)。")


def block_example(d):
    rows = []
    for k, r in enumerate(d["one_vehicle_or_more"], 1):
        used = "，".join(f"{n} × {v:g}" for n, v in r["used"].items())
        new = "没有了" if r["new_route"] is None else f"{r['new_route']}：{r['new_route_cost']:g} − 价格之和 = −{-r['reduced_cost']:g}"
        rows.append([k, "、".join(r["routes"]), f"{r['objective']:g}", " / ".join(f"{p:g}" for p in r["prices"]), used, new])
    first, last = d["one_vehicle_or_more"][0], d["one_vehicle_or_more"][-1]
    two = d["two_vehicles_or_more"][-1]
    text = table(["轮次", "手里的路线", "线性规划的总距离", "价格 A / B / C", "用了哪些路线", "最划算的新路线（检验数）"], rows)
    return (text + f"\n\n线性规划的总距离从 {first['objective']:g} 降到 {last['objective']:g} 就停了：再也没有检验数为负的路线，"
            f"这时 {last['objective']:g} 才是下限（前几轮的数只是手里这几条路线能做到的，不是下限）。这时三条双客户路线各用一半，合计 {sum(last['used'].values()):g} 辆车，不是真能执行的方案。"
            f"于是按车辆数分成两半：只用 1 辆装不下 3 件货，没有方案；至少 2 辆时再做一遍列生成，下限变成 {two['objective']:g}。"
            f"手里已有总距离 {two['objective']:g} 的方案（{'、'.join(two['used'])}），上下相等，证明最优。")


def block_main(d):
    bp, arc, alns = runs(d, "bp25"), runs(d, "arc25"), runs(d, "alns25")
    p = published(25)
    rows = []
    for fam in FAMS + ["all"]:
        ns = [n for n in bp if fam == "all" or bp[n]["family"] == fam]
        opt = [n for n in ns if bp[n]["optimal"]]
        rows.append([fam if fam != "all" else "**全部**", len(ns), sum(arc[n]["optimal"] for n in ns), len(opt),
                     sum(abs(bp[n]["distance"] - p[n]["optimum"]) < 1e-6 for n in opt),
                     pct(np.mean([gap(arc[n]["relaxation"], p[n]["optimum"]) for n in ns]), 1),
                     pct(np.mean([gap(bp[n]["root_bound"], p[n]["optimum"]) for n in ns])),
                     sum(min(a["distance"] for a in alns[n]["alns"]) <= p[n]["optimum"] + 1e-6 for n in ns),
                     pct(np.mean([gap(a["distance"], p[n]["optimum"]) for n in ns for a in alns[n]["alns"]])),
                     pct(np.mean([gap(alns[n]["i1"], p[n]["optimum"]) for n in ns]), 1)])
    return (table(["族", "算例", "弧模型证明最优", "列生成证明最优", "其中与公布值相同", "弧模型的下限平均低多少",
                   "列生成的下限平均低多少", "ALNS 找到最优（5 次里任一次）", "ALNS 平均多走", "I1 平均多走"], rows)
            + f"\n\n每个算例最多用 {d['cpu_limit_seconds']:.0f} 秒处理器时间，求解器 {d['solver_threads']} 线程，同一时间只跑一个求解器进程。"
            "“下限”指去掉整数要求以后的最优值，低得越少越好；“多走”是比公布最优值长多少。"
            f"ALNS 每次 {d['alns_iterations']} 次迭代，种子 {d['seeds']}。")


def block_50(d):
    bp, alns, arc = runs(d, "bp50"), runs(d, "alns50"), runs(d, "arc50_relaxation")
    p = published(50)
    rows = []
    for fam in ["C1", "R1", "RC1", "all"]:
        ns = [n for n in bp if fam == "all" or bp[n]["family"] == fam]
        opt = [n for n in ns if bp[n]["optimal"]]
        left = [gap(bp[n]["bound"], bp[n]["distance"]) for n in ns if not bp[n]["optimal"] and bp[n]["root_bound"]]
        rows.append([fam if fam != "all" else "**全部**", len(ns), len(opt),
                     sum(abs(bp[n]["distance"] - p[n]["optimum"]) < 1e-6 for n in opt),
                     pct(np.mean(left)) if left else "-",
                     pct(np.mean([gap(arc[n]["relaxation"], p[n]["optimum"]) for n in ns]), 1),
                     pct(np.mean([gap(bp[n]["root_bound"], p[n]["optimum"]) for n in ns if bp[n]["root_bound"]])),
                     sum(min(a["distance"] for a in alns[n]["alns"]) <= p[n]["optimum"] + 1e-6 for n in ns),
                     pct(np.mean([gap(a["distance"], p[n]["optimum"]) for n in ns for a in alns[n]["alns"]]))])
    return table(["族", "算例", "列生成证明最优", "其中与公布值相同", "没证明的：上下限平均还差", "弧模型的下限平均低多少",
                  "列生成的下限平均低多少", "ALNS 找到最优（5 次里任一次）", "ALNS 平均多走"], rows)


def block_findings(d):
    s = summary(d)
    bp, arc = runs(d, "bp25"), runs(d, "arc25")
    old = sum(r["n"] == 25 and r["mip"]["optimal"] for r in load("small_mip_vs_alns.json")["runs"])
    slow = sorted(bp.values(), key=lambda r: -r["cpu_seconds"])[:3]
    lines = [
        f"- 证明能力：弧模型 {s['arc']}/{s['n25']}，列生成 {s['bp']}/{s['n25']}。弧模型证明的 {s['arc']} 个里 {s['arc_match']} 个与公布值相同，"
        f"列生成证明的 {s['bp']} 个里 {s['match']} 个与公布值相同。1a 里弧模型证明了 {old} 个，"
        "但那是较早的版本（提交 `24d7d0f`，还没有连通流约束），距离口径、HiGHS 版本、计时办法和同时跑的进程数也不同，"
        "两个数不能直接比。",
        f"- 原因在下限：弧模型去掉整数要求后，下限平均比最优值低 {s['arc_gap']:.1f}%；列生成平均只低 {s['bp_gap']:.2f}%，"
        f"有 {s['tight']} 个算例的下限直接等于最优值，不用再分，差得最多的是 {s['bp_gap_max'][1]}（{s['bp_gap_max'][0]:.1f}%）。"
        f"弧模型没证明完的 {s['arc_open']} 个，时间用完时下限平均还低 {s['arc_open_gap']:.1f}%。",
        f"- 与文献公布的同类下限（向上取到一位小数）对照：25 客户 {s['root_same']}/{s['n25']} 个完全相同，50 客户 {s['root_same50']}/{s['n50']} 个。"
        + (f"不同的 {len(s['root_low50'])} 个（{'、'.join(s['root_low50'])}）都是这里偏低，最多低 {s['root_low50_max']:.1f}："
           "这几个算例的货量要精细计，每个客户最多只能记住 10 个（连自己在内），放松得稍多。" if s["root_low50"] else ""),
        f"- ALNS：25 客户 {s['alns_hit']}/{s['n25']} 个算例在 5 次运行里至少有一次找到最优，所有运行平均多走 {s['alns_gap']:.2f}%，"
        f"最差的一次多走 {s['alns_worst'][0]:.1f}%（{s['alns_worst'][1]}）。5 次都没找到最优的是 {'、'.join(s['alns_miss']) or '（没有）'}，"
        f"其中 {len(s['alns_miss_unproven'])} 个弧模型在限时内也证明不了最优，在这个仓里要靠列生成才知道差了多少。",
        f"- 50 客户（时间窗窄的 {s['n50']} 个）：证明 {s['bp50']} 个，{s['match50']} 个与公布值相同；"
        + (f"没证明的是 {'、'.join(s['open50'])}。" if s["open50"] else "全部证明。")
        + f"ALNS 有 {s['alns50_hit']} 个找到最优，平均多走 {s['alns50_gap']:.2f}%。",
        "- 25 客户里列生成最慢的三个：" + "，".join(f"{r['instance']}（{r['cpu_seconds']:.0f} 秒，{r['nodes']} 个节点）" for r in slow) + "。",
    ]
    p50, bp50 = published(50), runs(d, "bp50")
    if s["open50"]:
        lines.append("- 没证明的，时间用完时分了多少个节点（括号里是文献不加割平面时证明所用的节点数）："
                     + "，".join(f"{n} 分了 {bp50[n]['nodes']} 个（文献 {p50[n]['root_nodes']} 个）" for n in s["open50"]) + "。")
    worse = [n for n in arc if arc[n]["optimal"] and not bp[n]["optimal"]]
    lines.append(f"- 弧模型能证明而列生成没能证明的：{'、'.join(worse) if worse else '没有'}。")
    lines.append(goals(s))
    v1 = load("colgen_first_version.json")
    lines.append(f"- 这是第二版程序的结果。第一版只会按车辆数和一段路来分，按墙上的钟限时 300 秒，25 客户证明 "
                 f"{sum(r['optimal'] for r in v1['bp25']['runs'])} 个，50 客户证明 {sum(r['optimal'] for r in v1['bp50']['runs'])} 个；"
                 "看到结果以后才加了“一片客户派几趟车”的分法、多试算了一些候选，并改按处理器时间计时。经过写在设计文档末尾，"
                 "第一版的结果在 `results/colgen_first_version.json`。")
    return "\n".join(lines)


def goals(s):
    a, b = s["bp"] >= 50, s["bp50"] >= 15
    return (f"- 对照事先定的标准（`docs/DESIGN-column-generation.md`）：25 客户至少证明 50 个，实际 {s['bp']} 个，{'达到' if a else '**没有达到**'}；"
            f"50 客户至少证明 15 个，实际 {s['bp50']} 个，{'达到' if b else '**没有达到**'}。")


def block_solvers(d):
    s = summary(d)
    st = d["stages"]
    m = st["solvers10"]["machine"]
    return (f"- 10 客户的弧模型整数规划，{s['ten']} 个算例：HiGHS（{m['highs_version']}）和 COPT（{m['copt_version']}）都证明最优且最优值相同的有 {s['ten_same']} 个。\n"
            f"- 25 客户的列生成，主问题换成 COPT 再跑一遍：两边都证明最优的 {s['copt_both']} 个算例，最优值相同的 {s['copt_same']} 个；"
            f"第一层下限相差不到 0.001 的 {s['copt_root_same']}/{s['n25']} 个。")


def _detail(d, n, stage, alns_stage, arc_stage):
    bp, alns, arc = runs(d, stage), runs(d, alns_stage), runs(d, arc_stage)
    p = published(n)
    rows = []
    for name, r in bp.items():
        a = arc[name]
        arc_cells = [f"{a['relaxation']:.1f}"]
        if "optimal" in a:
            plan = "-" if a["distance"] is None else f"{a['distance']:.1f}"
            arc_cells += ["-" if a["bound"] is None else f"{a['bound']:.1f}", plan + ("（证明）" if a["optimal"] else "")]
        rows.append([name, f"{p[name]['optimum']:.1f}", f"{r['distance']:.1f}" + ("（证明）" if r["optimal"] else ""),
                     f"{r['bound']:.1f}", "-" if r["root_bound"] is None else f"{r['root_bound']:.2f}",
                     "-" if p[name]["root_bound"] is None else f"{p[name]['root_bound']:.1f}", r["nodes"], r["columns"],
                     f"{r['cpu_seconds']:.0f}", *arc_cells, f"{min(x['distance'] for x in alns[name]['alns']):.1f}"])
    head = ["算例", "公布最优", "列生成的方案", "最后的下限", "第一层下限", "文献的同类下限", "节点", "路线数", "处理器秒",
            "弧模型：去掉整数要求的下限", *(["弧模型：停下时的下限", "弧模型的方案"] if n == 25 else []), "ALNS 最好"]
    note = ("“第一层下限”和“弧模型：去掉整数要求的下限”是同一类数：还没有分支时的下限。"
            + ("“最后的下限”和“弧模型：停下时的下限”是另一类：分支以后、证明完或时间用完时的下限。" if n == 25 else ""))
    return f"<details><summary>{n} 个客户逐个算例</summary>\n\n{table(head, rows)}\n\n{note}\n\n</details>"


def block_detail(d):
    return _detail(d, 25, "bp25", "alns25", "arc25") + "\n\n" + _detail(d, 50, "bp50", "alns50", "arc50_relaxation")


def block_machine(d):
    m = d["stages"]["bp25"]["machine"]
    commits = sorted({v["machine"]["git_commit"][:7] for v in d["stages"].values()})
    dirty = any(v["machine"]["git_dirty"] for v in d["stages"].values())
    return (f"`colgen.json`：{m['cpu']}，{m['logical_cpus']} 逻辑核，{m['os']}，Python {m['python']}，numpy {m['numpy']}，"
            f"scipy {m['scipy']}，highspy {m['highs_version']}，提交 {'、'.join(f'`{c}`' for c in commits)}"
            f"{'（有未提交改动）' if dirty else ''}。秒数是处理器时间，不是墙上的钟：跑的时候机器上还有别的程序。")


def block_mutation(d):
    return (f"测试管不管用，也检查过：在列生成和弧模型的代码里故意改坏 {d['total']} 处（一次一处，本地跑，"
            f"`results/colgen_mutation.json`），测试抓住 {d['killed']} 处。")


def block_en(d):
    s = summary(d)
    return (f"- Column generation with branch and price (first 25 customers, distances truncated to one decimal, "
            f"{d['cpu_limit_seconds']:.0f} CPU seconds per instance): {s['bp']}/{s['n25']} optima proven against {s['arc']}/{s['n25']} for the arc-based "
            f"MIP (a basic formulation written for this project, no cuts added), {s['match']} of them equal to the published optimum; the root bound is {s['bp_gap']:.2f}% below the optimum on average "
            f"against {s['arc_gap']:.1f}%. With 50 customers, narrow windows only: {s['bp50']}/{s['n50']} proven.")


BLOCKS = {
    "cg_lead": ("colgen.json", block_lead),
    "cg_example": ("colgen_example.json", block_example),
    "cg_main": ("colgen.json", block_main),
    "cg_findings": ("colgen.json", block_findings),
    "cg_50": ("colgen.json", block_50),
    "cg_solvers": ("colgen.json", block_solvers),
    "cg_detail": ("colgen.json", block_detail),
    "cg_machine": ("colgen.json", block_machine),
    "cg_mutation": ("colgen_mutation.json", block_mutation),
}


def load(name):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
