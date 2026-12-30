"""README blocks for the Rust core (called by check_readme.py), Chinese and English.

Every number comes from results/rust_core.json, results/rust_mutation.json, results/rust_doubt.json or data/optima.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from common import ROOT
from readme_colgen import FAMS, load, table

from vrptw.optima import published

NARROW = ("C1", "R1", "RC1")
PRICE = 0.05                    # assumed price of one processor hour, US dollars


def family(name):
    return name[:3] if name.startswith("RC") else name[:2]


def quartiles(v):
    return tuple(float(q) for q in np.percentile(v, [25, 50, 75]))


def ms(seconds):
    v = seconds * 1000
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}" if v >= 1 else f"{v:.2f}"


def times(x):
    return f"{x:.0f}" if x >= 20 else f"{x:.1f}"


# ------------------------------------------------------------------ numbers

def same(d):
    total = Counter()
    for r in d["random"]["runs"]:
        total.update({k: v for k, v in r.items() if k != "piece"})
    stored = d["stored"]["runs"]
    return {**total, "stored": len(stored), "stored_same": sum(not r["differs_in"] for r in stored)}


def ratio_of_medians(timing):
    """How many times faster: median Python time over median Rust time, as docs/DESIGN-rust-core.md says."""
    return float(np.median([p["python"] for p in timing["pairs"]]) / np.median([p["rust"] for p in timing["pairs"]]))


def speed_rows(d):
    rows = []
    for r in d["speed"]["runs"]:
        low, _, high = quartiles([p["python"] / p["rust"] for p in r["pairs"]])
        rows.append({**r, "ratio": (low, ratio_of_medians(r), high), "python": float(np.median([p["python"] for p in r["pairs"]])),
                     "rust": float(np.median([p["rust"] for p in r["pairs"]]))})
    return rows


def whole(d):
    """{instance: {engine: record}}"""
    out = {}
    for r in d["whole"]["runs"]:
        out.setdefault(r["instance"], {})[r["engine"]] = r
    return out


def proven(r, limit):
    return r["optimal"] and r["cpu_seconds"] <= limit


def service(d):
    out = {}
    for e in ("python", "rust"):
        runs = [r for r in d["service"]["runs"] if r["piece"][1] == e]
        seconds = np.array([s for r in runs for s in r["seconds"]])
        out[e] = {"n": len(seconds), "per_minute": 60 / seconds.mean(), "median": float(np.median(seconds)),
                  "p95": float(np.percentile(seconds, 95)), "max": float(seconds.max()),
                  "cpu_hours_per_1000": sum(r["cpu_seconds"] for r in runs) / len(seconds) * 1000 / 3600,
                  "peak": max(r["peak_mb"] for r in runs), "replies": [x for r in runs for x in r["replies"]]}
    return out


def shares(d):
    """{(instance, n): {engine: {part: share, ...}}} for the profiled whole searches, and the two ALNS runs."""
    out, heur = {}, []
    for r in d["profile"]["runs"]:
        name, n, e = r["piece"]
        if e == "alns":
            heur.append(r)
        else:
            out.setdefault((name, n), {})[e] = r["share"]
    return out, heur


def lines_of_rust():
    """Lines of the crate without its tests."""
    text = [p.read_text(encoding="utf-8").split("#[cfg(test)]\nmod ")[0] for p in (ROOT / "rust" / "src").glob("*.rs") if p.stem != "tests"]
    return sum(len(t.splitlines()) for t in text)


def summary(d):
    runs, p = whole(d), published(50)
    limit = d["cpu_limit_seconds"]
    group = {"narrow": [n for n in runs if family(n) in NARROW], "wide": [n for n in runs if family(n) not in NARROW]}
    group["all"] = list(runs)
    out = {}
    for key, names in group.items():
        both = [n for n in names if all(proven(runs[n][e], limit) for e in ("python", "rust"))]
        out[key] = {"n": len(names), "both": both,
                    **{e: [n for n in names if proven(runs[n][e], limit)] for e in ("python", "rust")},
                    **{f"{e}{t}": sum(proven(runs[n][e], t) for n in names) for e in ("python", "rust") for t in (30, 60)},
                    "ratio": [runs[n]["python"]["cpu_seconds"] / max(runs[n]["rust"]["cpu_seconds"], 0.01) for n in both]}
    solved = out["all"]["rust"]
    out["match"] = [n for n in solved if abs(runs[n]["rust"]["distance"] - (p[n]["optimum"] or -1)) < 1e-6]
    out["other"] = [n for n in solved if n not in out["match"]]
    out["gained"] = [n for n in solved if n not in out["all"]["python"]]
    out["lost"] = [n for n in out["all"]["python"] if n not in solved]
    out["open"] = [n for n in runs if n not in solved]
    return out


# ------------------------------------------------------------------ blocks

def block_tables(d):
    limit = d["cpu_limit_seconds"]
    speed = [[r["n"], r["instance"], {"middle": "中间 / middle", "last": "最后 / last"}[r["prices"]], ms(r["python"]), ms(r["rust"]),
              f"**{times(r['ratio'][1])}** ({times(r['ratio'][0])}–{times(r['ratio'][2])})"] for r in speed_rows(d)]
    a = table(["客户 / customers", "算例 / instance", "第几轮的价格 / prices from round", "Python (ms)", "Rust (ms)",
               "快多少倍：中位数之比（每对之比的四分位）/ times faster: ratio of medians (quartiles of the pairs)"], speed)
    runs = whole(d)
    rows = []
    for fam in FAMS[0::2] + FAMS[1::2] + ["all"]:
        names = [n for n in runs if fam in ("all", family(n))]
        count = lambda e, t: sum(proven(runs[n][e], t) for n in names)
        ratio = [runs[n]["python"]["cpu_seconds"] / max(runs[n]["rust"]["cpu_seconds"], 0.01) for n in names
                 if all(proven(runs[n][e], limit) for e in runs[n])]
        rows.append(["**全部 / all**" if fam == "all" else fam, len(names), *(count("python", t) for t in (30, 60, limit)),
                     *(count("rust", t) for t in (30, 60, limit)),
                     f"{np.median(ratio):.1f} ({min(ratio):.1f}–{max(ratio):.1f})" if ratio else "-"])
    b = table(["族 / family", "算例 / instances", "Python ≤ 30 s", "≤ 60 s", f"≤ {limit:.0f} s", "Rust ≤ 30 s", "≤ 60 s", f"≤ {limit:.0f} s",
               "都证明了的，快多少倍：中位数（范围）/ times faster where both proved: median (range)"], rows)
    s = service(d)
    c = table(["", "每分钟请求 / requests per minute", "中位响应 / median (s)", "95 分位响应 / 95th percentile (s)", "最慢 / slowest (s)",
               "内存峰值 / peak memory (MiB)", "每千个请求的处理器小时 / processor hours per 1000 requests"],
              [[e.capitalize(), f"{v['per_minute']:.0f}", f"{v['median']:.2f}", f"{v['p95']:.2f}", f"{v['max']:.1f}", f"{v['peak']:.0f}",
                f"{v['cpu_hours_per_1000']:.3f}"] for e, v in s.items()])
    return (f"一次精确调用 / one exact pricing call:\n\n{a}\n\n"
            f"整个求解，50 个客户，证明最优的个数（处理器时间）/ whole search, 50 customers, optima proven within that much processor time:\n\n{b}\n\n"
            f"小服务，每个请求 {d['orders_per_request']} 个订单，一个逻辑处理器 / small service, {d['orders_per_request']} orders per request, one logical processor:\n\n{c}")


def facts(d):
    """The numbers that both languages use."""
    s, eq, m = summary(d), same(d), load("rust_mutation.json")
    prof, heur = shares(d)
    py = {k: v["python"]["label_search"] for k, v in prof.items()}
    rs = {k: v["rust"]["label_search"] for k, v in prof.items()}
    lp = [v["rust"]["linear_programs"] for v in prof.values()]
    rows = speed_rows(d)
    by_n = {n: [r["ratio"][1] for r in rows if r["n"] == n] for n in sorted({r["n"] for r in rows})}
    tiny = d["tiny"]["runs"][0]
    ratio = ratio_of_medians
    parts = {r["instance"]: {k: ratio(r[k]) for k in ("first", "second", "third")} for r in d["parts"]["runs"]}
    fine = d["parts"]["runs"][0]
    sv = service(d)
    assert sv["python"]["replies"] == sv["rust"]["replies"]
    return {"s": s, "eq": eq, "m": m, "py": py, "rs": rs, "lp": lp, "by_n": by_n, "limit": d["cpu_limit_seconds"],
            "heur": max(r["largest_share"] for r in heur), "tiny": ratio(tiny["exact"]), "prepare": ratio(tiny["prepare_50_customers"]),
            "tiny_us": {e: 1e6 * float(np.median([p[e] / tiny["cases"] for p in tiny["exact"]["pairs"]])) for e in ("python", "rust")},
            "parts": parts, "fine": fine, "cells": fine["load_levels"] * fine["remembered_sets"], "sv": sv, "cost": {e: v["cpu_hours_per_1000"] * PRICE for e, v in sv.items()},
            "swapped": [r for r in rows if r["instance"] != r["asked_for"]],
            "worst_load": max([p["other_load"] for r in rows for p in r["pairs"]] + [r["other_load"] for r in d["service"]["runs"]]),
            "usual_load": float(np.median([p["other_load"] for r in rows for p in r["pairs"]])),
            "taken": sum(len(r["pairs"]) for r in rows) + sum(len(tiny[k]["pairs"]) for k in ("exact", "prepare_50_customers"))
            + sum(len(r[k]["pairs"]) for r in d["parts"]["runs"] for k in ("first", "second", "third")),
            "thrown": sum(r["thrown_away"] for r in rows) + sum(tiny[k]["thrown_away"] for k in ("exact", "prepare_50_customers"))
            + sum(r[k]["thrown_away"] for r in d["parts"]["runs"] for k in ("first", "second", "third"))}


def span(values, form):
    a, b = form(min(values)), form(max(values))
    return a if a == b else f"{a}–{b}"          # one number if both ends look the same


def percent(x):
    return f"{100 * x:.0f}%"


def block_zh(d):
    f = facts(d)
    s, eq, m = f["s"], f["eq"], f["m"]
    h = m["history"]
    return (
        f"**做了什么。** 先量时间花在哪：在量过的 {len(f['py'])} 个算例里，纯 Python 版的“找新路线”这一步（标号搜索）占 {span(f['py'].values(), percent)}。"
        f"这 {len(f['py'])} 个（{'，'.join(f'{a}/{n}' for a, n in f['py'])}，斜线后是客户数）是试跑时用的、要跑几秒到几十秒的算例，"
        "窄和宽的时间窗都有，不是随机抽的；一眨眼就解完的小算例，占比要低一些。"
        f"只把这一步用 Rust 重写了一遍（`rust/`，不算测试 {lines_of_rust()} 行，没有 `unsafe`），Python 版原样保留。"
        f"`BranchPrice(..., engine=\"auto\")`：编译过就用 Rust，没编译就用 Python，也可以指定。Rust 版最多处理 {d['max_customers']} 个客户，再多时 `auto` 自动用 Python 版。\n\n"
        f"**答案一样吗。** 一样，而且是逐位相同，这一步先于测速。{eq['cases']} 个随机小例子，两版返回的路线、顺序和每个数都相同；"
        f"返回的路线里，{eq['routes_checked']} 条不重复客户的全部通过独立检查程序；{eq['enumerated']} 个小例子另外列出全部可行路线核对过。"
        f"1c 里 Python 版证明了最优的 {eq['stored']} 个算例，Rust 版重解，{eq['stored_same']} 个的最优值、下限、节点数、路线数都相同。"
        f"在 Rust 代码里故意改坏 {m['total']} 处，测试抓住 {m['caught']} 处（单靠 Rust 自己的单元测试能抓住 {m['by_unit_tests']} 处）。"
        f"第一次没有这么好：植入 {h['first_run']['planted']} 处只抓住 {h['first_run']['caught']} 处，一处是测试有漏洞，补上了；另一处改了等于没改，换掉了。"
        f"后来独立复核又加了 {len(h['after_an_independent_review']['added'])} 处，其中“把 65 号以后的客户和前 64 个弄混”原来的测试也发现不了，同样补了测试。\n\n"
        f"**快多少。** 一次调用：" + "，".join(f"{n} 个客户快 {span(v, times)} 倍" for n, v in f["by_n"].items())
        + f"。整个求解：50 个客户的 {s['all']['n']} 个算例，每个限 {f['limit']:.0f} 秒处理器时间，Python 版证明 {len(s['all']['python'])} 个，"
        f"Rust 版证明 {len(s['all']['rust'])} 个；多出来的是 {'、'.join(s['gained']) or '（没有）'}。"
        f"时间窗窄的 {s['narrow']['n']} 个里两版都证明了的，处理器时间中位数只快 {np.median(s['narrow']['ratio']):.1f} 倍，原因见下。")


def block_notes(d):
    f = facts(d)
    s, sv, p = f["s"], f["sv"], published(50)
    runs = whole(d)
    out = [f"- **没有变快的部分**：解线性规划。求解器 HiGHS 本来就不是 Python，换语言帮不上它。换成 Rust 以后，它占总时间的 {span(f['lp'], percent)}，"
           f"成了大头；标号搜索降到 {span(f['rs'].values(), percent)}。下一步该想的是少解几次线性规划，不是继续压这一步。",
           f"- **帮得最少的一种搜索**：一次精确调用要搜三遍，前两遍粗算下限，第三遍才细算。{f['fine']['instance']}（{f['fine']['n']} 个客户，"
           f"货量分 {f['fine']['load_levels']} 档）前两遍快 {span([f['parts'][f['fine']['instance']][k] for k in ('first', 'second')], times)} 倍，"
           f"第三遍只快 {times(f['parts'][f['fine']['instance']]['third'])} 倍：这一遍大部分时间在往一张大表里写数（每个客户 {f['cells']:,} 格），"
           "Python 版的这一步本来就交给 numpy，也是编译过的代码。货量不用细分的 RC204，第三遍快 " f"{times(f['parts']['RC204']['third'])} 倍。",
           f"- 很小的调用（3–5 个客户）从约 {f['tiny_us']['python']:.0f} 微秒降到约 {f['tiny_us']['rust']:.0f} 微秒，倍数不小（{times(f['tiny'])} 倍），"
           f"省下的只是零点几毫秒。求解前的准备（50 个客户）{'反而慢' if f['prepare'] < 1 else '快'} {max(f['prepare'], 1 / f['prepare']):.1f} 倍，"
           "因为要多转换一份数据；每个算例只做一次。",
           "- Python 版没有为这次比较专门调快，所以倍数里有一小部分是“没调过的 Python”，不全是语言的差别。",
           f"- ALNS 没有改写：时间摊在很多小的 numpy 调用里，最大的单个函数只占 {percent(f['heur'])}。",
           f"- 小服务：同样 {sv['rust']['n']} 个请求，两版的回答完全相同。运行费用举例：**假设**一个处理器小时 {PRICE:.2f} 美元（假设，不是报价），"
           f"每千个请求 Python 版约 {f['cost']['python']:.4f} 美元，Rust 版约 {f['cost']['rust']:.4f} 美元。费用本来就很小，差别主要在响应时间："
           f"95 分位从 {sv['python']['p95']:.2f} 秒降到 {sv['rust']['p95']:.2f} 秒。没有算网络、排队和空闲的机器。"]
    if s["open"]:
        out.append(f"- Rust 版限时内仍没有证明的 {len(s['open'])} 个：{'、'.join(s['open'])}。")
    if s["lost"]:
        out.append(f"- Python 版证明了而 Rust 版没有证明的：{'、'.join(s['lost'])}。")
    line = f"- 与公布的最优值对照：Rust 版证明的 {len(s['all']['rust'])} 个里，{len(s['match'])} 个与 1c 用的主要来源相同。"
    for n in s["other"]:
        q, mine = p[n], runs[n]["rust"]["distance"]
        line += (f"{n}：这里是 {mine:.1f}，" + ("主要来源没有给值" if q["optimum"] is None else f"主要来源写 {q['optimum']}")
                 + ("" if q.get("second_source") is None else f"，另一份来源写 {q['second_source']}") + "。")
    out.append(line)
    out.append(goals(f))
    return "\n".join(out)


def goals(f):
    """The thresholds fixed beforehand in docs/DESIGN-rust-core.md, G3 to G5."""
    s, slowest = f["s"], min(f["by_n"][50])
    narrow, more = float(np.median(s["narrow"]["ratio"])), len(s["gained"])
    met = lambda ok: "达到" if ok else "**没有达到**"
    return (f"- 对照事先定的标准：50 个客户的一次调用至少快 5 倍，最少的一个 {times(slowest)} 倍，{met(slowest >= 5)}；时间窗窄的整个求解，中位数至少快 1.5 倍，"
            f"实际 {narrow:.1f} 倍，{met(narrow >= 1.5)}；限时内至少多证明 1 个，实际多 {more} 个，{met(more >= 1)}。")


def block_en(d):
    f = facts(d)
    s, eq, m, sv = f["s"], f["eq"], f["m"], f["sv"]
    return (
        f"**In English.** In the {len(f['py'])} searches that were profiled ({', '.join(f'{a} with {n} customers' for a, n in f['py'])}: the ones used "
        f"in the first trials, each running for seconds to tens of seconds, not a random sample) the label search takes {span(f['py'].values(), percent)} of the time in "
        f"pure Python; in searches that are over at once it takes less. That one step was written again in Rust (`rust/`, {lines_of_rust()} lines without tests, no `unsafe`); the Python version stays, and "
        f"`engine=\"auto\"` falls back to it when the module is not built or there are more than {d['max_customers']} customers. Equality came before speed: "
        f"{eq['cases']} random pricing questions and {eq['stored_same']} of {eq['stored']} stored searches give identical answers, down to the number of "
        f"nodes and columns, and {m['caught']} of {m['total']} errors planted in the Rust code are caught by the tests (of the first {m['history']['first_run']['planted']} only {m['history']['first_run']['caught']} were: one test gap was closed, "
        "one change turned out to change nothing and was replaced). "
        "One exact call is " + ", ".join(f"{span(v, times)} times faster with {n} customers" for n, v in f["by_n"].items())
        + f". Over a whole search the gain is smaller: of the {s['all']['n']} instances with 50 customers, {len(s['all']['rust'])} are proven optimal within "
        f"{f['limit']:.0f} processor seconds, against {len(s['all']['python'])} in Python, but on the {len(s['narrow']['both'])} narrow-window instances that both prove the median "
        f"saving is only a factor of {np.median(s['narrow']['ratio']):.1f}: the linear programs were never Python, and they now take {span(f['lp'], percent)} of the time. "
        f"As a small service ({d['orders_per_request']} orders per request, one logical processor, no network, no queue) it answers {sv['rust']['per_minute']:.0f} requests per minute "
        f"instead of {sv['python']['per_minute']:.0f}, with a 95th percentile of {sv['rust']['p95']:.2f} s instead of {sv['python']['p95']:.2f} s.")


def finding_en(d):
    f = facts(d)
    s, sv = f["s"], f["sv"]
    return (f"- The slowest step of the column generation, written again in Rust with identical answers (section 1d): "
            + ", ".join(f"{span(v, times)}x faster per call with {n} customers" for n, v in f["by_n"].items())
            + f"; over a whole search with 50 customers {len(s['all']['rust'])}/{s['all']['n']} optima proven instead of {len(s['all']['python'])}, "
            f"but a median factor of only {np.median(s['narrow']['ratio']):.1f} on narrow time windows, where the linear programs take most of the time.")


def block_machine(d):
    m = d["machine"]
    f = facts(d)
    commits = sorted({c[:7] for stage in ("random", "stored", "profile", "whole", "speed", "parts", "tiny", "service") for c in d[stage]["commits"]})
    swapped = "".join(f"{r['n']} 客户的 {r['asked_for']} 用 Python 一次超过一分钟，按事先写好的规则换成 {r['instance']}。" for r in f["swapped"][:1])
    return (f"`rust_core.json`：{m['cpu']}，{m['logical_cpus']} 逻辑核，{m['os']}，Python {m['python']}，numpy {m['numpy']}，{d['rust']}，"
            f"提交 {'、'.join(f'`{c}`' for c in commits)}。单次调用和小服务单线程，趁机器较空时量：别的程序同时占用的处理器，中位数 {percent(f['usual_load'])}，最多 {percent(f['worst_load'])}；"
            f"超过 {percent(d['largest_other_load'])} 的作废重量（单次调用采用 {f['taken']} 对，作废 {f['thrown']} 对；小服务采用 {len(d['service']['runs'])} 段，每段 {len(d['service']['runs'][0]['seconds'])} 个请求，"
            f"作废 {d['service']['thrown_away']} 段）。整个求解同时跑 {'/'.join(map(str, d['whole']['workers']))} 个进程，"
            f"两版轮流排队，每个算例每版跑一次，只看处理器时间。{swapped}")


BLOCKS = {
    "rust_zh": ("rust_core.json", block_zh),
    "rust_tables": ("rust_core.json", block_tables),
    "rust_notes": ("rust_core.json", block_notes),
    "rust_en": ("rust_core.json", block_en),
    "rust_machine": ("rust_core.json", block_machine),
}
