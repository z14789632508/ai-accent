# -*- coding: utf-8 -*-
"""实验 09：回复有没有踩需求形状带。

输入是成对语料（data/pairs_bot.jsonl / data/pairs_human.jsonl，每行 {"ctx","reply"}）：
先按 ctx 判这句用户要什么，再看 reply 有没有越出那类需求的形状带。
机器侧与真人侧用同一套判定，所以两者的差不是"谁更懂心理学"，是"谁更不踩线"。

用法：
    python experiments/09_need_violation.py data/pairs_bot.jsonl data/pairs_human.jsonl
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from aiaccent import needs as N  # noqa: E402


def load(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("ctx") and r.get("reply"):
                out.append(r)
    return out


def stats(pairs, skip_low_conf=True):
    by = collections.defaultdict(lambda: {"n": 0, "bad": 0, "rules": collections.Counter()})
    for p in pairs:
        cls = N.classify(p["ctx"])
        if skip_low_conf and cls["confidence"] < N.MIN_CONFIDENCE:
            continue
        v = N.check(p["reply"], cls["need"])
        s = by[cls["need"]]
        s["n"] += 1
        if v:
            s["bad"] += 1
            for item in v:
                s["rules"][item["rule"]] += 1
    return by


def main(argv):
    paths = argv[1:] or ["data/pairs_bot.jsonl", "data/pairs_human.jsonl"]
    labels = ["机器", "真人"]
    tables = []
    for p in paths:
        pairs = load(p)
        tbl = stats(pairs)
        tables.append(tbl)
        print("%s  %s  pairs=%d" % (labels[paths.index(p)] if len(paths) > 1 else "corpus", p, len(pairs)))

    needs = [k for k in N.NEEDS if any(k in t for t in tables)]
    print("\n%-14s %8s %8s %8s" % ("need", "机器越界", "真人越界", "差"))
    for k in needs:
        a = tables[0].get(k) or {"n": 0, "bad": 0}
        b = tables[1].get(k) if len(tables) > 1 else None
        ra = 100.0 * a["bad"] / a["n"] if a["n"] else 0.0
        if b and b["n"]:
            rb = 100.0 * b["bad"] / b["n"]
            print("%-14s %6.1f%%(%3d) %6.1f%%(%3d) %+7.1fpp"
                  % (k, ra, a["n"], rb, b["n"], ra - rb))
        else:
            print("%-14s %6.1f%%(%3d)" % (k, ra, a["n"]))

    tot = [(sum(s["bad"] for s in t.values()), sum(s["n"] for s in t.values()))
           for t in tables]
    print("\n合计 " + " / ".join("%.1f%% (%d/%d)" % (100.0 * b / n if n else 0, b, n)
                                for b, n in tot))
    for label, t in zip(labels, tables):
        rules = collections.Counter()
        for s in t.values():
            rules.update(s["rules"])
        print("%s 最常踩：%s" % (label, "、".join("%s×%d" % kv for kv in rules.most_common(4))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
