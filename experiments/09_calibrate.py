# -*- coding: utf-8 -*-
"""看人类在各需求下的回复长度/条数，用来校准形状带（而不是拍脑袋）。"""
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from aiaccent import needs as N  # noqa: E402


def load(p):
    out = []
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("ctx") and r.get("reply"):
            out.append(r)
    return out


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return 0
    i = min(len(xs) - 1, int(p * (len(xs) - 1)))
    return xs[i]


by = collections.defaultdict(list)
for path in ["data/pairs_human.jsonl", "data/pairs_bot.jsonl"]:
    for r in load(path):
        cls = N.classify(r["ctx"])
        chars = len(re.sub(r"\s", "", r["reply"]))
        chunks = len([x for x in re.split(r"\n+", r["reply"]) if x.strip()])
        by[(path.split("_")[-1][:5], cls["need"])].append((chars, chunks))

print("%-10s %-8s %4s %5s %5s %5s %5s" % ("src", "need", "n", "p10", "p50", "p90", "max"))
for (src, need), xs in sorted(by.items()):
    ch = [c for c, _ in xs]
    kl = [k for _, k in xs]
    print("%-10s %-8s %4d %5d %5d %5d %5d  chunks_p50=%d"
          % (src, need, len(xs), q(ch, .1), q(ch, .5), q(ch, .9), max(ch), q(kl, .5)))
