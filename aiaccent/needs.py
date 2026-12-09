# -*- coding: utf-8 -*-
"""回复前置理解层：这句话背后要什么，以及这类需求该用什么形状回。

三条边界，写进代码：

1. **判"这一句"，不判"这个人"**。给用户贴人格标签（"他是回避型""这类人最需要安慰"）
   会造出另一种八股：把每个人都当成某种心理类型，然后套对应话术。
   这里只有 7 类**需求**，且每句话重新判，上一句判的什么不影响这一句。

2. **规则式、零依赖、不调模型**。猜错了必须能被人一眼改掉——如果判定过程是一段
   黑箱推理，用户只能选择信或不信，不能纠错。所以每条判定都带 evidence（命中了哪些词）。

3. **形状带是可测的，禁忌是可读的**。band 里的阈值能拿 `metrics.measure` 直接核对；
   taboo 里的写法没法自动判（"像在哄人"没有分布特征），只能给人看——两者分开写，
   不要假装禁忌也能被自动验收。

置信度低于 0.5 时返回 `chat`，并明说"字面为主，别过度解读"——
这也是 emotion_state 那套插件的教训：宁可漏判，不要硬猜。
"""

import re

# ---------------------------------------------------------------- 需求类型
# cues: (正则, 权重)。命中多条会累加。
NEEDS = {
    "comfort": {
        "zh": "求安慰",
        "cues": [(r"累|烦死|难受|委屈|想哭|崩溃|压力|不想干|心情不好|不开心|睡不着", 2),
                 (r"唉|哎|算了|没意思|随便|无所谓", 1)],
        "band": {"max_chars": 40, "max_chunks": 2,
                 "forbid": ["list", "advice", "askback"]},
        "taboos": ["不要给方案（「你可以试试…」）", "不要列点分析", "不要问「你怎么了？具体说说」"],
    },
    "agree": {
        "zh": "求认同",
        "cues": [(r"我是不是|你觉得我|会不会太|我这样(对|行)吗|我做得(对|对吗)|是不是有点", 2),
                 (r"对吧|是不是啊|你说呢", 1)],
        "band": {"max_chars": 40, "forbid": ["hedge", "list"]},
        "taboos": ["不要「客观来说/不过/从另一面看」", "不要分点论证"],
    },
    "learn": {
        "zh": "求知",
        "cues": [(r"怎么(办|做|弄|写|用)|如何|为什么|是什么|啥意思|区别|原理|能不能|可不可以", 2),
                 (r"教程|步骤|配置|报错|代码|参数|版本", 1)],
        # 下限别按"助手该给多少字"拍，按真人聊天拍：QQ 私聊里求知类回复
        # p50 只有 7 字、p90 11 字（320 对真人语料）。定 20 字会把真人判成越界。
        "band": {"min_chars": 8, "forbid": []},
        "taboos": ["不要寒暄和「希望有帮助」", "不要只给一句结论就结束"],
    },
    "share": {
        "zh": "分享/炫耀",
        "cues": [(r"我今天|我昨天|终于|拿到了|过了|考了|买了|成了|成功了|赢了", 2),
                 (r"哈哈|嘿嘿|太爽|好爽", 1)],
        "band": {"max_chars": 50, "forbid": ["advice", "evaluate"]},
        "taboos": ["不要评价（「挺好的，但是…」）", "不要把它转成建议"],
    },
    "spar": {
        "zh": "挑衅/斗嘴",
        "cues": [(r"你是不是|你会不会|感觉你|你就|你除了|你个|笨|傻|菜|垃圾|狗", 2),
                 (r"^[?？]+$|砍|打你|削你", 1)],
        "band": {"max_chars": 30, "forbid": ["apology", "explain"]},
        "taboos": ["不要认错或解释立场", "不要长篇讲道理"],
    },
    "decide": {
        "zh": "求决策",
        "cues": [(r"要不要|该不该|选哪|哪个好|值不值|A还是B|还是说", 2),
                 (r"建议|推荐", 1)],
        "band": {"max_chars": 120, "require": ["recommend"]},
        "taboos": ["不要「都可以/看你自己」", "要给出一个明确推荐 + 一句理由"],
    },
    "chat": {
        "zh": "闲聊",
        "cues": [],
        "band": {"max_chars": 60, "forbid": []},
        "taboos": ["不需要结论，接住就行"],
    },
}

DEFAULT = "chat"
MIN_CONFIDENCE = 0.5

# ---------------------------------------------------------------- 回复侧的判据
LIST_RE = re.compile(r"(?m)^\s*(?:\d+[.、)]|[-•*])\s|首先|其次|第一[，,、]|第二[，,、]")
ADVICE_RE = re.compile(r"建议你|你可以试试|不妨|不如先|最好先")
APOLOGY_RE = re.compile(r"抱歉|对不起|不好意思")
HEDGE_RE = re.compile(r"不过|其实|可能|大概|仅供参考|从另一个角度看")
EVALUATE_RE = re.compile(r"挺好的|不错[，,]|但是|不过你")
EXPLAIN_RE = re.compile(r"因为|原因是|本质|原理")
RECOMMEND_RE = re.compile(r"选|推荐|建议|就用|直接上|还是.{1,6}吧|我觉得.{1,8}更")


def classify(text):
    """判一句话的需求类型。返回 {need, zh, confidence, evidence, band, taboos, note}。"""
    s = (text or "").strip()
    scores = {}
    evidence = {}
    for need, spec in NEEDS.items():
        total = 0
        hits = []
        for pat, w in spec["cues"]:
            m = re.search(pat, s)
            if m:
                total += w
                hits.append(m.group(0))
        if total:
            scores[need] = total
            evidence[need] = hits

    if not scores:
        need, conf, top_need, alt = DEFAULT, 0.0, None, None
    else:
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        top, top_score = ranked[0]
        second_need, second = ranked[1] if len(ranked) > 1 else (None, 0)
        need = top
        conf = round(top_score / (top_score + second + 1.0), 2)
        # 判不准分两种：有线索但两类咬得紧（该问一句），一条线索都没有（该按字面回）
        top_need = top
        alt = second_need if (conf < MIN_CONFIDENCE and second > 0) else None
        if conf < MIN_CONFIDENCE:
            need = DEFAULT

    spec = NEEDS[need]
    return {
        "need": need,
        "zh": spec["zh"],
        "confidence": conf,
        "evidence": evidence.get(need) or evidence.get(top) if scores else [],
        "band": spec["band"],
        "taboos": spec["taboos"],
        "top_need": top_need,
        "top_zh": NEEDS[top_need]["zh"] if top_need else "",
        "alt": alt,
        "alt_zh": NEEDS[alt]["zh"] if alt else "",
        "note": ("判不准：一句话确认理解，别猜" if alt
                 else "字面陈述为主，别过度解读" if conf < MIN_CONFIDENCE
                 else "按这个需求回，但形状带只是默认值，明显不对就按字面来"),
    }


def _chunks(reply):
    parts = [x.strip() for x in re.split(r"\n+", reply or "") if x.strip()]
    return parts or [""]


def check(reply, need):
    """这条回复有没有越出这类需求该有的形状。返回 violations 列表（空 = 没越界）。"""
    spec = NEEDS.get(need) or NEEDS[DEFAULT]
    band = spec.get("band") or {}
    text = reply or ""
    chunks = _chunks(text)
    chars = len(re.sub(r"\s", "", text))
    out = []

    if band.get("max_chars") and chars > band["max_chars"]:
        out.append({"rule": "max_chars", "msg": "%d 字 > 上限 %d 字（%s）"
                    % (chars, band["max_chars"], spec["zh"])})
    if band.get("min_chars") and chars < band["min_chars"]:
        out.append({"rule": "min_chars", "msg": "%d 字 < 下限 %d 字（%s）"
                    % (chars, band["min_chars"], spec["zh"])})
    if band.get("max_chunks") and len(chunks) > band["max_chunks"]:
        out.append({"rule": "max_chunks", "msg": "发了 %d 条 > 上限 %d 条"
                    % (len(chunks), band["max_chunks"])})

    forbid = band.get("forbid") or []
    if "list" in forbid and LIST_RE.search(text):
        out.append({"rule": "list", "msg": "列点了：这类需求不需要分条分析"})
    if "advice" in forbid and ADVICE_RE.search(text):
        out.append({"rule": "advice", "msg": "给方案了：他要的不是解决方案"})
    if "askback" in forbid and re.search(r"[？?]\s*$", text.strip()):
        out.append({"rule": "askback", "msg": "结尾又问回去：这不是问卷"})
    if "apology" in forbid and APOLOGY_RE.search(text):
        out.append({"rule": "apology", "msg": "认错了：斗嘴不要先低头"})
    if "explain" in forbid and EXPLAIN_RE.search(text):
        out.append({"rule": "explain", "msg": "开始讲道理了：斗嘴要短"})
    if "hedge" in forbid and HEDGE_RE.search(text):
        out.append({"rule": "hedge", "msg": "留了后路：他要的是表态，不是平衡"})
    if "evaluate" in forbid and EVALUATE_RE.search(text):
        out.append({"rule": "evaluate", "msg": "评价/泼冷水了：他在分享，不是求指点"})

    for req in band.get("require") or []:
        if req == "recommend" and not RECOMMEND_RE.search(text):
            out.append({"rule": "require_recommend", "msg": "没有明确推荐：他在让你拍板"})
    return out


def card_line(cls):
    """把一次判定压成一行可直接贴进 prompt 的指令。置信度低就明说别硬猜。"""
    if cls["confidence"] < MIN_CONFIDENCE:
        if cls.get("alt"):
            # 有线索但咬得紧：别猜，问一句。问法由模型自己组织，但必须给出"我理解成什么"
            return ("这一句判不准：可能是%s，也可能是%s（置信度 %.2f）。"
                    "别猜也别装作懂了——用一句话把你理解成的意思说出来让他确认，"
                    "15 字以内，措辞自己组织（要给出你的理解，不是把问题整个推回去问"
                    "『你想要什么』）。"
                    % (cls.get("top_zh") or cls["zh"], cls["alt_zh"], cls["confidence"]))
        return "这一句按字面回就行，别替他脑补动机。"
    b = cls.get("band") or {}
    bits = []
    if b.get("min_chars"):
        bits.append("至少 %d 字" % b["min_chars"])
    if b.get("max_chars"):
        bits.append("不超过 %d 字" % b["max_chars"])
    if b.get("max_chunks"):
        bits.append("最多 %d 条" % b["max_chunks"])
    shape = "，".join(bits) if bits else "长度随内容走"
    taboo = "；".join(cls["taboos"])
    return ("这一句他在%s（判断置信度 %.2f），所以回的时候%s。禁忌：%s。"
            % (cls["zh"], cls["confidence"], shape, taboo))


def explain(text):
    """一句话判定的可读版（给 CLI 用）。"""
    r = classify(text)
    if r["alt"]:
        head = "可能是%s，也可能是%s（置信度 %.2f）" % (
            r["top_zh"], r["alt_zh"], r["confidence"])
    else:
        head = "%s（置信度 %.2f）" % (r["zh"], r["confidence"])
    lines = [head]
    if r["evidence"]:
        lines.append("命中：" + "、".join(dict.fromkeys(r["evidence"])))
    b = r["band"]
    shape = []
    if b.get("min_chars"):
        shape.append("至少 %d 字" % b["min_chars"])
    if b.get("max_chars"):
        shape.append("不超过 %d 字" % b["max_chars"])
    if b.get("max_chunks"):
        shape.append("最多 %d 条" % b["max_chunks"])
    if shape:
        lines.append("形状：" + "，".join(shape))
    if r["taboos"]:
        lines.append("禁忌：" + "；".join(r["taboos"]))
    lines.append(r["note"])
    return "\n".join(lines)
