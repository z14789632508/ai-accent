# -*- coding: utf-8 -*-
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aiaccent import baseline as B  # noqa: E402
from aiaccent import io as I  # noqa: E402
from aiaccent import metrics as M  # noqa: E402
from aiaccent import profile as PF  # noqa: E402
from aiaccent import adapt as A  # noqa: E402
from aiaccent import content as C  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_counts(self):
        turns = [["a" * 10, "b" * 20], ["c" * 5]]
        r = M.measure(turns)
        self.assertEqual(r["n_turns"], 2)
        self.assertEqual(r["n_chunks"], 3)
        self.assertEqual(r["turn_share_1"], 0.5)

    def test_end_punct(self):
        self.assertTrue(M.ends_with_punct("好的。"))
        self.assertTrue(M.ends_with_punct("真的吗？"))
        self.assertTrue(M.ends_with_punct("行～"))
        self.assertFalse(M.ends_with_punct("就这样 没别的"))

    def test_cv_zero_when_equal(self):
        r = M.measure([["x" * 10, "y" * 10, "z" * 10]])
        self.assertAlmostEqual(r["within_turn_cv_median"], 0.0, places=6)
        self.assertAlmostEqual(r["chunk_len_cv"], 0.0, places=6)

    def test_cv_positive_when_uneven(self):
        r = M.measure([["x" * 2, "y" * 40]])
        self.assertGreater(r["within_turn_cv_median"], 0.5)

    def test_entropy_uniform_is_max(self):
        # 四种段数各出现一次 → 熵 = log2(4) = 2
        turns = [["a"], ["a", "b"], ["a", "b", "c"], ["a", "b", "c", "d"]]
        r = M.measure(turns)
        self.assertAlmostEqual(r["turn_chunks_entropy"], 2.0, places=6)

    def test_share_3(self):
        turns = [["a", "b", "c"]] * 3 + [["a"]]
        r = M.measure(turns)
        self.assertAlmostEqual(r["turn_share_3"], 0.75)

    def test_quantiles_small(self):
        self.assertEqual(M._quantiles([5]), [5, 5, 5])
        self.assertEqual(M._quantiles([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), [2, 6, 10])


class TestBaseline(unittest.TestCase):
    def test_list_registers_skips_non_baselines(self):
        """baselines/ 里还有指纹库与二元组表，它们不该被当成 register（CI 曾因此 KeyError）。"""
        regs = B.list_registers()
        self.assertIn("chat", regs)
        self.assertNotIn("common_bigrams", regs)
        for name in regs:
            b = B.load(name)
            self.assertTrue(B.is_baseline(b), name)

    def test_is_baseline_rejects_junk(self):
        self.assertFalse(B.is_baseline([["的", "了"]]))
        self.assertFalse(B.is_baseline({"fingerprint": [], "metrics": {}}))
        self.assertTrue(B.is_baseline(
            {"n_turns": 1, "n_chunks": 2, "metrics": {"chunk_len_p50": {}}}))

    def _base(self):
        return {"metrics": {"chunk_len_p50": {"p10": 7, "p50": 9, "p90": 16}}}

    def test_dev_sign_and_magnitude(self):
        rows = B.compare({"chunk_len_p50": 25}, self._base())
        r = rows[0]
        self.assertEqual(r["verdict"], "above")
        self.assertAlmostEqual(r["dev"], (25 - 9) / (16 - 9), places=2)
        self.assertEqual(r["pct"], 90.0)      # 无分位表时，超出 p90 记 90

    def test_dev_below(self):
        rows = B.compare({"chunk_len_p50": 2}, self._base())
        r = rows[0]
        self.assertEqual(r["verdict"], "below")
        self.assertAlmostEqual(r["dev"], (2 - 9) / (9 - 7), places=2)
        self.assertEqual(r["pct"], 10.0)

    def test_in_band_is_zero(self):
        rows = B.compare({"chunk_len_p50": 10}, self._base())
        r = rows[0]
        self.assertEqual(r["verdict"], "in")
        self.assertEqual(r["dev"], 0.0)

    def test_pct_from_quantile_grid(self):
        q = [float(i) for i in range(101)]     # p10=10, p50=50, p90=90
        b = {"metrics": {"chunk_len_p50": {"p10": 10, "p50": 50, "p90": 90, "q": q}}}
        r = B.compare({"chunk_len_p50": 25.5}, b)[0]
        self.assertAlmostEqual(r["pct"], 25.5, places=1)

    def test_experimental_hidden_by_default(self):
        b = {"metrics": {"chunk_len_p50": {"p10": 7, "p50": 9, "p90": 16},
                         "sentence_len_entropy": {"p10": 1, "p50": 2, "p90": 3}}}
        rep = {"chunk_len_p50": 9, "sentence_len_entropy": 2}
        names = [r["metric"] for r in B.compare(rep, b)]
        self.assertNotIn("sentence_len_entropy", names)
        names = [r["metric"] for r in B.compare(rep, b, experimental=True)]
        self.assertIn("sentence_len_entropy", names)


class TestHedge(unittest.TestCase):
    def test_counts_each_occurrence(self):
        self.assertEqual(M.count_hedges("不过这个可能吧"), 2)

    def test_no_prefix_double_count(self):
        # 词表里没有"建议你"，只数一次
        self.assertEqual(M.count_hedges("建议你去看看"), 1)

    def test_clean_text_is_zero(self):
        self.assertEqual(M.count_hedges("今天吃了碗面"), 0)

    def test_metric_in_report_and_direction(self):
        r = M.measure([["不过我觉得可能", "行"]])
        self.assertIn("hedge_per_kchar", r)
        self.assertIn("hedge_chunk_share", r)
        self.assertGreater(r["hedge_per_kchar"], 0)
        self.assertEqual(M.DIRECTION["hedge_per_kchar"], -1)
        self.assertIn("hedge_per_kchar", B.CORE)


class TestProfile(unittest.TestCase):
    def _turns(self, n, text):
        return [[text] for _ in range(n)]

    def test_fingerprint_needs_both_halves(self):
        # "哈哈哈" 只在前半段反复出现、后半段不出现 → 当成话题而不是口癖，剔掉
        turns = [["哈哈哈，行"]] * 30 + [["今天吃了面"]] * 30
        fp = PF.fingerprint(turns, crowd_turns=[["随便说说"]] * 20, min_count=5)
        self.assertNotIn("哈哈哈", [e["ngram"] for e in fp])

    def test_fingerprint_keeps_stable_habit(self):
        turns = [["哈哈哈，行吧"]] * 60
        fp = PF.fingerprint(turns, crowd_turns=[["随便说说吧"]] * 40, min_count=5)
        self.assertIn("哈哈哈", [e["ngram"] for e in fp])

    def test_fit_counts_reuse(self):
        prof = {"fingerprint": [{"ngram": "哈哈哈", "count": 60, "per_kchar": 4.0,
                                 "crowd_per_kchar": 0.0, "ratio": 4.0, "score": 1.0}]}
        hit = PF.fit([["哈哈哈"], ["哈哈哈"], ["哈哈哈"]], prof)
        self.assertEqual(hit["hits"], 1)
        miss = PF.fit([["完全不带口癖的句子随便写一点东西"]], prof)
        self.assertEqual(miss["hits"], 0)

    def test_build_rejects_too_few_turns(self):
        with self.assertRaises(ValueError):
            PF.build([["a"]] * 3, "tiny", replicates=5)


class TestAdapt(unittest.TestCase):
    def test_rules_capped(self):
        turns = [["行", "嗯", "走吧", "没事"], ["哈", "好"]] * 200
        adv = A.advise(turns, max_user=2)
        self.assertLessEqual(len(adv["features"]), 2)
        self.assertIn("这个用户习惯", adv["card"])

    def test_wording_is_shape_not_imitation(self):
        turns = [["行", "嗯", "走吧"] * 40] * 60
        adv = A.advise(turns)
        self.assertNotIn("模仿", adv["card"])
        self.assertIn("所以输出用这种形态", adv["card"])

    def test_two_medicines_are_separate(self):
        # 用户短句触发 user_style；不给模型语料时用实验 06 的默认画像触发 model_tics
        turns = [["行", "嗯", "走吧"] * 40] * 60
        adv = A.advise(turns)
        self.assertTrue(adv["user_style"])
        self.assertTrue(adv["model_tics"])
        for t in adv["model_tics"]:
            self.assertFalse(t["measured"])
        self.assertIn("这个模型的毛病", adv["card"])

    def test_measured_model_tics_can_skip(self):
        # 模型输出很干净 → 不给毛病指令（注意别用"吧/呢/吗"结尾，那算问回去）
        clean = [["行", "嗯", "好的"]] * 60
        adv = A.advise([["行", "嗯"] * 40] * 60, model_turns=clean, max_user=3, max_tics=3)
        self.assertEqual(adv["model_tics"], [])

    def test_no_absolute_wording(self):
        turns = [["行。", "嗯。", "走吧。"]] * 80
        card = A.advise(turns)["card"]
        self.assertNotIn("不用句号", card)
        if "句号" in card:
            self.assertIn("很少", card)

    def test_keep_warm_clause_present(self):
        turns = [["行", "嗯", "走吧"] * 40] * 60
        card = A.advise(turns)["card"]
        self.assertIn("短的是信息，不是态度", card)

    def test_relation_off_by_zero(self):
        turns = [["行", "嗯", "走吧"] * 40] * 60
        adv = A.advise(turns, max_rel=0)
        self.assertEqual(adv["relation"], [])
        self.assertNotIn("损一句", adv["card"])

    def test_relation_capped_and_labelled(self):
        turns = [["行", "嗯"] * 40] * 60
        adv = A.advise(turns, max_rel=1)
        self.assertEqual(len(adv["relation"]), 1)
        self.assertEqual(adv["relation"][0]["key"], "roast")
        self.assertIn("关系近的时候", adv["card"])

    def test_relation_not_imitation(self):
        # 交往规则是行为，不是学舌：不许出现"模仿""像他那样说"
        turns = [["行", "嗯"] * 40] * 60
        card = A.advise(turns, max_rel=5)["card"]
        self.assertNotIn("模仿", card)
        self.assertNotIn("像他那样说", card)


class TestEcho(unittest.TestCase):
    def test_echo_true_when_copied(self):
        self.assertTrue(C.is_echo("周三那场考试我没去", "好呀周三那场考试我没去，那就下次"))
        self.assertTrue(C.is_echo("我养了一条金鱼", "养了一条金鱼？叫什么名字"))

    def test_echo_false_when_paraphrased(self):
        # 人聊天会换词：同一个意思，字面重叠为零
        self.assertFalse(C.is_echo("周三那场考试我没去", "那不就没考，下次补考吧"))
        self.assertFalse(C.is_echo("我养了一条金鱼", "什么鱼啊，取名字没"))

    def test_short_ctx_never_echo(self):
        self.assertFalse(C.is_echo("好啊", "好啊"))

    def test_echo_stats_counts(self):
        pairs = [("我养了一条金鱼", "养了一条金鱼？"), ("周三考试我没去", "下次补考")]
        st = C.echo_stats(pairs)
        self.assertEqual(st["n"], 2)
        self.assertEqual(st["echo_n"], 1)
        self.assertEqual(st["echo_rate"], 0.5)


class TestIO(unittest.TestCase):
    def test_jsonl_roundtrip(self):
        turns = [["a", "b"], ["c"]]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.jsonl")
            with open(p, "w", encoding="utf-8") as f:
                for t in turns:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
            self.assertEqual(I.read_corpus(p), turns)

    def test_txt_format(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.txt")
            with open(p, "w", encoding="utf-8") as f:
                f.write("a\nb\n\nc\n")
            self.assertEqual(I.read_corpus(p), [["a", "b"], ["c"]])

    def test_text_object(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.jsonl")
            with open(p, "w", encoding="utf-8") as f:
                f.write(json.dumps({"text": "第一段\n\n第二段"}, ensure_ascii=False) + "\n")
            self.assertEqual(I.read_corpus(p), [["第一段", "第二段"]])


class TestNeed(unittest.TestCase):
    """需求层：判类、置信度回退、形状带越界。"""

    def test_classify_comfort(self):
        from aiaccent import needs as N
        r = N.classify("今天真的累死我了，烦")
        self.assertEqual(r["need"], "comfort")
        self.assertGreaterEqual(r["confidence"], 0.5)

    def test_classify_spar(self):
        from aiaccent import needs as N
        self.assertEqual(N.classify("感觉你除了吃不会别的啊")["need"], "spar")

    def test_classify_share(self):
        from aiaccent import needs as N
        self.assertEqual(N.classify("我今天终于拿到驾照了！")["need"], "share")

    def test_classify_decide(self):
        from aiaccent import needs as N
        self.assertEqual(N.classify("这两个我到底选哪个好啊")["need"], "decide")

    def test_vague_falls_back_to_chat(self):
        from aiaccent import needs as N
        r = N.classify("嗯")
        self.assertEqual(r["need"], "chat")
        self.assertEqual(r["confidence"], 0.0)
        self.assertIn("字面", N.card_line(r))

    def test_comfort_rejects_list_and_advice(self):
        from aiaccent import needs as N
        bad = "1. 先休息\n2. 建议你早点睡"
        vs = N.check(bad, "comfort")
        rules = {v["rule"] for v in vs}
        self.assertIn("list", rules)
        self.assertIn("advice", rules)

    def test_learn_rejects_too_short(self):
        from aiaccent import needs as N
        self.assertTrue(N.check("不知道", "learn"))
        self.assertFalse(N.check("报错说明是缺依赖，先 pip 装上再跑一次看第二行", "learn"))

    def test_decide_requires_recommendation(self):
        from aiaccent import needs as N
        self.assertTrue(any(v["rule"] == "require_recommend"
                            for v in N.check("看你自己吧", "decide")))
        self.assertFalse(N.check("选第二个，便宜还够用", "decide"))

    def test_spar_rejects_apology(self):
        from aiaccent import needs as N
        self.assertTrue(any(v["rule"] == "apology"
                            for v in N.check("抱歉，我不能这么说", "spar")))

    def test_card_line_has_shape(self):
        from aiaccent import needs as N
        line = N.card_line(N.classify("我今天终于拿到驾照了！"))
        self.assertIn("分享", line)
        self.assertIn("字", line)

    def test_uncertain_asks_instead_of_guessing(self):
        from aiaccent import needs as N
        cls = N.classify("我今天好累 但是还好")
        self.assertLess(cls["confidence"], N.MIN_CONFIDENCE)
        self.assertTrue(cls["alt"], "两类咬得紧时应该记下次选")
        line = N.card_line(cls)
        self.assertIn("判不准", line)
        self.assertIn("确认", line)
        self.assertNotIn("想要什么", line.split("『")[0][-6:] or "")

    def test_no_cue_is_literal(self):
        from aiaccent import needs as N
        cls = N.classify("你在吗")
        self.assertIsNone(cls["alt"])
        self.assertEqual(N.card_line(cls), "这一句按字面回就行，别替他脑补动机。")


if __name__ == "__main__":
    unittest.main()
