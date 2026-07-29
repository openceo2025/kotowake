"""汎用生成器の scramble 指示が、分裂文を禁じていることを固定する。

`scripts/thicken_corpus.py` からは scramble を外したが、
`v2/corpus/factory.py` の LLM 向け指示には残している。禁じるのは
**条件節と帰結節の反転**であって、項の並べ替え一般ではない。

CLAUDE.md §2.2 の「語順の自由 → JIR 不変」は項の語順の話であり、
そこは健全なデータ拡張である。失ってはならない。
"""

from kotowake.v2.corpus.factory import PERSONA_INSTRUCTIONS, build_generator_messages


class TestScrambleInstruction:
    def test_it_still_asks_for_argument_reordering(self):
        # 全廃してはならない。項の並べ替えは健全な拡張である。
        instruction = PERSONA_INSTRUCTIONS["scramble"]
        assert "語順" in instruction
        assert "入れ替え" in instruction

    def test_it_requires_particles_to_survive(self):
        # 助詞が役割を保持している限り、並べ替えても JIR は変わらない。
        instruction = PERSONA_INSTRUCTIONS["scramble"]
        assert "助詞" in instruction

    def test_it_forbids_inverting_a_conditional(self):
        # 条件節と帰結節を反転させると分裂文になり、条件が
        # 必要条件として主張される。原文の規則は十分条件である。
        instruction = PERSONA_INSTRUCTIONS["scramble"]
        assert "条件節" in instruction and "帰結節" in instruction
        assert "分裂文" in instruction

    def test_the_instruction_reaches_the_prompt(self):
        messages = build_generator_messages("在庫が尽きたら代替品を案内する。", "scramble", 3)
        joined = "\n".join(m["content"] for m in messages)
        assert "分裂文" in joined, "指示がプロンプトに載っていない"
