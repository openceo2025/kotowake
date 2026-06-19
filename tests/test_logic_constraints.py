from kotowake.logic.atoms import Atom, Variable
from kotowake.logic.constraints import CONSTRAINT_REGISTRY
from kotowake.logic.engine import Condition, Fact, Rule, infer
from kotowake.logic.trace import RuleFiring, SolverEvaluation
from kotowake.logic.trace_schema import trace_to_records
from kotowake.logic.truth_values import TruthValue as TV


def test_direct_numeric_constraint_query_returns_solver_trace():
    atom = Atom.make("以下", {"左": "80", "右": "100"})
    result = infer([], [])
    query = result.query(atom)

    assert query.value is TV.TRUE
    assert isinstance(query.trace[0], SolverEvaluation)
    assert "制約評価" in query.trace[0].describe()

    records = trace_to_records(query.trace)
    assert records[0].kind == "solver_evaluation"
    assert records[0].solver == "constraint"
    assert records[0].value == "真"


def test_numeric_constraint_can_fire_variable_rule():
    X = Variable("X")
    P = Variable("P")
    B = Variable("B")
    price = Atom.make("価格", {"対象": X, "値": P})
    budget = Atom.make("予算", {"対象": X, "値": B})
    within_budget = Atom.make("以下", {"左": P, "右": B})
    purchasable = Atom.make("購入可能", {"対象": X})

    result = infer(
        [
            Fact("F1", Atom.make("価格", {"対象": "商品A", "値": "80"}), TV.TRUE),
            Fact("F2", Atom.make("予算", {"対象": "商品A", "値": "100"}), TV.TRUE),
        ],
        [
            Rule(
                "R1",
                "規則",
                (
                    Condition(price, TV.TRUE),
                    Condition(budget, TV.TRUE),
                    Condition(within_budget, TV.TRUE),
                ),
                purchasable,
                TV.TRUE,
            )
        ],
    )

    assert result.value_of(Atom.make("購入可能", {"対象": "商品A"})) is TV.TRUE
    assert any(isinstance(step, SolverEvaluation) for step in result.trace)
    firing = next(step for step in result.trace if isinstance(step, RuleFiring))
    assert any(atom.predicate == "以下" and value is TV.TRUE for atom, value in firing.used)


def test_date_and_duration_constraints():
    result = infer([], [])

    assert result.query(Atom.make("以前", {"左": "2026-06-19", "右": "2026-06-20"})).value is TV.TRUE
    assert result.query(
        Atom.make(
            "日数以内",
            {"開始": "2026年6月19日", "終了": "2026年6月21日", "日数": "3"},
        )
    ).value is TV.TRUE
    assert result.query(
        Atom.make(
            "日数以内",
            {"開始": "2026-06-19", "終了": "2026-06-25", "日数": "3"},
        )
    ).value is TV.FALSE


def test_set_constraints():
    result = infer([], [])

    assert result.query(Atom.make("含む", {"集合": "太郎|花子", "要素": "太郎"})).value is TV.TRUE
    assert result.query(Atom.make("部分集合", {"左": "太郎|花子", "右": "太郎|花子|次郎"})).value is TV.TRUE
    assert result.query(Atom.make("少なくとも", {"集合": "太郎|花子", "個数": "3"})).value is TV.FALSE
    assert result.query(Atom.make("重複なし", {"集合": "太郎|花子|太郎"})).value is TV.FALSE


def test_constraint_with_unknown_unit_is_unknown():
    result = infer([], [])

    assert result.query(Atom.make("以下", {"左": "80円", "右": "100個"})).value is TV.UNKNOWN


def test_constraint_registry_exposes_types_and_roles():
    assert CONSTRAINT_REGISTRY["以下"].kind == "ordering"
    assert CONSTRAINT_REGISTRY["日数以内"].value_type == "date_range"
    assert CONSTRAINT_REGISTRY["含む"].roles == ("集合", "要素", "個数")


def test_numeric_unit_and_fullwidth_date_normalization():
    result = infer([], [])

    assert result.query(Atom.make("以下", {"左": "１万円", "右": "10,000円"})).value is TV.TRUE
    assert result.query(Atom.make("以下", {"左": "１万円", "右": "9000円"})).value is TV.FALSE
    assert result.query(
        Atom.make("以前", {"左": "２０２６年６月１９日", "右": "2026-06-20"})
    ).value is TV.TRUE


def test_unknown_constraint_condition_becomes_missing_diagnostic():
    X = Variable("X")
    P = Variable("P")
    B = Variable("B")
    result = infer(
        [
            Fact("F1", Atom.make("価格", {"対象": "商品A", "値": "80円"}), TV.TRUE),
            Fact("F2", Atom.make("予算", {"対象": "商品A", "値": "100個"}), TV.TRUE),
        ],
        [
            Rule(
                "R1",
                "規則",
                (
                    Condition(Atom.make("価格", {"対象": X, "値": P}), TV.TRUE),
                    Condition(Atom.make("予算", {"対象": X, "値": B}), TV.TRUE),
                    Condition(Atom.make("以下", {"左": P, "右": B}), TV.TRUE),
                ),
                Atom.make("購入可能", {"対象": X}),
                TV.TRUE,
            )
        ],
    )

    query = result.query(Atom.make("購入可能", {"対象": "商品A"}))

    assert query.value is TV.UNKNOWN
    assert [missing.atom for missing in query.missing] == [
        Atom.make("以下", {"左": "80円", "右": "100個"})
    ]
    assert any(
        isinstance(step, SolverEvaluation) and step.value is TV.UNKNOWN
        for step in query.trace
    )
