from kotowake.data.augment import augment_single
from kotowake.data.generator import generate_dataset, generate_jir_natural_pairs
from kotowake.jir.parser import parse_document
from kotowake.jir.validator import ERROR, validate


def test_generate_jir_natural_pairs_are_parseable():
    pairs = generate_jir_natural_pairs(20, seed=7)

    assert len(pairs) == 20
    for natural, jir in pairs:
        assert natural
        doc = parse_document(jir)
        assert not [issue for issue in validate(doc) if issue.level == ERROR]


def test_generate_dataset_has_four_part_shape():
    examples = generate_dataset(3, seed=7)

    assert len(examples) == 3
    assert {"natural", "jir", "logic_result", "ir_response"} <= set(examples[0])


def test_augment_single_keeps_original_pair():
    pairs = augment_single("太郎が本を渡した。", "事実 F1: 渡す(主体=太郎, 対象=本)")

    assert ("太郎が本を渡した。", "事実 F1: 渡す(主体=太郎, 対象=本)") in pairs
