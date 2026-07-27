"""形態素解析ラッパー（M2: fugashi + unidic-lite）。

UniDic 系の分割により、助詞・文末形態素が必ず単独トークンになることを保証する。
CLAUDE.md §2.7: 助詞が分断されるトークナイザは本プロジェクトでは欠陥である。

このファイルが nlp パッケージ唯一の外部依存持ちであり、
コア（jir/logic/dialogue）は stdlib のみのまま保つ（CLAUDE.md §3.2）。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Token:
    """形態素トークン。

    normalized は UniDic の lemma（見出し形）。述語正規化に使う。
    引数値には surface を使う（固有名詞の lemma はカタカナになるため）。
    """

    surface: str
    normalized: str
    pos: str  # pos1（大分類: 名詞/動詞/助詞/助動詞/形容詞/補助記号 等）
    pos_detail: str  # pos2（中分類: 格助詞/係助詞/準体助詞/固有名詞 等）
    # pos3（小分類: 副詞可能/サ変可能/一般/人名 等）。
    # 「今回は」の 今回 は 副詞可能 であり、場面を設定するだけで項ではない。
    # この区別は辞書が持っているので、語のリストを手で書く必要はない。
    pos_sub_detail: str = ""
    # cForm（活用形: 連用形-一般/終止形-一般 等）。
    # 連用中止法「測定は済み、再測定は不要だ」の節境界の判定に使う。
    inflection: str = ""


class TokenizeError(Exception):
    pass


_tagger = None


def _get_tagger():
    global _tagger
    if _tagger is None:
        try:
            from fugashi import Tagger
        except ImportError:
            raise TokenizeError(
                "fugashi がインストールされていません。\n"
                "  pip install fugashi unidic-lite\n"
                "を実行してください。"
            )
        _tagger = Tagger()
    return _tagger


def tokenize(text: str) -> list[Token]:
    """自然日本語テキストを UniDic で形態素解析し Token 列を返す。

    空文字列・空白のみのテキストは空リストを返す。
    """
    text = text.strip()
    if not text:
        return []

    tagger = _get_tagger()
    tokens: list[Token] = []
    for node in tagger(text):
        f = node.feature
        tokens.append(
            Token(
                surface=node.surface,
                normalized=f.lemma,
                pos=f.pos1,
                pos_detail=f.pos2,
                pos_sub_detail=f.pos3 or "",
                inflection=f.cForm or "",
            )
        )
    return tokens
