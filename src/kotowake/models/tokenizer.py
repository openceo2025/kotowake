"""形態素尊重トークナイザ（M5）。

CLAUDE.md §2.7: 形態素境界を尊重する（UniDic系で事前分割 → SentencePiece/BPE）。
助詞・文末形態素が必ず単独トークンになることを最優先。
助詞が分断されるトークナイザは本プロジェクトでは欠陥である。

実装:
  1. fugashi + unidic-lite で日本語文を形態素に事前分割
  2. 形態素を空白区切りで連結
  3. SentencePiece BPE を訓練（文字カバレッジ 100%、分割は形態素境界のみ）
  4. エンコード時も事前分割してから BPE エンコード
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass

import sentencepiece as spm


@dataclass
class MorphTokenizer:
    """形態素境界を尊重する SentencePiece トークナイザ。"""

    sp_model: spm.SentencePieceProcessor
    vocab_size: int

    def encode(self, text: str) -> list[int]:
        """テキストをトークンID列にエンコードする。

        事前に形態素分割してから BPE エンコードするため、
        助詞や文末形態素が分断されない。
        """
        pre_segmented = _pre_segment(text)
        return self.sp_model.encode(pre_segmented, out_type=int)  # type: ignore[call-arg]

    def decode(self, ids: list[int]) -> str:
        """トークンID列をテキストにデコードする。"""
        text = self.sp_model.decode(ids)
        # 空白を除去（事前分割で入れた空白）
        return text.replace(" ", "")

    def decode_jir(self, ids: list[int]) -> str:
        """JIR出力用にトークンID列をデコードする。

        JIR は空白が構文の区切りになるため、自然文用 decode() のように
        全空白を除去してはいけない。一方で SentencePiece/形態素分割により
        `F 1` や `述語 (` のような余分な空白が入るため、JIR構文に合わせて
        最小限の正規化を行う。
        """
        pieces = []
        specials = {self.bos_id, self.eos_id, self.pad_id}
        for token_id in ids:
            if token_id in specials:
                continue
            piece = self.sp_model.id_to_piece(token_id)
            if piece == "▁":
                continue
            if piece.startswith("▁"):
                piece = piece[1:]
            if piece:
                pieces.append(piece)

        text = " ".join(pieces)
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(
            r"\b([FRQ])((?:\s+\d+)+)\b",
            lambda m: m.group(1) + m.group(2).replace(" ", ""),
            text,
        )
        text = re.sub(r"^(事実|規則|例外|質問)\s*([FRQ]\d+)", r"\1 \2", text)
        text = re.sub(r"\s+:", ":", text)
        text = re.sub(r":\s*", ": ", text)
        text = re.sub(r"なら\s+ば", "ならば", text)
        text = re.sub(r"\s+\(", "(", text)
        text = re.sub(r"\(\s+", "(", text)
        text = re.sub(r"\s+\)", ")", text)
        text = re.sub(r"\s*,\s*", ", ", text)
        text = re.sub(r"\s*=\s*", "=", text)
        text = re.sub(r"\s*\?\s*$", "?", text)
        text = _compact_jir_predicates(text)
        return text.strip()

    def encode_as_pieces(self, text: str) -> list[str]:
        """テキストをトークン文字列のリストにエンコードする（デバッグ用）。"""
        pre_segmented = _pre_segment(text)
        return self.sp_model.encode_as_pieces(pre_segmented)

    def piece_to_id(self, piece: str) -> int:
        return self.sp_model.piece_to_id(piece)

    @property
    def pad_id(self) -> int:
        return self.sp_model.pad_id()

    @property
    def bos_id(self) -> int:
        return self.sp_model.bos_id()

    @property
    def eos_id(self) -> int:
        return self.sp_model.eos_id()

    @property
    def unk_id(self) -> int:
        return self.sp_model.unk_id()


_tagger = None


def _get_tagger():
    """fugashi Tagger の遅延初期化（モジュールレベルのシングルトン）。"""
    global _tagger
    if _tagger is not None:
        return _tagger
    try:
        from fugashi import Tagger

        _tagger = Tagger()
    except Exception:
        _tagger = False  # 失敗を記憶
    return _tagger


def _pre_segment(text: str) -> str:
    """fugashi + unidic-lite で形態素に分割し、空白区切りで返す。

    Tagger はモジュールレベルでキャッシュされる。
    fugashi が使えない場合は、文字単位 + 句読点分割にフォールバック。
    """
    tagger = _get_tagger()
    if tagger and tagger is not False:
        try:
            pieces = [node.surface for node in tagger(text)]
            return " ".join(pieces)
        except Exception:
            pass

    # フォールバック: 句読点・括弧の前後で区切る簡易分割
    _punct = {"、", "。", "「", "」", "（", "）", "：", "！", "？"}
    result = []
    for ch in text:
        if ch in _punct:
            result.append(" " + ch + " ")
        else:
            result.append(ch)
    return "".join(result)


def _collect_texts_for_tokenizer(
    texts: list[str],
    jir_texts: list[str] | None = None,
) -> list[str]:
    """トークナイザ訓練用のテキストを収集・前処理する。"""
    segmented = []
    for text in texts:
        segmented.append(_pre_segment(text))
    if jir_texts:
        for text in jir_texts:
            # JIR はそのまま（既にトークン化されている）
            segmented.append(text)
    return segmented


def train_tokenizer(
    texts: list[str],
    vocab_size: int = 8000,
    model_prefix: str = "kotowake_tokenizer",
    output_dir: str | None = None,
    jir_texts: list[str] | None = None,
) -> MorphTokenizer:
    """形態素事前分割 + SentencePiece BPE トークナイザを訓練する。

    Args:
        texts: 訓練用自然日本語テキスト
        vocab_size: 語彙サイズ（デフォルト 8000。10M モデル用）
        model_prefix: 出力モデルファイルの接頭辞
        output_dir: 出力ディレクトリ
        jir_texts: JIRテキスト（事前分割不要）

    Returns:
        訓練済み MorphTokenizer
    """
    if output_dir is None:
        output_dir = tempfile.mkdtemp()
    else:
        os.makedirs(output_dir, exist_ok=True)

    # 訓練データを準備（形態素事前分割）
    segmented_texts = _collect_texts_for_tokenizer(texts, jir_texts)
    train_path = os.path.join(output_dir, "train.txt")
    with open(train_path, "w", encoding="utf-8") as f:
        for text in segmented_texts:
            f.write(text + "\n")

    model_path = os.path.join(output_dir, model_prefix)

    # JIR 特殊シンボル（vocab_size 調整と訓練の両方で使う）
    user_symbols = [
        "?", "=", ">", "(", ")", ",",
        "事実", "規則", "例外", "優先", "質問",
        "もし", "ならば", "かつ",
        "真", "偽", "推定真", "推定偽", "不明",
        "可能", "義務", "禁止",
        "主体", "対象", "相手", "場所", "時点",
        "原因", "目的", "手段", "起点", "方向",
        "が", "を", "に", "で", "から", "と", "へ", "まで",
        "は", "も", "だけ", "しか", "さえ", "こそ", "のみ",
    ]

    # データが少ない場合は vocab_size を自動調整
    with open(train_path, "r", encoding="utf-8") as f:
        content = f.read()
    # 空白区切りで入っているので、ユニークな「単語」数を数える
    unique_pieces = set(content.split())
    max_possible = len(unique_pieces) + len(user_symbols) + 5  # 特殊トークン分
    actual_vocab_size = min(vocab_size, max_possible)
    if actual_vocab_size < vocab_size:
        print(
            f"  注意: 訓練データが少ないため vocab_size を "
            f"{vocab_size} → {actual_vocab_size} に調整しました"
        )

    # SentencePiece 訓練
    spm.SentencePieceTrainer.train(
        input=train_path,
        model_prefix=model_path,
        vocab_size=actual_vocab_size,
        character_coverage=1.0,
        model_type="bpe",
        max_sentence_length=4096,
        split_by_whitespace=True,
        hard_vocab_limit=False,
        bos_id=0,
        eos_id=1,
        pad_id=2,
        unk_id=3,
        user_defined_symbols=user_symbols,
    )

    sp_model = spm.SentencePieceProcessor()
    sp_model.load(f"{model_path}.model")

    return MorphTokenizer(sp_model=sp_model, vocab_size=sp_model.vocab_size())


def load_tokenizer(model_path: str) -> MorphTokenizer:
    """訓練済みトークナイザを読み込む。"""
    sp_model = spm.SentencePieceProcessor()
    sp_model.load(model_path)
    return MorphTokenizer(sp_model=sp_model, vocab_size=sp_model.vocab_size())


def _compact_jir_predicates(text: str) -> str:
    """JIRの述語位置にだけ入った分かち書き空白を除去する。"""

    def repl(m: re.Match[str]) -> str:
        return m.group(1) + m.group(2).replace(" ", "") + "("

    text = re.sub(r"^((?:事実|質問) [FQ]\d+: )([^()=:?,]+?)\s*\(", repl, text)
    text = re.sub(r"((?:もし|ならば|かつ) )([^()=:?,]+?)\s*\(", repl, text)
    text = re.sub(
        r"(=)([^,()]+?)(?=\s*(?:,|\)))",
        lambda m: m.group(1) + m.group(2).strip().replace(" ", ""),
        text,
    )
    return text
