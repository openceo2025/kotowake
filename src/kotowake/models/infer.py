"""推論（M5: JIR構文制約デコード）。

CLAUDE.md §2.6: 小型モデルの出力は JIR 形式言語に閉じ込める。
ここでは SentencePiece の piece 列に対して軽量な有限状態制約をかける。
生成後は必ず parser/validator で検査する。

実装:
  1. ビームサーチ
  2. JIR 語彙マスク
  3. JIR 構文マスク（文頭、ID、アトム、リテラルの骨格）
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import KotowakeConfig, KotowakeModel
from .tokenizer import MorphTokenizer, load_tokenizer


# JIR 文法で許容されるトークンのパターン
_JIR_RESERVED = frozenset({
    "事実", "規則", "例外", "優先", "質問",
    "もし", "ならば", "かつ",
    "真", "偽", "推定真", "推定偽", "不明",
    "可能", "義務", "禁止",
    ":", "=", ">", "(", ")", ",", "?",
    "主体", "対象", "相手", "場所", "時点", "原因", "目的", "手段", "起点", "方向",
})


def _is_jir_token(piece: str) -> bool:
    """トークンが JIR 文法で有効かどうかを簡易判定する。"""
    # JIR 予約語
    if piece in _JIR_RESERVED:
        return True
    # ひらがな・カタカナ・漢字（自然文由来の述語・値）
    # 英数字（ID）
    if any(
        "぀" <= c <= "ゟ" or  # ひらがな
        "゠" <= c <= "ヿ" or  # カタカナ
        "一" <= c <= "鿿" or  # 漢字
        c.isalnum() or c in "_-/?."
        for c in piece
    ):
        return True
    return False


def _build_grammar_mask(
    tokenizer: MorphTokenizer, device: torch.device
) -> torch.Tensor:
    """JIR文法で無効なトークンをマスクするテンソルを作成する。

    Returns:
        (vocab_size,) のブールテンソル。True = 無効（マスクされる）
    """
    mask = torch.zeros(tokenizer.vocab_size, dtype=torch.bool, device=device)
    for i in range(tokenizer.vocab_size):
        piece = tokenizer.sp_model.id_to_piece(i)
        if not _is_jir_token(piece):
            mask[i] = True
    # 特殊トークンは常に許可
    mask[tokenizer.pad_id] = False
    mask[tokenizer.bos_id] = False
    mask[tokenizer.eos_id] = False
    mask[tokenizer.unk_id] = False
    return mask


@dataclass
class GenerationConfig:
    max_len: int = 256
    min_new_tokens: int = 4
    beam_size: int = 4
    temperature: float = 1.0
    grammar_mask: bool = True
    syntax_mask: bool = True
    length_penalty: float = 0.6


@torch.no_grad()
def generate(
    model: KotowakeModel,
    tokenizer: MorphTokenizer,
    text: str,
    config: GenerationConfig | None = None,
) -> str:
    """自然日本語を JIR に翻訳する。

    Args:
        model: 訓練済みモデル
        tokenizer: トークナイザ
        text: 入力自然日本語
        config: 生成設定

    Returns:
        JIR テキスト
    """
    if config is None:
        config = GenerationConfig()

    device = next(model.parameters()).device
    model.eval()

    # エンコード
    src_ids = _add_special_tokens(
        tokenizer.encode(text),
        tokenizer.bos_id,
        tokenizer.eos_id,
        config.max_len,
    )
    src_tensor = torch.tensor([src_ids], device=device)
    src_pad_mask = src_tensor == tokenizer.pad_id

    # エンコーダ実行
    memory = model.encode(src_tensor, src_key_padding_mask=src_pad_mask)

    # 文法マスク
    grammar_mask = None
    if config.grammar_mask:
        grammar_mask = _build_grammar_mask(tokenizer, device)
    syntax = _SyntaxIndex.build(tokenizer, device) if config.syntax_mask else None

    # ビームサーチ
    beam_size = config.beam_size
    max_len = config.max_len

    # SentencePiece は JIR 目標列にも先頭の dummy prefix "▁" を入れる。
    # 訓練時と同じ prefix でデコードを始めないと、最初の有効トークン以後の
    # 条件付き分布が崩れる。
    initial_seq = _initial_decode_sequence(tokenizer)

    # 初期ビーム: (sequence, log_prob, finished)
    beams = [(initial_seq, 0.0, False)]

    for _ in range(max_len):
        new_beams: list[tuple[list[int], float, bool]] = []

        for seq, score, finished in beams:
            if finished:
                new_beams.append((seq, score, finished))
                continue

            # デコーダ入力
            tgt = torch.tensor([seq], device=device)
            tgt_mask = torch.triu(
                torch.ones((len(seq), len(seq)), dtype=torch.bool, device=device),
                diagonal=1,
            )

            # デコード
            logits = model.decode_step(
                tgt,
                memory,
                tgt_mask,
                memory_key_padding_mask=src_pad_mask,
            )[:, -1, :]

            # 温度
            logits = logits / config.temperature

            # 文法マスク適用
            if grammar_mask is not None:
                logits[:, grammar_mask] = float("-inf")
            if syntax is not None:
                _apply_syntax_constraint(logits, tokenizer, syntax, seq)
            if len(seq) - 1 < config.min_new_tokens:
                logits[:, tokenizer.eos_id] = float("-inf")

            # 確率に変換
            log_probs = F.log_softmax(logits, dim=-1).squeeze(0)

            # トップ beam_size
            top_probs, top_ids = torch.topk(log_probs, beam_size)

            for prob, token_id in zip(top_probs.tolist(), top_ids.tolist()):
                new_seq = seq + [token_id]
                new_score = score + prob
                is_finished = token_id == tokenizer.eos_id or len(new_seq) >= max_len
                new_beams.append((new_seq, new_score, is_finished))

        # ビーム枝刈り
        new_beams.sort(key=lambda x: _beam_score(x, config.length_penalty), reverse=True)
        beams = new_beams[:beam_size]

        # 全ビームが終了
        if all(b[2] for b in beams):
            break

    # 最良ビームをデコード
    best_seq = beams[0][0]
    # BOS/EOS を取り除く
    if best_seq and best_seq[0] == tokenizer.bos_id:
        best_seq = best_seq[1:]
    if best_seq and best_seq[-1] == tokenizer.eos_id:
        best_seq = best_seq[:-1]

    return tokenizer.decode_jir(best_seq)


def _beam_score(
    beam: tuple[list[int], float, bool],
    length_penalty: float,
) -> float:
    seq, score, _finished = beam
    length = max(len(seq) - 1, 1)
    return score / (length ** length_penalty)


@dataclass(frozen=True)
class _SyntaxIndex:
    space: int
    starts: frozenset[int]
    fact_prefix: frozenset[int]
    rule_prefix: frozenset[int]
    query_prefix: frozenset[int]
    digits: frozenset[int]
    colon: frozenset[int]
    lparen: frozenset[int]
    rparen: frozenset[int]
    comma: frozenset[int]
    equals: frozenset[int]
    question: frozenset[int]
    if_kw: frozenset[int]
    then_kw: frozenset[int]
    then_head: frozenset[int]
    then_tail: frozenset[int]
    and_kw: frozenset[int]
    roles: frozenset[int]
    modalities: frozenset[int]
    truth_values: frozenset[int]
    content: frozenset[int]
    eos: int

    @classmethod
    def build(cls, tokenizer: MorphTokenizer, device: torch.device) -> "_SyntaxIndex":
        del device  # kept for symmetry with tensor mask builders

        def ids_where(pred) -> frozenset[int]:
            return frozenset(
                i for i in range(tokenizer.vocab_size)
                if pred(_clean_piece(tokenizer.sp_model.id_to_piece(i)))
            )

        reserved = {
            "事実", "規則", "例外", "優先", "質問",
            "もし", "ならば", "なら", "ば", "かつ",
            "真", "偽", "推定真", "推定偽", "不明",
            "可能", "義務", "禁止",
            "主体", "対象", "相手", "場所", "時点", "原因", "目的", "手段", "起点", "方向",
            ":", "=", ">", "(", ")", ",", "?",
            "F", "R", "Q",
        }

        content = ids_where(
            lambda s: bool(s)
            and s not in reserved
            and not s.isdigit()
            and s != "<unk>"
            and s != "<s>"
            and s != "</s>"
            and s != "<pad>"
            and any(_is_japanese_or_alnum(c) for c in s)
        )

        return cls(
            space=tokenizer.piece_to_id("▁"),
            starts=ids_where(lambda s: s in {"事実", "規則", "例外", "質問"}),
            fact_prefix=ids_where(lambda s: s == "F"),
            rule_prefix=ids_where(lambda s: s == "R"),
            query_prefix=ids_where(lambda s: s == "Q"),
            digits=ids_where(lambda s: s.isdigit()),
            colon=ids_where(lambda s: s == ":"),
            lparen=ids_where(lambda s: s == "("),
            rparen=ids_where(lambda s: s == ")"),
            comma=ids_where(lambda s: s == ","),
            equals=ids_where(lambda s: s == "="),
            question=ids_where(lambda s: s == "?"),
            if_kw=ids_where(lambda s: s == "もし"),
            then_kw=ids_where(lambda s: s == "ならば"),
            then_head=ids_where(lambda s: s == "なら"),
            then_tail=ids_where(lambda s: s == "ば"),
            and_kw=ids_where(lambda s: s == "かつ"),
            roles=ids_where(
                lambda s: s in {"主体", "対象", "相手", "場所", "時点", "原因", "目的", "手段", "起点", "方向"}
            ),
            modalities=ids_where(lambda s: s in {"可能", "義務", "禁止"}),
            truth_values=ids_where(lambda s: s in {"真", "偽", "推定真", "推定偽", "不明"}),
            content=content,
            eos=tokenizer.eos_id,
        )


def _apply_syntax_constraint(
    logits: torch.Tensor,
    tokenizer: MorphTokenizer,
    syntax: _SyntaxIndex,
    seq: list[int],
) -> None:
    allowed = _allowed_next_ids(tokenizer, syntax, tuple(seq))
    if allowed is None:
        return

    mask = torch.ones_like(logits, dtype=torch.bool)
    mask[:, list(allowed)] = False
    logits[:, mask.squeeze(0)] = float("-inf")


def _allowed_next_ids(
    tokenizer: MorphTokenizer,
    syntax: _SyntaxIndex,
    seq: tuple[int, ...],
) -> frozenset[int] | None:
    generated = list(seq[1:])  # BOS を除く
    sig = tuple(
        s for s in (_clean_piece(tokenizer.sp_model.id_to_piece(i)) for i in generated)
        if s
    )

    allowed = _allowed_for_significant(syntax, sig)
    if allowed is None:
        return None

    if generated and generated[-1] == syntax.space:
        return allowed
    if syntax.space >= 0 and syntax.eos not in allowed:
        return frozenset((*allowed, syntax.space))
    return allowed


def _allowed_for_significant(syntax: _SyntaxIndex, sig: tuple[str, ...]) -> frozenset[int] | None:
    if not sig:
        return syntax.starts

    kind = sig[0]
    if kind not in {"事実", "規則", "例外", "質問"}:
        return syntax.starts

    if len(sig) == 1:
        if kind == "事実":
            return syntax.fact_prefix
        if kind in {"規則", "例外"}:
            return syntax.rule_prefix
        if kind == "質問":
            return syntax.query_prefix

    expected_prefix = {"事実": "F", "規則": "R", "例外": "R", "質問": "Q"}[kind]
    if sig[1] != expected_prefix:
        return _ids_for_text(syntax, expected_prefix)

    id_parts: list[str] = []
    idx = 2
    while idx < len(sig) and sig[idx].isdigit():
        id_parts.append(sig[idx])
        idx += 1

    if not id_parts:
        return syntax.digits
    if idx == len(sig):
        return syntax.colon

    if sig[idx] != ":":
        return syntax.colon

    body = sig[idx + 1:]
    if kind == "事実":
        return _allowed_fact_body(syntax, body)
    if kind == "質問":
        return _allowed_query_body(syntax, body)
    return _allowed_rule_body(syntax, body)


def _allowed_fact_body(syntax: _SyntaxIndex, body: tuple[str, ...]) -> frozenset[int]:
    status, allowed = _literal_status(syntax, body, final_kind="fact")
    if status == "done":
        return frozenset({syntax.eos})
    return allowed


def _allowed_query_body(syntax: _SyntaxIndex, body: tuple[str, ...]) -> frozenset[int]:
    status, allowed = _literal_status(syntax, body, final_kind="query")
    if status == "done":
        return frozenset({syntax.eos})
    return allowed


def _allowed_rule_body(syntax: _SyntaxIndex, body: tuple[str, ...]) -> frozenset[int]:
    if not body:
        return syntax.if_kw
    if body[0] != "もし":
        return syntax.if_kw

    parts = body[1:]
    then_at = _find_then_marker(parts)
    if then_at is None:
        if parts and parts[-1] == "なら":
            return syntax.then_tail
        status, allowed = _literal_status(syntax, parts, final_kind="truth_required")
        if status == "done":
            return frozenset((*syntax.and_kw, *syntax.then_kw, *syntax.then_head))
        return allowed

    conclusion = parts[then_at:]
    status, allowed = _literal_status(syntax, conclusion, final_kind="truth_required")
    if status == "done":
        return frozenset({syntax.eos})
    return allowed


def _find_then_marker(parts: tuple[str, ...]) -> int | None:
    for i, part in enumerate(parts):
        if part == "ならば":
            return i + 1
        if part == "なら" and i + 1 < len(parts) and parts[i + 1] == "ば":
            return i + 2
    return None


def _literal_status(
    syntax: _SyntaxIndex,
    parts: tuple[str, ...],
    final_kind: str,
) -> tuple[str, frozenset[int]]:
    atom_status, atom_allowed, atom_end = _atom_status(syntax, parts)
    if atom_status != "done":
        return "need_more", atom_allowed

    rest = parts[atom_end:]
    if final_kind == "fact":
        if not rest:
            return "need_more", frozenset((*syntax.equals, syntax.eos))
        if rest[0] != "=":
            return "need_more", syntax.equals
        if len(rest) == 1:
            return "need_more", syntax.truth_values
        if len(rest) == 2 and rest[1] in {"真", "偽", "推定真", "推定偽", "不明"}:
            return "done", frozenset()
        return "need_more", syntax.truth_values

    if final_kind == "query":
        if not rest:
            return "need_more", syntax.equals
        if rest[0] != "=":
            return "need_more", syntax.equals
        if len(rest) == 1:
            return "need_more", syntax.question
        if len(rest) == 2 and rest[1] == "?":
            return "done", frozenset()
        return "need_more", syntax.question

    if not rest:
        return "need_more", syntax.equals
    if rest[0] != "=":
        return "need_more", syntax.equals
    if len(rest) == 1:
        return "need_more", syntax.truth_values
    if len(rest) == 2 and rest[1] in {"真", "偽", "推定真", "推定偽", "不明"}:
        return "done", frozenset()
    return "need_more", syntax.truth_values


def _atom_status(
    syntax: _SyntaxIndex,
    parts: tuple[str, ...],
) -> tuple[str, frozenset[int], int]:
    if not parts:
        return "need_more", syntax.content, 0

    try:
        lparen_at = parts.index("(")
    except ValueError:
        if len(parts) >= 4:
            return "need_more", syntax.lparen, 0
        if len(parts) >= 2 and parts[-1] == "する" and parts[-2] == "する":
            return "need_more", syntax.lparen, 0
        return "need_more", frozenset((*syntax.content, *syntax.lparen)), 0

    if lparen_at == 0:
        return "need_more", syntax.content, 0

    inner = parts[lparen_at + 1:]
    if ")" in inner:
        rparen_at = lparen_at + 1 + inner.index(")")
        return "done", frozenset(), rparen_at + 1

    return "need_more", _allowed_inside_atom(syntax, inner), 0


def _allowed_inside_atom(syntax: _SyntaxIndex, inner: tuple[str, ...]) -> frozenset[int]:
    if not inner:
        return frozenset((*syntax.roles, *syntax.modalities, *syntax.rparen))

    last = inner[-1]
    if last in {",", "("}:
        return frozenset((*syntax.roles, *syntax.modalities))
    if last in {"可能", "義務", "禁止"}:
        return syntax.rparen
    if last in {"主体", "対象", "相手", "場所", "時点", "原因", "目的", "手段", "起点", "方向"}:
        return syntax.equals
    if last == "=":
        return syntax.content

    since_sep = 0
    for part in reversed(inner):
        if part in {",", "("}:
            break
        since_sep += 1
    if since_sep >= 5:
        return frozenset((*syntax.comma, *syntax.rparen))
    return frozenset((*syntax.content, *syntax.comma, *syntax.rparen))


def _ids_for_text(syntax: _SyntaxIndex, text: str) -> frozenset[int]:
    if text == "F":
        return syntax.fact_prefix
    if text == "R":
        return syntax.rule_prefix
    if text == "Q":
        return syntax.query_prefix
    return frozenset()


def _clean_piece(piece: str) -> str:
    if piece == "▁":
        return ""
    if piece.startswith("▁"):
        return piece[1:]
    return piece


def _is_japanese_or_alnum(ch: str) -> bool:
    return (
        "぀" <= ch <= "ゟ"
        or "゠" <= ch <= "ヿ"
        or "一" <= ch <= "鿿"
        or ch.isalnum()
        or ch in "_-/."
    )


def _add_special_tokens(
    ids: list[int],
    bos_id: int,
    eos_id: int,
    max_len: int,
) -> list[int]:
    if max_len < 2:
        return ids[:max_len]
    return [bos_id, *ids[: max_len - 2], eos_id]


def _initial_decode_sequence(tokenizer: MorphTokenizer) -> list[int]:
    seq = [tokenizer.bos_id]
    space_id = tokenizer.piece_to_id("▁")
    if space_id >= 0 and space_id not in {
        tokenizer.bos_id,
        tokenizer.eos_id,
        tokenizer.pad_id,
        tokenizer.unk_id,
    }:
        seq.append(space_id)
    return seq


def load_model(
    checkpoint_path: str,
    tokenizer_path: str | None = None,
    device: str = "cpu",
) -> tuple[KotowakeModel, MorphTokenizer]:
    """チェックポイントからモデルとトークナイザを読み込む。

    Args:
        checkpoint_path: .pt ファイルのパス
        tokenizer_path: .model ファイルのパス（None の場合は checkpoint と同じディレクトリ）
        device: デバイス

    Returns:
        (model, tokenizer)
    """
    import os

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = KotowakeModel(config).to(device)
    model.load_state_dict(checkpoint["model"])

    if tokenizer_path is None:
        tokenizer_path = os.path.join(
            os.path.dirname(checkpoint_path), "kotowake_tokenizer.model"
        )
    tokenizer = load_tokenizer(tokenizer_path)

    return model, tokenizer
