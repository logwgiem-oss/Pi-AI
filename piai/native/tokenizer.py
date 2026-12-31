"""GGUF tokenizer support for PiAI (SentencePiece and GPT-2 byte-level BPE).

The tokenizer is intentionally independent of external inference packages. It reads
the tokenizer arrays already parsed by the GGUF metadata reader and implements
the byte-to-unicode mapping and ranked merge loop used by GPT-2 style tokenizers.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


class TokenizerError(ValueError):
    """Invalid or unsupported tokenizer metadata."""


@dataclass(frozen=True)
class TokenizerConfig:
    tokens: tuple[str, ...]
    scores: tuple[float, ...]
    token_to_id: dict[str, int]
    merges: dict[tuple[str, str], int]
    add_bos: bool
    add_eos: bool
    bos_id: int | None
    eos_id: int | None
    unk_id: int | None


def _byte_encoder() -> dict[int, str]:
    """Return the reversible GPT-2 bytes-to-Unicode alphabet."""
    visible = list(range(ord("!"), ord("~") + 1))
    visible += list(range(ord("¡"), ord("¬") + 1))
    visible += list(range(ord("®"), ord("ÿ") + 1))
    codepoints = visible[:]
    extra = 0
    for value in range(256):
        if value not in visible:
            visible.append(value)
            codepoints.append(256 + extra)
            extra += 1
    return {value: chr(codepoint) for value, codepoint in zip(visible, codepoints)}


_BYTE_ENCODER = _byte_encoder()

# GPT-2 byte-level BPE is applied independently to regex-defined text pieces.
# Merging the entire prompt as one byte stream can create token sequences that
# the model was never trained to see (and often fails on ordinary punctuation).
_BPE_PIECE_RE = re.compile(
    r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+",
    re.IGNORECASE,
)


def _split_bpe_pieces(text: str) -> list[str]:
    """Split text into GPT-2-style BPE pieces, never dropping unmatched input.

    Python's standard re engine does not implement the Unicode character
    properties used by the reference GPT-2 pattern. Walk the input instead of
    using finditer (which can silently skip characters); preserve any gap as a
    separate piece so unusual Unicode/control characters still reach byte BPE.
    """
    pieces: list[str] = []
    cursor = 0
    while cursor < len(text):
        match = _BPE_PIECE_RE.match(text, cursor)
        if match is not None:
            piece = match.group(0)
            if piece:
                pieces.append(piece)
                cursor = match.end()
                continue
        # Guarantee forward progress for characters the approximate pattern
        # does not recognize. They are still encoded through the UTF-8 byte map.
        pieces.append(text[cursor])
        cursor += 1
    return pieces


class GGUFTokenizer:
    """Tokenizer for common GGUF GPT-2 BPE and unigram token vocabularies."""
    def __init__(self, metadata: dict):
        self._metadata = metadata
        tokens = metadata.get("tokenizer.ggml.tokens")
        if not isinstance(tokens, list) or not tokens or not all(isinstance(x, str) for x in tokens):
            raise TokenizerError("GGUF is missing tokenizer.ggml.tokens.")
        scores = metadata.get("tokenizer.ggml.scores")
        if not isinstance(scores, list) or len(scores) != len(tokens):
            scores = [0.0] * len(tokens)
        self.tokens = tuple(tokens)
        self.scores = tuple(float(x) for x in scores)
        self.token_to_id = {token: i for i, token in enumerate(tokens)}
        if len(self.token_to_id) != len(tokens):
            raise TokenizerError("Tokenizer vocabulary contains duplicate token strings.")
        raw_merges = metadata.get("tokenizer.ggml.merges") or []
        self.merges: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(raw_merges):
            if isinstance(merge, str):
                parts = merge.split(" ", 1)
                if len(parts) == 2:
                    self.merges[(parts[0], parts[1])] = rank
        self.model = metadata.get("tokenizer.ggml.model", "")
        self.add_bos = bool(metadata.get("tokenizer.ggml.add_bos_token", False))
        self.add_eos = bool(metadata.get("tokenizer.ggml.add_eos_token", False))
        self.bos_id = self._special_id("tokenizer.ggml.bos_token_id")
        self.eos_id = self._special_id("tokenizer.ggml.eos_token_id")
        self.unk_id = self._special_id("tokenizer.ggml.unknown_token_id")
        self._specials = sorted(
            ((token, i) for i, token in enumerate(tokens)
             if token.startswith("<") and token.endswith(">") and len(token) > 2),
            key=lambda item: len(item[0]), reverse=True,
        )

    def _special_id(self, key):
        value = self._metadata_int(key)
        if value is not None and not 0 <= value < len(self.tokens):
            raise TokenizerError(f"{key} is outside the tokenizer vocabulary.")
        return value

    def _metadata_int(self, key):
        # IDs are retained by read_metadata; absence is valid for some vocabularies.
        return getattr(self, "_metadata", {}).get(key)

    @classmethod
    def from_metadata(cls, metadata):
        obj = cls.__new__(cls)
        obj._metadata = metadata
        cls.__init__(obj, metadata)
        return obj

    def _bpe(self, text: str) -> list[int]:
        pieces = [_BYTE_ENCODER[b] for b in text.encode("utf-8")]
        while len(pieces) > 1:
            best = None
            best_rank = None
            for i in range(len(pieces) - 1):
                rank = self.merges.get((pieces[i], pieces[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best, best_rank = i, rank
            if best is None:
                break
            pieces[best:best + 2] = [pieces[best] + pieces[best + 1]]
        result = []
        for piece in pieces:
            token_id = self.token_to_id.get(piece)
            if token_id is None:
                if self.unk_id is None:
                    raise TokenizerError(f"Tokenizer has no token for byte piece {piece!r}.")
                token_id = self.unk_id
            result.append(token_id)
        return result

    def _unigram(self, text: str) -> list[int]:
        """Viterbi segmentation for SentencePiece unigram vocabularies."""
        normalized = "▁" + text.replace(" ", "▁")
        n = len(normalized)
        best = [float("-inf")] * (n + 1)
        back = [None] * (n + 1)
        best[0] = 0.0
        # Exclude control/unknown pieces from ordinary text segmentation.
        usable = [(piece, i, self.scores[i]) for i, piece in enumerate(self.tokens)
                  if piece and not (piece.startswith("<") and piece.endswith(">"))]
        for pos in range(n):
            if best[pos] == float("-inf"):
                continue
            for piece, token_id, score in usable:
                if normalized.startswith(piece, pos):
                    end = pos + len(piece)
                    candidate = best[pos] + score
                    if candidate > best[end]:
                        best[end] = candidate
                        back[end] = (pos, token_id)
        if back[n] is None:
            if self.unk_id is None:
                raise TokenizerError("SentencePiece unigram text cannot be segmented and no unknown token is defined.")
            # Fall back one Unicode character at a time, preserving progress.
            result = []
            pos = 0
            while pos < n:
                choices = [(len(piece), token_id) for piece, token_id, _ in usable
                           if normalized.startswith(piece, pos)]
                if choices:
                    length, token_id = max(choices)
                    result.append(token_id)
                    pos += length
                else:
                    result.append(self.unk_id)
                    pos += 1
            return result
        result = []
        pos = n
        while pos:
            previous, token_id = back[pos]
            result.append(token_id)
            pos = previous
        result.reverse()
        return result

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("Tokenizer input must be text.")
        ids: list[int] = []
        model = str(self.model).lower()
        unigram = model in ("llama", "unigram", "sentencepiece")
        cursor = 0
        while cursor < len(text):
            # GGUF special-token spellings may occur inside a prompt template.
            # Match them before normal text tokenization for both BPE and
            # SentencePiece models, otherwise chat markers become unknown text.
            match = next(
                ((special, token_id) for special, token_id in self._specials
                 if text.startswith(special, cursor)),
                None,
            )
            if match:
                ids.append(match[1])
                cursor += len(match[0])
                continue
            next_special = min(
                (position for special, _ in self._specials
                 if (position := text.find(special, cursor)) >= 0),
                default=len(text),
            )
            segment = text[cursor:next_special]
            if segment:
                if unigram:
                    ids.extend(self._unigram(segment))
                else:
                    for piece in _split_bpe_pieces(segment):
                        ids.extend(self._bpe(piece))
            cursor = next_special
        if add_special_tokens and self.add_bos and self.bos_id is not None:
            ids.insert(0, self.bos_id)
        if add_special_tokens and self.add_eos and self.eos_id is not None:
            ids.append(self.eos_id)
        return ids

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        inverse = {char: byte for byte, char in _BYTE_ENCODER.items()}
        output = bytearray()
        for token_id in token_ids:
            if not isinstance(token_id, int) or not 0 <= token_id < len(self.tokens):
                raise TokenizerError(f"Token ID out of range: {token_id!r}.")
            token = self.tokens[token_id]
            if skip_special_tokens and any(token == s for s, _ in self._specials):
                continue
            try:
                output.extend(inverse[char] for char in token)
            except KeyError:
                # Unigram/SentencePiece vocabularies use visible Unicode pieces.
                output.extend(token.replace("▁", " ").encode("utf-8"))
        return output.decode("utf-8", errors="replace")
