import re
from typing import List

_WORD = re.compile(r"\w+", re.UNICODE)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def tokenize(text: str) -> List[str]:
    return [w.lower() for w in _WORD.findall(text)]


def split_sentences(text: str) -> List[str]:
    parts = [s.strip() for s in _SENT.split(text.replace("\n", " ")) if s.strip()]
    return parts


_enc = None


def count_tokens(text: str) -> int:
    """Token count used for cost accounting. Uses tiktoken when available,
    otherwise a words*1.3 approximation (so absolute numbers will differ)."""
    global _enc
    if _enc is None:
        try:
            import tiktoken
            _enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _enc = False
    if _enc:
        return len(_enc.encode(text))
    return int(len(text.split()) * 1.3) + 1
