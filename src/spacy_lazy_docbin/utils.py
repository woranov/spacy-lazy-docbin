from typing import Self, TypeVar

from spacy.attrs import SENT_START
from spacy.tokens import DocBin


def docbin_sentence_counts(docbin: DocBin) -> list[int]:
    if hasattr(docbin, "_load"):
        docbin._load()  # type: ignore
    sent_col = docbin.attrs.index(SENT_START)
    return [int((toks[:, sent_col] == 1).sum()) if len(toks) else 0 for toks in docbin.tokens]


class MissingType:
    def __new__(cls) -> Self:
        if not hasattr(cls, "_instance"):
            cls._instance = super().__new__(cls)

        return cls._instance

    def __repr__(self):
        return "<missing>"


T = TypeVar("T")
MISSING = MissingType()
Omittable = T | MissingType
