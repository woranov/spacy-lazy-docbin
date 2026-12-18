from typing import TYPE_CHECKING, Sequence, overload

from spacy_lazy_docbin.indexer import GroupedInnerAccessorMixin
from spacy_lazy_docbin.utils import docbin_sentence_counts

if TYPE_CHECKING:
    from spacy_lazy_docbin.base import DocBin, Sentence
    from spacy_lazy_docbin.chunked import DocBinChunks


class _DocSentencesProxy(Sequence[list["Sentence"]]):
    def __init__(self, docbin: "DocBin"):
        self.docbin = docbin

    def __len__(self) -> int:
        return len(self.docbin)

    @overload
    def __getitem__(self, k: int) -> list["Sentence"]: ...
    @overload
    def __getitem__(self, k: slice) -> list[list["Sentence"]]: ...
    def __getitem__(self, k: int | slice) -> list["Sentence"] | list[list["Sentence"]]:
        if isinstance(k, int):
            return list(self.docbin[k].sents)
        elif isinstance(k, slice):
            return [list(doc.sents) for doc in self.docbin[k]]
        raise TypeError(k)


class DocBinSentenceView(GroupedInnerAccessorMixin["Sentence"]):
    def __init__(self, docbin: "DocBin", sent_counts: list[int] | None = None):
        self.docbin = docbin
        self._sent_counts = sent_counts
        self._data = _DocSentencesProxy(docbin)

    @property
    def data(self):
        return self._data

    def counts(self) -> list[int]:
        if self._sent_counts is not None:
            return self._sent_counts
        return docbin_sentence_counts(self.docbin)


class DocBinChunksSentenceView(GroupedInnerAccessorMixin["Sentence"]):
    def __init__(self, docbin: "DocBinChunks"):
        self.docbin = docbin

    @property
    def data(self):
        return [
            DocBinSentenceView(docbin, chunk_meta["sentences"])
            for docbin, chunk_meta in zip(self.docbin.docbins, self.docbin.meta["chunks"])
        ]

    def counts(self) -> list[int]:
        return [
            sum(chunk_meta["sentences"]) for chunk_meta in self.docbin.meta["chunks"]
        ]


class SentenceView(GroupedInnerAccessorMixin["Sentence"]):
    def __init__(self, docbin: "DocBin | DocBinChunks"):
        from spacy_lazy_docbin.base import DocBin
        from spacy_lazy_docbin.chunked import DocBinChunks

        self.docbin = docbin
        if isinstance(docbin, DocBin):
            self._impl = DocBinSentenceView(docbin)
        elif isinstance(docbin, DocBinChunks):
            self._impl = DocBinChunksSentenceView(docbin)
        else:
            raise TypeError(
                f"Must be {DocBin.__qualname__} or {DocBinChunks.__qualname__}, not {type(docbin)}"
            )

    @property
    def data(self):
        return self._impl.data

    def counts(self) -> list[int]:
        return self._impl.counts()
