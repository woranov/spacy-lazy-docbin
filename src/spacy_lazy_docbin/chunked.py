from pathlib import Path
from typing import Self, Sequence, TypedDict, cast

import srsly
from spacy.tokens import Doc
from spacy.util import SimpleFrozenList
from spacy.vocab import Vocab

from spacy_lazy_docbin.base import PathLike
from spacy_lazy_docbin.indexer import GroupedInnerAccessorMixin
from spacy_lazy_docbin.lazy import LazyDocBin
from spacy_lazy_docbin.sentence_view import SentenceView
from spacy_lazy_docbin.utils import docbin_sentence_counts


class ChunkInfo(TypedDict):
    size: int
    offset: int
    sentences: list[int]
    path: str


class ChunksTotalsInfo(TypedDict):
    size: int
    sentences: list[int]


class ChunksInfo(TypedDict):
    chunk_size: int
    chunks: list[ChunkInfo]
    totals: ChunksTotalsInfo


class DocBinChunks(GroupedInnerAccessorMixin[Doc]):
    def __init__(
        self,
        vocab: Vocab,
        path: PathLike,
        meta: ChunksInfo,
        keep_last_n_chunks: int = -1,
        docbins: Sequence[LazyDocBin] = SimpleFrozenList(),
        num_padding=2,
        **docbin_init_kwargs,
    ):
        self.vocab = vocab
        self.path = Path(path)
        self.meta = meta
        self.keep_last_n_chunks = keep_last_n_chunks
        self.docbins = list(docbins)
        self.num_padding = num_padding
        self.docbin_init_kwargs = docbin_init_kwargs
        self.sentences = SentenceView(self)

    @property
    def data(self) -> Sequence[LazyDocBin]:
        return self.docbins

    @classmethod
    def load(
        cls,
        vocab: Vocab,
        path: PathLike,
        keep_last_n_chunks=-1,
        docbin_init_kwargs=None,
    ) -> Self:
        path = Path(path)
        meta_path = path if path.is_file() else path / "meta.json"
        base_dir = meta_path.parent
        meta = cast(ChunksInfo, srsly.read_json(meta_path))

        docbins = [
            LazyDocBin(
                vocab=vocab,
                path=base_dir / chunk["path"],
                **(docbin_init_kwargs or {}),
            )
            for chunk in meta["chunks"]
        ]

        return cls(
            vocab=vocab,
            path=base_dir,
            meta=meta,
            docbins=docbins,
            keep_last_n_chunks=keep_last_n_chunks,
            **(docbin_init_kwargs or {}),
        )

    @classmethod
    def create(
        cls,
        vocab: Vocab,
        path: PathLike,
        chunk_size: int,
        keep_last_n_chunks=-1,
        **docbin_init_kwargs,
    ) -> Self:
        path = Path(path)
        meta: ChunksInfo = {
            "chunk_size": chunk_size,
            "chunks": [],
            "totals": {"size": 0, "sentences": []},
        }

        return cls(
            vocab=vocab,
            path=path,
            meta=meta,
            keep_last_n_chunks=keep_last_n_chunks,
            **docbin_init_kwargs,
        )

    def _chunk_filename(self, index: int) -> str:
        return f"chunk-{{:0{self.num_padding}d}}.spacy".format(index)

    def counts(self) -> list[int]:
        return [chunk["size"] for chunk in self.meta["chunks"]]

    def add_chunk(self, docbin: LazyDocBin):
        size = len(docbin) if (docbin._loaded or docbin.tokens) else 0
        offset = self.meta["totals"]["size"]
        sent_counts = docbin_sentence_counts(docbin) if size else []
        docbin_filename = self._chunk_filename(len(self.docbins))
        docbin.path = self.path / docbin_filename

        self.docbins.append(docbin)
        self.meta["chunks"].append(
            {
                "size": size,
                "offset": offset,
                "sentences": sent_counts,
                "path": docbin_filename,
            }
        )
        self.meta["totals"]["size"] += size
        self.meta["totals"]["sentences"] += [sum(sent_counts)]

        if self.keep_last_n_chunks > 0:
            for old_docbin in self.docbins[: -self.keep_last_n_chunks]:
                old_docbin.save_and_unload()

    def add(self, doc: Doc):
        if not self.docbins or self.meta["chunks"][-1]["size"] >= self.meta["chunk_size"]:
            path = self.path / self._chunk_filename(len(self.docbins))
            docbin = LazyDocBin(**self.docbin_init_kwargs, vocab=self.vocab, path=path)
            self.add_chunk(docbin)

        self.docbins[-1].add(doc)

        sent_count = len(list(doc.sents))
        self.meta["chunks"][-1]["size"] += 1
        self.meta["chunks"][-1]["sentences"] += [sent_count]
        self.meta["totals"]["size"] += 1
        self.meta["totals"]["sentences"][-1] += sent_count

    def save(self):
        self.path.mkdir(parents=True, exist_ok=True)
        for docbin in self.docbins:
            if docbin._loaded or docbin.tokens:
                docbin.to_disk(docbin.path)
        srsly.write_json(self.path / "meta.json", self.meta)
