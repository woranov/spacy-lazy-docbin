from os import PathLike
from pathlib import Path
from typing import Iterator

from spacy.tokens import Doc
from spacy.vocab import Vocab

from spacy_lazy_docbin.base import BaseDocBin, DocBin
from spacy_lazy_docbin.logging import logger


class LazyDocBin(DocBin):
    def __init__(self, *args, path: PathLike, **kwargs):
        self.path = Path(path)
        self._loaded = False
        super().__init__(*args, **kwargs)

    def _load(self):
        if not self._loaded:
            self._loaded = True
            try:
                if self.path.exists():
                    # we allow for docs being added before loading the file
                    if self.tokens:
                        existing_docs_bin = BaseDocBin(
                            attrs=self.attrs,
                            store_user_data=self.store_user_data,
                            docs=super().get_docs(),
                        )
                    else:
                        existing_docs_bin = None

                    logger.info(f"Loading DocBin from {self.path}")
                    self.from_disk(self.path)
                    if existing_docs_bin:
                        super().merge(existing_docs_bin)
                else:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    super().to_disk(self.path)
            except Exception:
                self._loaded = False
                raise

    def save_and_unload(self):
        if not self._loaded and not self.tokens:
            return
        self.to_disk(self.path)
        self.tokens = []
        self.spaces = []
        self.cats = []
        self.span_groups = []
        self.user_data = []
        self.flags = []
        self.strings = set()
        self._loaded = False

    def __len__(self) -> int:
        self._load()
        return super().__len__()

    def get_doc(self, i: int, vocab: Vocab | None = None) -> Doc:
        self._load()
        return super().get_doc(i, vocab)

    def get_docs(self, vocab: Vocab | None = None) -> Iterator[Doc]:
        self._load()
        return super().get_docs(vocab)

    def merge(self, other: BaseDocBin):
        self._load()
        super().merge(other)

    def to_disk(self, path: PathLike):
        self._load()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        super().to_disk(path)
