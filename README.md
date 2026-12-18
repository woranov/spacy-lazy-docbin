# spacy-lazy-docbin

Indexable, lazy-loadable, and chunked `DocBin` wrappers for spaCy.

## Usage

### Indexed `DocBin` & sentence views

```python
import spacy
from spacy_lazy_docbin import DocBin

nlp = spacy.blank("en")
nlp.add_pipe("sentencizer")
docs = list(nlp.pipe(["First doc. Second sentence.", "Another doc."]))

docbin = DocBin(docs=docs, vocab=nlp.vocab)
docbin[0]           # single Doc
docbin[-1]          # negative indexing
docbin[0:2]         # slicing
docbin.sentences[1] # sentence Span by global index
```

### Lazy loading (`LazyDocBin`)

```python
from spacy_lazy_docbin import LazyDocBin

lazy = LazyDocBin(vocab=nlp.vocab, path="docs.spacy")
doc = lazy[0]         # loads from disk on first access
lazy.save_and_unload()
```

### Chunked storage (`DocBinChunks`)

```python
from spacy_lazy_docbin import DocBinChunks

chunks = DocBinChunks.create(nlp.vocab, "corpus_chunks", chunk_size=1000, keep_last_n_chunks=2)
for doc in docs:
    chunks.add(doc)
chunks.save()

loaded = DocBinChunks.load(nlp.vocab, "corpus_chunks")
loaded[0]
loaded.sentences[1]
```
