import pytest

from spacy_lazy_docbin import DocBin, DocBinChunks, LazyDocBin


def as_texts(items):
    return [item.text for item in items]


def test_docbin_indexing(nlp, docs):
    docbin = DocBin(docs=docs, vocab=nlp.vocab)

    assert len(docbin) == 10
    assert docbin[0].text == docs[0].text
    assert docbin[-1].text == docs[-1].text
    assert as_texts(docbin[2:5]) == as_texts(docs[2:5])
    assert as_texts(docbin[2:3]) == as_texts(docs[2:3])
    assert docbin[5:5] == []
    assert as_texts(docbin[::-1]) == as_texts(docs[::-1])

    with pytest.raises(TypeError):
        _ = docbin["bad"]  # type: ignore


def test_docbin_sentences(nlp, docs):
    docbin = DocBin(docs=docs, vocab=nlp.vocab)
    expected = [sent for doc in docs for sent in doc.sents]

    assert len(docbin.sentences) == len(expected) == 30
    assert docbin.sentences[0].text == expected[0].text
    assert docbin.sentences[-1].text == expected[-1].text
    assert docbin.sentences[4].text == expected[4].text
    assert as_texts(docbin.sentences[4:5]) == as_texts(expected[4:5])
    assert as_texts(docbin.sentences[2:8]) == as_texts(expected[2:8])
    assert docbin.sentences[5:5] == []
    assert as_texts(docbin.sentences[::4]) == as_texts(expected[::4])


def test_lazy_docbin(nlp, docs, tmp_path):
    path = tmp_path / "docs.spacy"
    DocBin(docs=docs[:5], vocab=nlp.vocab).to_disk(path)

    lazy = LazyDocBin(vocab=nlp.vocab, path=path)
    assert not lazy._loaded
    assert lazy[0].text == docs[0].text
    assert lazy._loaded
    assert len(lazy) == 5

    lazy.add(docs[5])
    lazy.save_and_unload()
    assert not lazy._loaded
    assert len(lazy) == 6
    assert lazy[5].text == docs[5].text


def test_lazy_docbin_add_before_load(nlp, docs, tmp_path):
    path = tmp_path / "docs.spacy"
    DocBin(docs=docs[:2], vocab=nlp.vocab).to_disk(path)

    lazy = LazyDocBin(vocab=nlp.vocab, path=path)
    lazy.add(docs[2])
    assert as_texts(lazy[:]) == as_texts(docs[:3])


def test_docbin_chunks(nlp, docs, tmp_path):
    chunk_dir = tmp_path / "chunks"
    chunks = DocBinChunks.create(nlp.vocab, chunk_dir, chunk_size=3, keep_last_n_chunks=1)
    for doc in docs:
        chunks.add(doc)
    chunks.save()

    assert len(chunks) == 10
    assert len(chunks.docbins) == 4
    assert not chunks.docbins[0]._loaded
    assert chunks.docbins[-1]._loaded

    loaded = DocBinChunks.load(nlp.vocab, chunk_dir)
    assert len(loaded) == 10
    assert all(not db._loaded for db in loaded.docbins)

    assert loaded[0].text == docs[0].text
    assert loaded.docbins[0]._loaded
    assert not loaded.docbins[1]._loaded

    assert as_texts(loaded[2:7]) == as_texts(docs[2:7])
    assert as_texts(loaded[4:5]) == as_texts(docs[4:5])
    assert loaded[5:5] == []

    expected_sents = [sent for doc in docs for sent in doc.sents]
    assert len(loaded.sentences) == 30
    assert loaded.sentences[10].text == expected_sents[10].text
    assert as_texts(loaded.sentences[7:13]) == as_texts(expected_sents[7:13])
