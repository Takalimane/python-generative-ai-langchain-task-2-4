import json

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag_agent_app.diagnostics import StageError
from rag_agent_app.providers import EmbeddingSpec
from rag_agent_app.rag import (
    INDEX_METADATA_FILE,
    DocumentIndex,
    EmbeddingMetadata,
    answer_from_index,
)


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0]


class BrokenEmbeddings(Embeddings):
    def embed_documents(self, texts):
        raise RuntimeError("403 sk-or-secret-value")

    def embed_query(self, text):
        raise RuntimeError("403 sk-or-secret-value")


def test_index_loads_text_and_retrieves(tmp_path):
    document = tmp_path / "notes.txt"
    document.write_text("Datheon teaches secure software engineering.", encoding="utf-8")

    index = DocumentIndex(FakeEmbeddings())
    count = index.load_files([document])

    assert count >= 1
    results = index.retrieve("secure software")
    assert results


def test_index_saves_and_validates_embedding_metadata(tmp_path):
    document = tmp_path / "notes.txt"
    document.write_text("Datheon teaches secure software engineering.", encoding="utf-8")
    spec = EmbeddingSpec("local", "BAAI/bge-small-en-v1.5", 2)
    index = DocumentIndex(FakeEmbeddings(), spec=spec)
    index.load_files([document])

    target = index.save(tmp_path / "index")

    metadata = json.loads((target / INDEX_METADATA_FILE).read_text(encoding="utf-8"))
    assert metadata == spec.as_dict()
    loaded = DocumentIndex.load(
        FakeEmbeddings(), target, expected=spec
    )
    assert loaded.spec == spec
    with pytest.raises(StageError) as error:
        DocumentIndex.load(
            FakeEmbeddings(),
            target,
            expected=EmbeddingSpec("gemini", "models/gemini-embedding-001", 3072),
        )
    assert error.value.stage == "retrieval"
    assert "rebuild with: rag_cli index" in str(error.value)


def test_index_load_rejects_missing_metadata(tmp_path):
    document = tmp_path / "notes.txt"
    document.write_text("Datheon teaches secure software engineering.", encoding="utf-8")
    spec = EmbeddingSpec("local", "BAAI/bge-small-en-v1.5", 2)
    index = DocumentIndex(FakeEmbeddings(), spec=spec)
    index.load_files([document])
    target = index.save(tmp_path / "index")
    (target / INDEX_METADATA_FILE).unlink()

    with pytest.raises(StageError) as error:
        DocumentIndex.load(
            FakeEmbeddings(),
            target,
            expected=EmbeddingSpec("local", "BAAI/bge-small-en-v1.5", 2),
        )

    assert error.value.stage == "retrieval"
    assert "no embedding metadata" in str(error.value).lower()


def test_embedding_failure_is_stage_labeled_and_redacted(tmp_path):
    document = tmp_path / "notes.txt"
    document.write_text("Datheon teaches secure software engineering.", encoding="utf-8")
    index = DocumentIndex(BrokenEmbeddings())

    with pytest.raises(StageError) as error:
        index.load_files([document])

    assert error.value.stage == "embedding"
    assert "403" in str(error.value)
    assert "sk-or-secret-value" not in str(error.value)


def test_chat_failure_is_stage_labeled(tmp_path):
    document = tmp_path / "notes.txt"
    document.write_text("Datheon teaches secure software engineering.", encoding="utf-8")
    index = DocumentIndex(FakeEmbeddings())
    index.load_files([document])
    model = type("BrokenModel", (), {"invoke": lambda self, prompt: (_ for _ in ()).throw(RuntimeError("boom"))})()

    with pytest.raises(StageError) as error:
        answer_from_index(index, "What does Datheon teach?", model)

    assert error.value.stage == "chat"


def test_embedding_metadata_mismatch_message_names_backend_and_dimension(tmp_path):
    metadata = EmbeddingMetadata.from_spec(
        EmbeddingSpec("gemini", "models/gemini-embedding-001", 3072)
    )
    message = metadata.mismatch_message(
        EmbeddingSpec("local", "BAAI/bge-small-en-v1.5", 384)
    )

    assert "gemini" in message.lower()
    assert "local" in message.lower()
    assert "3072" in message
    assert "384" in message
