"""ChromaDB semantic search with local all-MiniLM-L6-v2 embeddings (real index)."""
from __future__ import annotations

import numpy as np

from backend.rag_store import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_DIM, chunk_markdown_document
from tests.conftest import ROOT


def test_index_populated(kb):
    stats = kb.stats()
    assert stats["chunks"] >= 50 and stats["dimension"] == 384 and stats["distance"] == "cosine"
    assert {"diabetes", "anticoagulation", "renal_dosing"} <= set(stats["categories"])


def test_embeddings_are_384d_unit_vectors(kb):
    v = np.array(kb.embeddings.embed_query("warfarin bleeding risk"))
    assert v.shape == (EMBEDDING_DIM,)
    assert abs(np.linalg.norm(v) - 1.0) < 1e-3


def test_semantic_query_finds_metformin_renal_guidance(kb):
    """No keyword overlap with 'metformin', 'lactic acidosis' or 'eGFR' in the query."""
    results = kb.search("high blood sugar pill kidney risk", k=8, threshold=0.30)
    assert results, "nothing above threshold"
    assert all(r.similarity >= 0.30 for r in results)
    assert any("metformin" in r.text.lower() and ("lactic acidosis" in r.text.lower() or "egfr" in r.text.lower()) for r in results)
    top = results[0]
    assert top.source and top.title and top.section and top.chunk_id and top.snippet


def test_results_sorted_and_threshold_enforced(kb):
    results = kb.search("blood thinner combined with painkiller causes bleeding", k=10, threshold=0.0)
    sims = [r.similarity for r in results]
    assert sims == sorted(sims, reverse=True)
    assert kb.search("blood thinner combined with painkiller causes bleeding", threshold=0.95) == []


def test_metadata_filter(kb):
    results = kb.search("monitoring", k=10, threshold=0.0, category="anticoagulation")
    assert results and all(r.category == "anticoagulation" for r in results)
    met = kb.search("dose", k=5, threshold=0.0, drug_name="metformin")
    assert met and all(r.drug_name == "metformin" for r in met)


def test_chunking_size_and_overlap():
    chunks = chunk_markdown_document(ROOT / "data/clinical_docs/guidelines/renal_dose_adjustment.md",
                                     ROOT / "data/clinical_docs")
    bodies = [c["text"].split("] ", 1)[1] for c in chunks]
    assert all(len(b) <= CHUNK_SIZE for b in bodies)
    # Overlap: a long paragraph (no newlines) is split on sentence boundaries with ~120 chars carried over.
    from backend.rag_store import make_splitter

    paragraph = " ".join(b.replace("\n", " ") for b in bodies)
    pieces = make_splitter().split_text(paragraph)
    assert len(pieces) >= 3 and all(len(p) <= CHUNK_SIZE for p in pieces)
    overlaps = sum(1 for a, b in zip(pieces, pieces[1:]) if a[-30:] in b)
    assert overlaps >= len(pieces) // 2, "consecutive chunks should share overlapping text"
    assert CHUNK_OVERLAP == 120
    assert all(c["metadata"]["category"] == "renal_dosing" for c in chunks)


def test_gemini_embeddings_backend_and_render_onnx(monkeypatch, tmp_path):
    import langchain_google_genai
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
    from backend.rag_store import ClinicalKnowledgeBase, LocalMiniLMEmbeddings

    class FakeGeminiEmb:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def embed_documents(self, texts, **kwargs):
            return [[float(i + 1)] * 384 for i, _ in enumerate(texts)]

    monkeypatch.setattr(langchain_google_genai, "GoogleGenerativeAIEmbeddings", FakeGeminiEmb)
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")

    # On Render, auto picks ONNX (avoids PyTorch and Gemini Free-Tier 100/min quota during build) and caches under DATA_DIR
    orig_download_path = ONNXMiniLM_L6_V2.DOWNLOAD_PATH
    try:
        monkeypatch.setenv("EMBEDDING_BACKEND", "auto")
        onnx_emb = LocalMiniLMEmbeddings()
        assert onnx_emb.backend == "onnx-minilm-l6-v2 (chromadb)"
        assert "onnx_cache" in str(ONNXMiniLM_L6_V2.DOWNLOAD_PATH)
    finally:
        ONNXMiniLM_L6_V2.DOWNLOAD_PATH = orig_download_path

    # Explicit EMBEDDING_BACKEND=gemini uses gemini-embedding-001
    monkeypatch.setenv("EMBEDDING_BACKEND", "gemini")
    emb = LocalMiniLMEmbeddings()
    assert emb.backend == "gemini (gemini-embedding-001)"
    assert emb.model_id == "gemini-embedding-001"
    vecs = emb.embed_documents(["warfarin", "metformin"])
    assert len(vecs) == 2 and len(vecs[0]) == 384
    assert abs(np.linalg.norm(vecs[0]) - 1.0) < 1e-4

    qvec = emb.embed_query("bleeding risk")
    assert len(qvec) == 384 and abs(np.linalg.norm(qvec) - 1.0) < 1e-4

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "sample.md").write_text("Title: Sample\nCategory: general\n\n## Note\nWarfarin bleeding risk.", encoding="utf-8")
    kb = ClinicalKnowledgeBase(persist_dir=tmp_path / "chroma", embeddings=emb)
    res = kb.ensure_index(docs)
    assert res is not None and res["embedding_model"] == "gemini-embedding-001" and kb.count() == 1
    assert kb.ensure_index(docs) is None
