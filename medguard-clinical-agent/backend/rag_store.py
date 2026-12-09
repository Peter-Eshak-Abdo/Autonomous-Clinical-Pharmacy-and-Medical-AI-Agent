"""Persistent ChromaDB knowledge base with local all-MiniLM-L6-v2 embeddings.

- Paragraph-aware recursive chunking (chunk_size=600, chunk_overlap=120), split per markdown section.
- Cosine distance index; similarity = 1 - distance; strict score threshold.
- Metadata filtering (drug_name, drug_class, category) and SourceAttribution objects.
"""
from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

from backend.config import ROOT, settings

log = logging.getLogger("medguard.rag")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 384
CHUNK_SIZE = 600
CHUNK_OVERLAP = 120


class SourceAttribution(BaseModel):
    chunk_id: str
    source: str
    title: str
    drug_name: str = ""
    drug_class: str = ""
    category: str = ""
    section: str = ""
    similarity: float
    snippet: str
    text: str


def _is_render() -> bool:
    return os.getenv("RENDER", "").lower() in ("1", "true", "yes") or bool(os.getenv("RENDER_SERVICE_ID"))


def _hf_reachable(timeout: float = 3.0) -> bool:
    import httpx

    try:
        httpx.head("https://huggingface.co", timeout=timeout)
        return True
    except Exception:  # noqa: BLE001
        return False


class LocalMiniLMEmbeddings(Embeddings):
    """all-MiniLM-L6-v2 (384-d, L2-normalised) local or Gemini API embeddings.

    Backend order (EMBEDDING_BACKEND=auto):
    - On Render: Chroma's ONNX MiniLM cached under DATA_DIR (avoids PyTorch bloat and Gemini Free-Tier 100/min quota).
    - Elsewhere: sentence-transformers (local Hugging Face weights), falling back to Chroma's ONNX MiniLM.
    Set EMBEDDING_BACKEND=gemini explicitly to use Gemini API (`gemini-embedding-001`, 384-d).
    """

    def __init__(self, backend: str | None = None):
        self.backend_requested = (backend or os.getenv("EMBEDDING_BACKEND", "auto")).lower()
        self._st = None
        self._onnx = None
        self._gemini = None
        self.model_id = EMBEDDING_MODEL
        self.backend = self._load()

    def _load(self) -> str:
        if self.backend_requested == "gemini":
            key = os.getenv("GOOGLE_API_KEY")
            if not key:
                raise RuntimeError("GOOGLE_API_KEY is not set; required for EMBEDDING_BACKEND=gemini.")
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            g_model = os.getenv("GEMINI_EMBEDDING_MODEL", GEMINI_EMBEDDING_MODEL)
            self._gemini = GoogleGenerativeAIEmbeddings(
                model=g_model,
                google_api_key=key,
                output_dimensionality=EMBEDDING_DIM,
            )
            self.model_id = g_model
            return f"gemini ({g_model})"
        on_render = _is_render()
        if self.backend_requested == "sentence-transformers" or (self.backend_requested == "auto" and not on_render):
            try:
                from huggingface_hub import try_to_load_from_cache

                cached = try_to_load_from_cache(EMBEDDING_MODEL, "config.json")
                if isinstance(cached, str) or self.backend_requested == "sentence-transformers" or _hf_reachable():
                    from sentence_transformers import SentenceTransformer

                    self._st = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
                    return "sentence-transformers"
            except Exception as exc:  # noqa: BLE001
                if self.backend_requested == "sentence-transformers":
                    raise
                log.warning("sentence-transformers unavailable (%s); falling back to ONNX MiniLM", exc)
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        if on_render:
            # Persist ONNX model under DATA_DIR so Render Build caches it for Runtime (Path.home()/.cache is wiped).
            from backend.config import DATA_DIR

            os.environ.setdefault("OMP_NUM_THREADS", "1")
            ONNXMiniLM_L6_V2.DOWNLOAD_PATH = DATA_DIR / "onnx_cache" / "all-MiniLM-L6-v2"
        self._onnx = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
        return "onnx-minilm-l6-v2 (chromadb)"

    def _encode(self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        if not texts:
            return []
        if self._gemini is not None:
            out: list[list[float]] = []
            for i in range(0, len(texts), 64):
                batch = texts[i:i + 64]
                vecs = None
                for attempt in range(5):
                    try:
                        vecs = self._gemini.embed_documents(
                            batch,
                            task_type=task_type,
                            output_dimensionality=EMBEDDING_DIM,
                        )
                        break
                    except Exception as exc:  # noqa: BLE001
                        if attempt == 4:
                            raise
                        m = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)", str(exc))
                        wait = int(m.group(1)) + 1 if m else min(2 ** (attempt + 1), 16)
                        log.warning("Gemini embedding batch failed (%s); retrying in %ds", exc, wait)
                        time.sleep(wait)
                arr = np.asarray(vecs, dtype=np.float32)
                arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
                out.extend(arr.tolist())
            return out
        if self._st is not None:
            vecs = self._st.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vecs, dtype=np.float32).tolist()
        out: list[list[float]] = []
        for i in range(0, len(texts), 64):
            arr = np.asarray(self._onnx(texts[i:i + 64]), dtype=np.float32)
            arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
            out.extend(arr.tolist())
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(list(texts), task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], task_type="RETRIEVAL_QUERY")[0]


# --------------------------------------------------------------------------- document parsing / chunking
_HEADER_RE = re.compile(r"^([A-Za-z][A-Za-z ]+):\s*(.+)$")


def parse_markdown_document(path: Path) -> dict[str, Any]:
    """Parse header lines ("Title: ...") and split the body into (section, text) pairs on '## ' headings."""
    lines = path.read_text(encoding="utf-8").splitlines()
    meta: dict[str, str] = {}
    i = 0
    while i < len(lines) and lines[i].strip() and not lines[i].startswith("#"):
        m = _HEADER_RE.match(lines[i].strip())
        if m:
            meta[m.group(1).strip().lower().replace(" ", "_")] = m.group(2).strip()
        i += 1
    sections: list[tuple[str, str]] = []
    current, buf = "Overview", []
    for line in lines[i:]:
        if line.startswith("## "):
            if "".join(buf).strip():
                sections.append((current, "\n".join(buf).strip()))
            current, buf = line[3:].strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((current, "\n".join(buf).strip()))
    return {"meta": meta, "sections": sections}


def make_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, length_function=len,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60] or "x"


def chunk_markdown_document(path: Path, base_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return chunk dicts {id, text, metadata} for one markdown knowledge document."""
    doc = parse_markdown_document(path)
    meta = doc["meta"]
    title = meta.get("title", path.stem.replace("_", " ").title())
    rel = str(path.relative_to(base_dir)) if base_dir else path.name
    rel = rel.replace("\\", "/")
    splitter = make_splitter()
    chunks = []
    for section, body in doc["sections"]:
        if section.lower() == "references":
            continue
        for n, piece in enumerate(splitter.split_text(body)):
            chunks.append({
                "id": f"{_slug(rel)}::{_slug(section)}::{n}",
                "text": f"[{title} — {section}] {piece}",
                "metadata": {
                    "source": rel, "title": title, "drug_name": meta.get("drug_name", "").lower(),
                    "drug_class": meta.get("drug_class", ""), "category": meta.get("category", "general"),
                    "section": section, "chunk_index": n, "char_len": len(piece),
                    "url": meta.get("source", ""),
                },
            })
    return chunks


# --------------------------------------------------------------------------- knowledge base
class ClinicalKnowledgeBase:
    def __init__(self, persist_dir: Path | str | None = None, collection_name: str | None = None,
                 embeddings: LocalMiniLMEmbeddings | None = None):
        import chromadb

        self.persist_dir = Path(persist_dir or settings.chroma_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or settings.chroma_collection
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._embeddings = embeddings
        self.collection = self._client.get_or_create_collection(
            self.collection_name,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding_model": EMBEDDING_MODEL, "dimension": EMBEDDING_DIM},
            embedding_function=None,
        )

    @property
    def embeddings(self) -> LocalMiniLMEmbeddings:
        if self._embeddings is None:
            self._embeddings = LocalMiniLMEmbeddings()
        return self._embeddings

    def reset(self) -> None:
        self._client.delete_collection(self.collection_name)
        model_id = self._embeddings.model_id if self._embeddings else EMBEDDING_MODEL
        self.collection = self._client.get_or_create_collection(
            self.collection_name, configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding_model": model_id, "dimension": EMBEDDING_DIM}, embedding_function=None,
        )

    def build_index(self, docs_dir: Path | str | None = None, reset: bool = False) -> dict[str, Any]:
        docs_dir = Path(docs_dir or ROOT / "data" / "clinical_docs")
        model_id = self.embeddings.model_id
        if reset:
            self.reset()
        else:
            self.collection.modify(metadata={"embedding_model": model_id, "dimension": EMBEDDING_DIM})
        files = sorted(docs_dir.rglob("*.md"))
        all_chunks: list[dict[str, Any]] = []
        for f in files:
            all_chunks.extend(chunk_markdown_document(f, docs_dir))
        for i in range(0, len(all_chunks), 128):
            batch = all_chunks[i:i + 128]
            self.collection.upsert(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[c["metadata"] for c in batch],
                embeddings=self.embeddings.embed_documents([c["text"] for c in batch]),
            )
        return {"documents": len(files), "chunks": len(all_chunks), "embedding_backend": self.embeddings.backend,
                "embedding_model": model_id}

    def needs_reindex(self) -> bool:
        active_model = self.embeddings.model_id
        stored_model = (self.collection.metadata or {}).get("embedding_model")
        return self.count() == 0 or stored_model != active_model

    def ensure_index(self, docs_dir: Path | str | None = None) -> dict[str, Any] | None:
        """Build or rebuild the Chroma index if empty or indexed with a different embedding model."""
        if self.needs_reindex():
            active_model = self.embeddings.model_id
            stored_model = (self.collection.metadata or {}).get("embedding_model")
            log.info("Rebuilding ChromaDB index for embedding model %s (stored=%s, count=%d)",
                     active_model, stored_model, self.count())
            return self.build_index(docs_dir, reset=True)
        return None

    def count(self) -> int:
        return self.collection.count()

    def search(self, query: str, k: int | None = None, threshold: float | None = None,
               drug_name: str | None = None, category: str | None = None, drug_class: str | None = None) -> list[SourceAttribution]:
        """Semantic search; returns only chunks with cosine similarity >= threshold, best first."""
        if not query or not query.strip() or self.count() == 0:
            return []
        k = k or settings.rag_top_k
        threshold = settings.rag_score_threshold if threshold is None else threshold
        filters = [{"drug_name": drug_name.lower()}] if drug_name else []
        if category:
            filters.append({"category": category})
        if drug_class:
            filters.append({"drug_class": drug_class})
        where = None if not filters else (filters[0] if len(filters) == 1 else {"$and": filters})
        res = self.collection.query(
            query_embeddings=[self.embeddings.embed_query(query)], n_results=min(k, self.count()),
            where=where, include=["documents", "metadatas", "distances"],
        )
        out: list[SourceAttribution] = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            sim = round(1.0 - float(dist), 3)
            if sim < threshold:
                continue
            out.append(SourceAttribution(
                chunk_id=cid, source=meta.get("source", ""), title=meta.get("title", ""),
                drug_name=meta.get("drug_name", ""), drug_class=meta.get("drug_class", ""),
                category=meta.get("category", ""), section=meta.get("section", ""), similarity=sim,
                snippet=re.sub(r"^\[[^\]]*\]\s*", "", doc)[:400], text=doc,
            ))
        return out

    def stats(self) -> dict[str, Any]:
        data = self.collection.get(include=["metadatas"])
        metas: Iterable[dict] = data.get("metadatas") or []
        cats: dict[str, int] = {}
        sources: set[str] = set()
        drugs: set[str] = set()
        for m in metas:
            cats[m.get("category", "")] = cats.get(m.get("category", ""), 0) + 1
            sources.add(m.get("source", ""))
            if m.get("drug_name"):
                drugs.add(m["drug_name"])
        active_model = self._embeddings.model_id if self._embeddings else (self.collection.metadata or {}).get("embedding_model", EMBEDDING_MODEL)
        return {
            "collection": self.collection_name, "chunks": self.count(), "documents": len(sources),
            "categories": dict(sorted(cats.items(), key=lambda x: -x[1])), "drugs_indexed": sorted(drugs),
            "embedding_model": active_model, "embedding_backend": self._embeddings.backend if self._embeddings else "not loaded",
            "dimension": EMBEDDING_DIM, "distance": "cosine", "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
            "default_threshold": settings.rag_score_threshold, "persist_dir": str(self.persist_dir),
        }
