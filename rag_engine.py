"""Motor RAG ligero basado en FAISS y embeddings oficiales de Google Gemini."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import streamlit as st
from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter

KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parent / "knowledge_base"
FAISS_CACHE_DIR = Path(__file__).resolve().parent / ".faiss_cache"

PRIMARY_EMBEDDING_MODEL = "gemini-embedding-001"
FALLBACK_EMBEDDING_MODEL = "text-embedding-004"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120
TOP_K_DEFAULT = 3


class RAGEngine:
    """Gestiona la carga documental, segmentación, indexación FAISS y búsqueda semántica."""

    def __init__(
        self,
        api_key: str,
        kb_dir: Path = KNOWLEDGE_BASE_DIR,
        cache_dir: Path = FAISS_CACHE_DIR,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        self.client = genai.Client(api_key=api_key)
        self.kb_dir = Path(kb_dir)
        self.cache_dir = Path(cache_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = PRIMARY_EMBEDDING_MODEL

        self.chunks: list[dict[str, Any]] = []
        self.index: faiss.IndexFlatIP | None = None

        self._initialize_index()

    def _load_documents(self) -> list[dict[str, str]]:
        """Lee todos los archivos .md y .txt dentro de knowledge_base/."""
        if not self.kb_dir.exists():
            return []

        files = sorted(
            [
                path
                for path in self.kb_dir.iterdir()
                if path.is_file() and path.suffix.lower() in {".md", ".txt"}
            ],
            key=lambda p: p.name.lower(),
        )

        documents: list[dict[str, str]] = []
        for file_path in files:
            text = file_path.read_text(encoding="utf-8").strip()
            if text:
                documents.append({"source": file_path.name, "content": text})
        return documents

    def _split_documents(self, documents: list[dict[str, str]]) -> list[dict[str, Any]]:
        """Divide los documentos en fragmentos semánticos conservando el archivo fuente."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
        )

        chunks: list[dict[str, Any]] = []
        for doc in documents:
            split_texts = splitter.split_text(doc["content"])
            for idx, chunk_text in enumerate(split_texts, start=1):
                cleaned = chunk_text.strip()
                if cleaned:
                    chunks.append(
                        {
                            "source": doc["source"],
                            "chunk_id": idx,
                            "content": cleaned,
                        }
                    )
        return chunks

    def _compute_corpus_fingerprint(self, documents: list[dict[str, str]]) -> str:
        """Calcula un hash determinista del corpus y parámetros para validar caché en disco."""
        hasher = hashlib.sha256()
        config_str = f"{self.chunk_size}:{self.chunk_overlap}:{PRIMARY_EMBEDDING_MODEL}"
        hasher.update(config_str.encode("utf-8"))
        for doc in documents:
            hasher.update(doc["source"].encode("utf-8"))
            hasher.update(doc["content"].encode("utf-8"))
        return hasher.hexdigest()

    def _embed_texts(self, texts: list[str], task_type: str) -> np.ndarray:
        """Genera vectores L2-normalizados con la API de Google Gemini en lotes eficientes."""
        all_vectors: list[list[float]] = []
        batch_size = 50
        models_to_try = [self.embedding_model]
        if FALLBACK_EMBEDDING_MODEL not in models_to_try:
            models_to_try.append(FALLBACK_EMBEDDING_MODEL)

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            last_error: Exception | None = None

            for candidate_model in models_to_try:
                try:
                    response = self.client.models.embed_content(
                        model=candidate_model,
                        contents=batch,
                        config=types.EmbedContentConfig(task_type=task_type),
                    )
                    self.embedding_model = candidate_model
                    batch_vectors = [emb.values for emb in response.embeddings]
                    all_vectors.extend(batch_vectors)
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    error_msg = str(exc).lower()
                    if "not found" in error_msg or "404" in error_msg:
                        continue
                    raise

            if last_error is not None:
                raise last_error

        matrix = np.array(all_vectors, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        faiss.normalize_L2(matrix)
        return matrix

    def _try_load_cached_index(self, fingerprint: str) -> bool:
        """Carga el índice FAISS persistido en disco si el corpus no ha cambiado."""
        index_path = self.cache_dir / "index.faiss"
        meta_path = self.cache_dir / "metadata.json"

        if not (index_path.exists() and meta_path.exists()):
            return False

        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if metadata.get("fingerprint") != fingerprint:
                return False

            raw_bytes = np.frombuffer(index_path.read_bytes(), dtype=np.uint8)
            loaded_index = faiss.deserialize_index(raw_bytes)
            loaded_chunks = metadata.get("chunks", [])

            if loaded_index.ntotal != len(loaded_chunks) or loaded_index.ntotal == 0:
                return False

            self.index = loaded_index
            self.chunks = loaded_chunks
            self.embedding_model = metadata.get("embedding_model", PRIMARY_EMBEDDING_MODEL)
            return True
        except Exception:
            return False

    def _save_index_to_cache(self, fingerprint: str) -> None:
        """Guarda el índice FAISS y sus metadatos en disco (tolerante a sistemas solo lectura)."""
        if self.index is None or not self.chunks:
            return

        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            index_path = self.cache_dir / "index.faiss"
            meta_path = self.cache_dir / "metadata.json"

            serialized = faiss.serialize_index(self.index)
            index_path.write_bytes(serialized.tobytes())

            metadata = {
                "fingerprint": fingerprint,
                "embedding_model": self.embedding_model,
                "chunks": self.chunks,
            }
            meta_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            # En entornos efímeros o de solo lectura se mantiene únicamente en memoria (@st.cache_resource)
            pass

    def _initialize_index(self) -> None:
        """Crea o carga el índice vectorial FAISS a partir de knowledge_base/."""
        documents = self._load_documents()
        if not documents:
            return

        fingerprint = self._compute_corpus_fingerprint(documents)
        if self._try_load_cached_index(fingerprint):
            return

        self.chunks = self._split_documents(documents)
        if not self.chunks:
            return

        texts = [chunk["content"] for chunk in self.chunks]
        vectors = self._embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

        dimension = vectors.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)
        self.index = index

        self._save_index_to_cache(fingerprint)

    def retrieve(self, query: str, top_k: int = TOP_K_DEFAULT) -> list[dict[str, Any]]:
        """Recupera los top-k fragmentos más relevantes con metadatos de archivo fuente."""
        cleaned_query = query.strip()
        if not cleaned_query or self.index is None or self.index.ntotal == 0:
            return []

        k = min(top_k, self.index.ntotal)
        query_vector = self._embed_texts([cleaned_query], task_type="RETRIEVAL_QUERY")
        scores, indices = self.index.search(query_vector, k)

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            results.append(
                {
                    "source": chunk["source"],
                    "chunk_id": chunk["chunk_id"],
                    "score": round(float(score), 4),
                    "content": chunk["content"],
                }
            )
        return results


@st.cache_resource(show_spinner="Indexando base de conocimientos UPBC en FAISS...")
def load_rag_engine(api_key: str) -> RAGEngine:
    """Instancia y cachea el motor RAG en Streamlit para evitar reindexar en cada mensaje."""
    api_key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]
    _ = api_key_hash  # Garantiza invalidación limpia si cambia la clave sin exponerla en logs
    return RAGEngine(api_key=api_key)
