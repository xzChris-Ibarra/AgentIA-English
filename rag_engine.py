"""Motor RAG ligero basado en FAISS y embeddings oficiales de Google Gemini.

Soporta:
1. Base de conocimientos institucional fija en `knowledge_base/` (.md, .txt, .pdf).
2. Documentos dinámicos subidos por el estudiante en su sesión (.pdf, .txt, .md),
   aislados en memoria por usuario para despliegues multi-alumno en Streamlit Cloud.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from pypdf import PdfReader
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
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


def decode_text_bytes(raw_bytes: bytes) -> str:
    """Decodifica texto plano o Markdown tolerando UTF-8 con BOM y codificaciones Windows."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="ignore")


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> str:
    """Extrae texto limpio desde bytes de archivos .pdf, .txt o .md."""
    if not raw_bytes:
        return ""

    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages_text: list[str] = []
        for page_num, page in enumerate(reader.pages, start=1):
            extracted = (page.extract_text() or "").strip()
            if extracted:
                pages_text.append(f"[Página {page_num}]\n{extracted}")
        return "\n\n".join(pages_text).strip()

    if suffix in {".txt", ".md"}:
        return decode_text_bytes(raw_bytes).strip()

    raise ValueError(f"Formato de archivo no soportado: {suffix}")


class RAGEngine:
    """Gestiona la carga documental, segmentación, indexación FAISS y búsqueda híbrida."""

    def __init__(
        self,
        api_key: str,
        kb_dir: Path = KNOWLEDGE_BASE_DIR,
        cache_dir: Path = FAISS_CACHE_DIR,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        http_options = types.HttpOptions(
            timeout=15000,
            retry_options=types.HttpRetryOptions(attempts=2, initial_delay=0.5, max_delay=1.5),
        )
        self.client = genai.Client(api_key=api_key, http_options=http_options)
        self.kb_dir = Path(kb_dir)
        self.cache_dir = Path(cache_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = PRIMARY_EMBEDDING_MODEL

        self.chunks: list[dict[str, Any]] = []
        self.index: faiss.IndexFlatIP | None = None

        self._initialize_index()

    def _load_documents(self) -> list[dict[str, str]]:
        """Lee todos los archivos .md, .txt y .pdf dentro de knowledge_base/."""
        if not self.kb_dir.exists():
            return []

        files = sorted(
            [
                path
                for path in self.kb_dir.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
            ],
            key=lambda p: p.name.lower(),
        )

        documents: list[dict[str, str]] = []
        for file_path in files:
            text = extract_text_from_bytes(file_path.name, file_path.read_bytes())
            if text:
                documents.append({"source": file_path.name, "content": text})
        return documents

    def _split_documents(
        self,
        documents: list[dict[str, str]],
        origin: str = "base",
    ) -> list[dict[str, Any]]:
        """Divide los documentos en fragmentos semánticos conservando archivo fuente y origen."""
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
                            "origin": origin,
                            "content": cleaned,
                        }
                    )
        return chunks

    def _compute_corpus_fingerprint(self, documents: list[dict[str, str]]) -> str:
        """Calcula un hash determinista del corpus base para validar caché en disco."""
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
        """Carga el índice FAISS persistido en disco si el corpus base no ha cambiado."""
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

            for chunk in loaded_chunks:
                chunk.setdefault("origin", "base")

            self.index = loaded_index
            self.chunks = loaded_chunks
            self.embedding_model = metadata.get("embedding_model", PRIMARY_EMBEDDING_MODEL)
            return True
        except Exception:
            return False

    def _save_index_to_cache(self, fingerprint: str) -> None:
        """Guarda el índice FAISS base y sus metadatos en disco (tolerante a solo lectura)."""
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
            pass

    def _initialize_index(self) -> None:
        """Crea o carga el índice vectorial FAISS a partir de knowledge_base/."""
        documents = self._load_documents()
        if not documents:
            return

        fingerprint = self._compute_corpus_fingerprint(documents)
        if self._try_load_cached_index(fingerprint):
            return

        self.chunks = self._split_documents(documents, origin="base")
        if not self.chunks:
            return

        texts = [chunk["content"] for chunk in self.chunks]
        vectors = self._embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

        dimension = vectors.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)
        self.index = index

        self._save_index_to_cache(fingerprint)

    def build_uploaded_doc_entry(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        """Procesa e indexa en memoria un archivo (.pdf/.txt/.md) subido por el estudiante."""
        text = extract_text_from_bytes(filename, raw_bytes)
        if not text:
            return {
                "name": filename,
                "chunks": [],
                "vectors": None,
                "warning": (
                    f"El archivo '{filename}' no contiene texto seleccionable "
                    "(podría estar vacío o ser un PDF escaneado como imagen)."
                ),
            }

        chunks = self._split_documents([{"source": filename, "content": text}], origin="user")
        if not chunks:
            return {
                "name": filename,
                "chunks": [],
                "vectors": None,
                "warning": f"No se pudieron extraer fragmentos útiles de '{filename}'.",
            }

        vectors = self._embed_texts(
            [chunk["content"] for chunk in chunks],
            task_type="RETRIEVAL_DOCUMENT",
        )
        return {
            "name": filename,
            "chunks": chunks,
            "vectors": vectors,
            "warning": None,
        }

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K_DEFAULT,
        extra_doc_entries: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Recupera fragmentos relevantes combinando la base UPBC y los archivos subidos."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        valid_user_entries = [
            entry
            for entry in (extra_doc_entries or [])
            if entry.get("vectors") is not None and entry.get("chunks")
        ]

        has_base = self.index is not None and self.index.ntotal > 0
        if not has_base and not valid_user_entries:
            return []

        query_vector = self._embed_texts([cleaned_query], task_type="RETRIEVAL_QUERY")

        base_results: list[dict[str, Any]] = []
        if has_base and self.index is not None:
            k_base = min(top_k, self.index.ntotal)
            scores, indices = self.index.search(query_vector, k_base)
            for score, idx in zip(scores[0], indices[0]):
                if 0 <= idx < len(self.chunks):
                    chunk = self.chunks[idx]
                    base_results.append(
                        {
                            "source": chunk["source"],
                            "chunk_id": chunk["chunk_id"],
                            "origin": chunk.get("origin", "base"),
                            "score": round(float(score), 4),
                            "content": chunk["content"],
                        }
                    )

        if not valid_user_entries:
            return base_results

        # Índice FAISS temporal en RAM con los archivos de clase de la sesión actual
        user_chunks: list[dict[str, Any]] = []
        vector_blocks: list[np.ndarray] = []
        for entry in valid_user_entries:
            user_chunks.extend(entry["chunks"])
            vector_blocks.append(entry["vectors"])

        user_matrix = np.vstack(vector_blocks).astype(np.float32)
        user_index = faiss.IndexFlatIP(user_matrix.shape[1])
        user_index.add(user_matrix)

        k_user = min(top_k, user_index.ntotal)
        u_scores, u_indices = user_index.search(query_vector, k_user)

        user_results: list[dict[str, Any]] = []
        for score, idx in zip(u_scores[0], u_indices[0]):
            if 0 <= idx < len(user_chunks):
                chunk = user_chunks[idx]
                user_results.append(
                    {
                        "source": chunk["source"],
                        "chunk_id": chunk["chunk_id"],
                        "origin": "user",
                        "score": round(float(score), 4),
                        "content": chunk["content"],
                    }
                )

        # Combina garantizando visibilidad tanto del material de clase subido como de la base UPBC
        combined = [*user_results[:top_k], *base_results[:2]]
        combined.sort(key=lambda item: item["score"], reverse=True)
        return combined


@st.cache_resource(show_spinner="Preparando motor RAG institucional en FAISS...")
def load_rag_engine(api_key: str) -> RAGEngine:
    """Instancia y cachea el motor RAG base evitando reindexar en cada mensaje."""
    api_key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]
    _ = api_key_hash
    return RAGEngine(api_key=api_key)
