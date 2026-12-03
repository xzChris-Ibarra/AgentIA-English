"""Motor de voz (Speaking & Listening) para UPBC English Tutor.

- Entrada de voz (STT): Transcripción fiel bilingüe con modelos ligeros de Gemini
  (cuota independiente del modelo principal) para alimentar RAG y corrección.
- Salida de voz (TTS): Extracción quirúrgica únicamente de las oraciones en inglés
  y síntesis gratuita bajo demanda con Microsoft Edge Neural TTS (respaldo gTTS),
  consumiendo 0 llamadas de la cuota de Gemini API.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import io
import re
from typing import Any

import edge_tts
from google import genai
from google.genai import types
from gtts import gTTS

# Modelos ligeros verificados (< 1 s de latencia) para transcripción rápida de voz
STT_CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
]

EDGE_TTS_VOICE_EN = "en-US-AriaNeural"

STT_PROMPT = (
    "Transcribe exactamente lo que dice el hablante en este audio (puede hablar en inglés, "
    "en español o mezclar ambos idiomas). IMPORTANTE: Si el hablante comete errores "
    "gramaticales en inglés, consérvalos tal cual los dijo sin corregirlos, porque el texto "
    "se usará para darle retroalimentación gramatical. Devuelve ÚNICAMENTE el texto "
    "transcrito, sin comillas ni comentarios. Si no se escucha voz humana inteligible, "
    "responde exactamente: [SIN_VOZ]"
)

# Vocabulario auxiliar para distinguir oraciones en inglés de explicaciones en español
_SPANISH_STOPWORDS = {
    "hola", "excelente", "perfecta", "perfecto", "frase", "oracion", "correcta",
    "correcto", "muy", "pero", "porque", "para", "como", "cuando", "donde",
    "este", "esta", "estos", "estas", "tiene", "tienen", "hacer", "estudio",
    "estudia", "hermano", "hermana", "traduccion", "significa", "ejemplo",
    "cambio", "regla", "verbo", "espanol", "ingles", "usamos", "usar", "decir",
    "decimos", "siempre", "nunca", "recuerda", "corrige", "completa", "traduce",
    "estructura", "bloque", "paso", "ideas", "conectores", "borrador", "tarea",
    "política", "universidad", "coordinacion", "idiomas", "nivel", "niveles",
    "que", "del", "los", "las", "una", "uno", "con", "por", "sin", "sobre",
    "entre", "hasta", "desde", "todo", "toda", "todos", "todas", "otro", "otra",
}

_ENGLISH_MARKERS = {
    "i", "you", "he", "she", "it", "we", "they", "am", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "don't",
    "doesn't", "didn't", "haven't", "hasn't", "isn't", "aren't", "wasn't", "weren't",
    "won't", "can't", "couldn't", "shouldn't", "wouldn't", "i'm", "you're", "he's",
    "she's", "it's", "we're", "they're", "i've", "i'll", "i'd", "the", "a", "an",
    "to", "in", "on", "at", "for", "of", "with", "from", "by", "about", "into",
    "since", "yesterday", "today", "tomorrow", "my", "your", "his", "her", "our",
    "their", "this", "that", "these", "those", "and", "but", "or", "so", "because",
    "when", "while", "if", "although", "however", "therefore", "moreover", "furthermore",
    "currently", "actually", "usually", "always", "never", "often", "already", "yet",
    "study", "studies", "studied", "studying", "work", "works", "worked", "working",
    "go", "goes", "went", "going", "attend", "attended", "major", "engineering",
    "years", "old", "class", "classes", "english", "university", "morning", "night",
}

_SPANISH_CHARS_RE = re.compile(r"[áéíóúÁÉÍÓÚñÑüÜ¿¡]")


def detect_audio_mime_type(audio_bytes: bytes, declared_mime: str = "audio/wav") -> str:
    """Normaliza el MIME type inspeccionando la cabecera binaria del audio grabado."""
    if audio_bytes.startswith(b"RIFF") and b"WAVE" in audio_bytes[:16]:
        return "audio/wav"
    if audio_bytes.startswith(b"\x1aE\xdf\xa3"):
        return "audio/webm"
    if audio_bytes.startswith(b"OggS"):
        return "audio/ogg"
    if audio_bytes.startswith(b"ID3") or audio_bytes[:2] in {b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"}:
        return "audio/mp3"

    base_mime = (declared_mime or "audio/wav").split(";")[0].strip().lower()
    if base_mime in {"audio/x-wav", "audio/wave"}:
        return "audio/wav"
    if base_mime.startswith("audio/"):
        return base_mime
    return "audio/wav"


def transcribe_audio_bytes(
    client: genai.Client,
    audio_bytes: bytes,
    mime_type: str = "audio/wav",
) -> str:
    """Transcribe el audio grabado por el estudiante conservando sus estructuras originales."""
    if not audio_bytes:
        return ""

    clean_mime = detect_audio_mime_type(audio_bytes, mime_type)
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_bytes(data=audio_bytes, mime_type=clean_mime),
                types.Part.from_text(text=STT_PROMPT),
            ],
        )
    ]

    last_error: Exception | None = None
    for model_name in STT_CANDIDATE_MODELS:
        try:
            cfg_kwargs: dict[str, Any] = {
                "temperature": 0.0,
                "max_output_tokens": 220,
            }
            if "lite" not in model_name.lower():
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            transcript = (response.text or "").strip()
            if transcript == "[SIN_VOZ]":
                return ""
            return transcript
        except Exception as exc:
            last_error = exc
            err_lower = str(exc).lower()
            retriable = ("503", "504", "deadline", "timeout", "unavailable", "429", "404", "not found")
            if any(k in err_lower for k in retriable):
                continue
            raise

    if last_error is not None:
        raise last_error
    return ""


def _looks_spanish_segment(text: str) -> bool:
    """Detecta si un fragmento (ej. traducción entre paréntesis) está en español."""
    if _SPANISH_CHARS_RE.search(text):
        return True
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words:
        return False
    es_hits = sum(1 for w in words if w in _SPANISH_STOPWORDS)
    en_hits = sum(1 for w in words if w in _ENGLISH_MARKERS)
    return es_hits > en_hits


def _strip_spanish_translations(line: str) -> str:
    """Elimina traducciones breves entre paréntesis, corchetes o tras guion largo."""
    def _replace_paren(match: re.Match[str]) -> str:
        inner = match.group(1)
        return "" if _looks_spanish_segment(inner) else match.group(0)

    cleaned = re.sub(r"\(([^)]*)\)", _replace_paren, line)
    cleaned = re.sub(r"\[([^\]]*)\]", _replace_paren, cleaned)

    # Si hay traducción después de ' — ' o ' - ' (ej. "She works here — Ella trabaja aquí")
    for sep in (" — ", " – ", " - "):
        if sep in cleaned:
            left, right = cleaned.split(sep, 1)
            if _looks_spanish_segment(right) and not _looks_spanish_segment(left):
                cleaned = left
                break

    return cleaned


def _clean_markdown_inline(text: str) -> str:
    """Limpia marcas Markdown dejando texto limpio para síntesis de voz."""
    cleaned = re.sub(r"`([^`]*)`", r"\1", text)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"_([^_]+)_", r"\1", cleaned)
    cleaned = re.sub(r"^\s*(?:[-*•>]|\d+[.)])\s*", "", cleaned)
    cleaned = cleaned.strip().strip('"“”\'')
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _is_english_practice_sentence(sentence: str, min_words: int = 2) -> bool:
    """Verifica que una oración sea inglés genuino y no explicación administrativa en español."""
    if not sentence or _SPANISH_CHARS_RE.search(sentence):
        return False

    words = re.findall(r"[a-zA-Z']+", sentence.lower())
    if len(words) < min_words:
        return False

    es_hits = sum(1 for w in words if w in _SPANISH_STOPWORDS)
    if es_hits > 0:
        return False

    en_hits = sum(1 for w in words if w in _ENGLISH_MARKERS)
    return en_hits >= 1


def _extract_sentences_from_block(block_text: str, min_words: int = 2) -> list[str]:
    """Extrae oraciones limpias en inglés desde un bloque específico (ej. Bloque 1 o 3)."""
    phrases: list[str] = []
    for raw_line in block_text.splitlines():
        line = _strip_spanish_translations(raw_line)
        line = _clean_markdown_inline(line)
        if not line:
            continue

        # Si en la misma línea hay un prefacio en español seguido de dos puntos o comillas
        if ":" in line and _looks_spanish_segment(line.split(":", 1)[0]):
            line = _clean_markdown_inline(line.split(":", 1)[1])

        parts = re.split(r"(?<=[.!?])\s+", line)
        for part in parts:
            candidate = _clean_markdown_inline(part)
            if _is_english_practice_sentence(candidate, min_words=min_words):
                if candidate[-1] not in ".!?":
                    candidate += "."
                phrases.append(candidate)
    return phrases


def extract_english_phrases_for_tts(markdown_text: str, max_phrases: int = 4) -> list[str]:
    """Extrae únicamente las oraciones modelo en inglés para práctica de Listening.

    Prioriza:
    1. Modo 1: Bloque 1 ('Tu frase corregida') y Bloque 3 ('Ejemplo extra').
       Omite intencionalmente el Bloque 2 (explicación en español) y el Bloque 4
       ('Mini reto', que suele contener errores por corregir).
    2. Modo 2 / Consultas generales: Oraciones modelo en inglés entre comillas o
       resaltadas que tengan estructura gramatical completa.
    """
    if not markdown_text or not markdown_text.strip():
        return []

    extracted: list[str] = []

    # 1. Intento estructurado sobre Modo 1 (Bloque 1 y Bloque 3)
    block1_match = re.search(
        r"(?:1[.)]\s*)?\*{0,2}Tu frase corregida:?\*{0,2}\s*(.*?)(?=(?:\n\s*(?:2[.)]|\*{1,2}2[.)]|\*{1,2}Qu[eé] cambi[oó]))|\Z)",
        markdown_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    block3_match = re.search(
        r"(?:3[.)]\s*)?\*{0,2}Ejemplo extra:?\*{0,2}\s*(.*?)(?=(?:\n\s*(?:4[.)]|\*{1,2}4[.)]|\*{1,2}Mini reto))|\Z)",
        markdown_text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if block1_match or block3_match:
        if block1_match:
            extracted.extend(_extract_sentences_from_block(block1_match.group(1), min_words=2))
        if block3_match:
            extracted.extend(_extract_sentences_from_block(block3_match.group(1), min_words=2))

    # 2. Fallback para Modo 2 (Guardrail) o dudas abiertas con ejemplos en inglés
    if not extracted:
        # Primero busca oraciones entre comillas o cursivas/negritas (>= 3 palabras)
        quoted_candidates = re.findall(r'["“]([^"”\n]{8,180})["”]', markdown_text)
        styled_candidates = re.findall(r"\*{1,2}([^*\n]{8,180})\*{1,2}", markdown_text)

        for raw_cand in [*quoted_candidates, *styled_candidates]:
            cleaned = _clean_markdown_inline(_strip_spanish_translations(raw_cand))
            if _is_english_practice_sentence(cleaned, min_words=3):
                if cleaned[-1] not in ".!?":
                    cleaned += "."
                extracted.append(cleaned)

        # Si aún no hay, revisa líneas individuales completas en inglés
        if not extracted:
            extracted.extend(_extract_sentences_from_block(markdown_text, min_words=4))

    # Deduplicación preservando orden y límite máximo para evitar audios largos
    unique_phrases: list[str] = []
    seen: set[str] = set()
    for phrase in extracted:
        norm = phrase.lower()
        if norm not in seen:
            seen.add(norm)
            unique_phrases.append(phrase)
        if len(unique_phrases) >= max_phrases:
            break

    return unique_phrases


async def _synthesize_edge_tts_async(text: str, slow: bool) -> bytes:
    """Genera audio MP3 neuronal en inglés usando Microsoft Edge TTS."""
    rate = "-22%" if slow else "+0%"
    communicate = edge_tts.Communicate(text=text, voice=EDGE_TTS_VOICE_EN, rate=rate)
    buffer = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio" and chunk.get("data"):
            buffer.write(chunk["data"])
    data = buffer.getvalue()
    if not data:
        raise RuntimeError("Edge TTS no devolvió bytes de audio.")
    return data


def _run_coro_safely(coro: Any) -> bytes:
    """Ejecuta una corrutina de forma segura incluso si el hilo ya tiene un event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result(timeout=20)


def synthesize_english_speech(phrases: list[str], slow: bool = False) -> bytes:
    """Convierte las oraciones en inglés en audio MP3 natural sin usar cuota de Gemini."""
    clean_phrases = [p.strip() for p in phrases if p and p.strip()]
    if not clean_phrases:
        return b""

    # Pequeña pausa natural entre una oración de práctica y la siguiente
    joined_text = " ... ".join(clean_phrases)

    # 1. Primario: Voz neuronal natural (Microsoft Edge TTS - en-US-AriaNeural)
    try:
        return _run_coro_safely(_synthesize_edge_tts_async(joined_text, slow=slow))
    except Exception:
        pass

    # 2. Respaldo automático: Google Translate TTS (gTTS)
    mp3_fp = io.BytesIO()
    tts = gTTS(text=" ".join(clean_phrases), lang="en", slow=slow)
    tts.write_to_fp(mp3_fp)
    return mp3_fp.getvalue()
