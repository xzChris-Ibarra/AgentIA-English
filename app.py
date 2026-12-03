"""UPBC English Tutor — Agente de IA Generativa con RAG, Voz y Documentos de Clase."""

from __future__ import annotations

import hashlib
from typing import Any, Iterator

import streamlit as st
from google import genai
from google.genai import types

from prompts import (
    SUGGESTED_PROMPTS_BY_LEVEL,
    SYSTEM_PROMPT,
    build_rag_augmented_prompt,
)
from rag_engine import RAGEngine, TOP_K_DEFAULT, load_rag_engine
from voice_engine import (
    extract_english_phrases_for_tts,
    synthesize_english_speech,
    transcribe_audio_bytes,
)

# ============================================================================
# Parámetros del modelo y configuración explícita anti-alucinación
# ============================================================================
MODEL_NAME = "gemini-3.5-flash-lite"
FALLBACK_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
]
TEMPERATURE = 0.2
TOP_P = 0.85
MAX_OUTPUT_TOKENS = 800

WELCOME_MESSAGE = (
    "¡Hola! Soy **UPBC English Tutor**, tu asistente académico de inglés para la "
    "**Universidad Politécnica de Baja California (UPBC)**.\n\n"
    "Puedo ayudarte de cinco maneras:\n"
    "1. **Corregir tus frases o párrafos breves en inglés** con retroalimentación paso a paso y un mini reto.\n"
    "2. **Practicar Speaking & Listening:** Háblame con el **micrófono 🎙️ de la barra de chat** y escucha bajo demanda la pronunciación en inglés con **`🔊 Escuchar frases en inglés`**.\n"
    "3. **Estudiar con el material de tu clase:** Sube tu **temario o apuntes (`.pdf`, `.txt`, `.md`)** en la barra lateral izquierda para practicar sobre lo que viste hoy.\n"
    "4. **Orientarte en tus tareas de redacción** con ideas clave y conectores (respetando la integridad académica UPBC).\n"
    "5. **Resolver dudas sobre el programa de inglés de la UPBC** consultando la base institucional.\n\n"
    "*Configura tu API Key en el panel izquierdo, sube tus apuntes si lo deseas y escribe o graba tu mensaje para comenzar.*"
)


CUSTOM_CSS = """
<style>
    .upbc-header {
        background: linear-gradient(135deg, #3B1E54 0%, #4A235A 65%, #5B2C6F 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.6rem;
        border-radius: 12px;
        border-left: 6px solid #C59B27;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(59, 30, 84, 0.12);
    }
    .upbc-header h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #FFFFFF !important;
        letter-spacing: -0.01em;
    }
    .upbc-header p {
        margin: 0.35rem 0 0.75rem 0;
        font-size: 0.95rem;
        color: #EDE7F3;
    }
    .upbc-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .upbc-badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #FDFEFE;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .upbc-badge-gold {
        background: rgba(197, 155, 39, 0.25);
        border: 1px solid #D4AF37;
        color: #FFF8E1;
    }
    .rag-card {
        background-color: #FFFFFF;
        border: 1px solid #DED6E6;
        border-left: 4px solid #4A235A;
        border-radius: 8px;
        padding: 0.65rem 0.8rem;
        margin-bottom: 0.6rem;
        font-size: 0.83rem;
    }
    .rag-card-user {
        border-left: 4px solid #C59B27;
    }
    .rag-card-header {
        font-weight: 600;
        color: #3B1E54;
        margin-bottom: 0.25rem;
    }
    .rag-card-meta {
        color: #6B7280;
        font-size: 0.75rem;
        margin-bottom: 0.35rem;
    }
</style>
"""


# ============================================================================
# Gestión de API Key por usuario (BYOK) y cliente Gemini
# ============================================================================
def get_active_api_key() -> str | None:
    """Devuelve únicamente la API Key guardada por el estudiante en su sesión actual."""
    key = st.session_state.get("user_api_key", "").strip()
    return key or None


def mask_api_key(api_key: str) -> str:
    """Oculta la clave mostrando solo el prefijo y los últimos 4 caracteres."""
    if len(api_key) <= 8:
        return "••••••••"
    return f"{api_key[:4]}••••••••{api_key[-4:]}"


def validate_gemini_api_key(candidate_key: str) -> tuple[bool, str]:
    """Valida sin consumir cuota de generación que la API Key de Gemini sea auténtica."""
    cleaned = candidate_key.strip().strip('"').strip("'")
    if len(cleaned) < 20:
        return False, "La clave ingresada parece incompleta. Verifica haberla copiado entera."

    try:
        test_client = genai.Client(api_key=cleaned)
        test_client.models.get(model="models/gemini-embedding-001")
        return True, cleaned
    except Exception as exc:
        lower = str(exc).lower()
        if any(code in lower for code in ("api_key_invalid", "400", "401", "403", "invalid api key", "permission")):
            return False, "La API Key no es válida o no tiene permisos en Google AI Studio."
        # Ante hipos de red ajenos a credenciales, permite guardarla y validarla al consultar
        return True, cleaned


@st.cache_resource(show_spinner=False)
def get_genai_client(api_key: str) -> genai.Client:
    """Inicializa y reutiliza el cliente oficial de Google GenAI con timeout acotado."""
    http_options = types.HttpOptions(
        timeout=15000,
        retry_options=types.HttpRetryOptions(
            attempts=1,
            initial_delay=0.5,
            max_delay=1.5,
        ),
    )
    return genai.Client(api_key=api_key, http_options=http_options)


def init_session_state() -> None:
    """Inicializa la memoria conversacional y metadatos aislados por sesión de usuario."""
    if "user_api_key" not in st.session_state:
        st.session_state.user_api_key = ""
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": WELCOME_MESSAGE,
                "sources": [],
            }
        ]
    if "last_rag_sources" not in st.session_state:
        st.session_state.last_rag_sources = []
    if "english_level" not in st.session_state:
        st.session_state.english_level = "Básico (A1-A2)"
    if "uploaded_docs_cache" not in st.session_state:
        st.session_state.uploaded_docs_cache = {}


def sync_uploaded_documents(
    uploaded_files: list[Any] | None,
    rag_engine: RAGEngine | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Indexa archivos nuevos (.pdf/.txt/.md) una sola vez por sesión y devuelve los activos."""
    if not uploaded_files or rag_engine is None:
        return [], []

    cache: dict[str, dict[str, Any]] = st.session_state.uploaded_docs_cache
    active_entries: list[dict[str, Any]] = []
    warnings: list[str] = []
    active_hashes: set[str] = set()

    for up_file in uploaded_files:
        raw_bytes = up_file.getvalue()
        file_hash = hashlib.sha256(up_file.name.encode("utf-8") + b"::" + raw_bytes).hexdigest()
        active_hashes.add(file_hash)

        if file_hash not in cache:
            with st.spinner(f"📑 Indexando '{up_file.name}' en tu base de conocimientos..."):
                cache[file_hash] = rag_engine.build_uploaded_doc_entry(up_file.name, raw_bytes)

        entry = cache[file_hash]
        if entry.get("warning"):
            warnings.append(entry["warning"])
        elif entry.get("chunks"):
            active_entries.append(entry)

    # Limpia de memoria los archivos que el estudiante haya quitado del cargador
    stale_hashes = [h for h in cache if h not in active_hashes]
    for stale_h in stale_hashes:
        cache.pop(stale_h, None)

    return active_entries, warnings


def render_rag_sources(container: Any, sources: list[dict[str, Any]]) -> None:
    """Muestra los fragmentos recuperados por FAISS distinguiendo archivos propios y base UPBC."""
    with container.container():
        if not sources:
            st.caption(
                "Aún no se han consultado fragmentos en esta sesión. Envía una consulta "
                "para inspeccionar los fragmentos recuperados por FAISS."
            )
            return

        for rank, src in enumerate(sources, start=1):
            snippet = src["content"]
            if len(snippet) > 280:
                snippet = snippet[:280].rstrip() + "..."
            is_user_doc = src.get("origin") == "user"
            origin_tag = "📎 Tu archivo" if is_user_doc else "🏛️ Base UPBC"
            extra_cls = " rag-card-user" if is_user_doc else ""
            card_html = (
                f'<div class="rag-card{extra_cls}">'
                f'<div class="rag-card-header">#{rank} · {origin_tag}: {src["source"]}</div>'
                f'<div class="rag-card-meta">Chunk #{src["chunk_id"]} · Similitud coseno: {src["score"]:.3f}</div>'
                f"<div>{snippet}</div>"
                f"</div>"
            )
            st.markdown(card_html, unsafe_allow_html=True)


def build_conversation_contents(
    history: list[dict[str, Any]],
    augmented_user_prompt: str,
    user_audio_bytes: bytes | None = None,
    user_audio_mime: str = "audio/wav",
    max_history_messages: int = 10,
) -> list[types.Content]:
    """Construye el historial multi-turno compatible con la API de Gemini."""
    contents: list[types.Content] = []

    prior_messages = history[:-1]
    first_user_idx = next(
        (i for i, msg in enumerate(prior_messages) if msg["role"] == "user"),
        None,
    )

    if first_user_idx is not None:
        recent_turns = prior_messages[first_user_idx:][-max_history_messages:]
        for msg in recent_turns:
            sdk_role = "user" if msg["role"] == "user" else "model"
            contents.append(
                types.Content(
                    role=sdk_role,
                    parts=[types.Part.from_text(text=msg["content"])],
                )
            )

    current_parts: list[types.Part] = []
    if user_audio_bytes:
        clean_mime = (user_audio_mime or "audio/wav").split(";")[0].strip()
        current_parts.append(types.Part.from_bytes(data=user_audio_bytes, mime_type=clean_mime))
    current_parts.append(types.Part.from_text(text=augmented_user_prompt))

    contents.append(
        types.Content(
            role="user",
            parts=current_parts,
        )
    )
    return contents


def render_assistant_english_audio(
    message: dict[str, Any],
    msg_idx: int,
    slow_tts: bool,
) -> None:
    """Renderiza el botón bajo demanda y el reproductor únicamente para frases en inglés."""
    if msg_idx == 0:
        return

    if "english_phrases" not in message:
        message["english_phrases"] = extract_english_phrases_for_tts(message["content"])

    english_phrases: list[str] = message["english_phrases"]
    if not english_phrases:
        return

    has_matching_audio = bool(message.get("tts_audio")) and message.get("tts_slow") == slow_tts

    if not has_matching_audio:
        btn_label = (
            "🔊 Escuchar frases en inglés"
            if not message.get("tts_audio")
            else "🔊 Actualizar audio a velocidad seleccionada"
        )
        if st.button(btn_label, key=f"tts_btn_{msg_idx}"):
            with st.spinner("Generando pronunciación en inglés..."):
                try:
                    audio_bytes = synthesize_english_speech(english_phrases, slow=slow_tts)
                    if audio_bytes:
                        message["tts_audio"] = audio_bytes
                        message["tts_slow"] = slow_tts
                        st.session_state.autoplay_msg_idx = msg_idx
                        st.rerun()
                except Exception as exc:
                    st.warning(f"No fue posible sintetizar el audio en este momento: {exc}")
    else:
        should_autoplay = st.session_state.pop("autoplay_msg_idx", None) == msg_idx
        st.audio(message["tts_audio"], format="audio/mp3", autoplay=should_autoplay)
        phrases_preview = " · ".join(f'"{p}"' for p in english_phrases)
        speed_tag = "velocidad lenta" if slow_tts else "velocidad natural"
        st.caption(f"🎯 **Listening ({speed_tag}):** {phrases_preview}")


def _build_generation_config(model_name: str) -> types.GenerateContentConfig:
    """Construye la configuración anti-alucinación adaptada al modelo seleccionado."""
    kwargs: dict[str, Any] = {
        "system_instruction": SYSTEM_PROMPT,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
    }
    if "lite" not in model_name.lower():
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    return types.GenerateContentConfig(**kwargs)


def _is_retriable_model_error(exc: Exception) -> bool:
    """Determina si el fallo amerita conmutar automáticamente a un modelo de respaldo."""
    msg = str(exc).lower()
    retriable_markers = (
        "503",
        "504",
        "deadline",
        "timeout",
        "timed out",
        "unavailable",
        "high demand",
        "overloaded",
        "429",
        "resource_exhausted",
        "404",
        "not found",
    )
    return any(marker in msg for marker in retriable_markers)


def stream_gemini_response(
    client: genai.Client,
    contents: list[types.Content],
) -> Iterator[str]:
    """Genera la respuesta en streaming con failover automático ante errores 503/429."""
    candidate_models = [MODEL_NAME, *[m for m in FALLBACK_MODELS if m != MODEL_NAME]]
    last_error: Exception | None = None

    for candidate in candidate_models:
        emitted_any = False
        try:
            config = _build_generation_config(candidate)
            response_stream = client.models.generate_content_stream(
                model=candidate,
                contents=contents,
                config=config,
            )
            for chunk in response_stream:
                if chunk.text:
                    if not emitted_any:
                        st.session_state.active_model = candidate
                        emitted_any = True
                    yield chunk.text
            if emitted_any:
                return
        except Exception as exc:
            last_error = exc
            if not emitted_any and _is_retriable_model_error(exc):
                continue
            raise

    if last_error is not None:
        raise last_error


def format_api_error(exc: Exception) -> str:
    """Traduce errores comunes de la API gratuita de Gemini a mensajes claros."""
    raw = str(exc)
    lower = raw.lower()
    if "503" in lower or "unavailable" in lower or "high demand" in lower:
        return (
            "⏳ **Los servidores de Google Gemini presentan alta demanda temporal (503).** "
            "Se intentaron también los modelos de respaldo. Espera unos segundos y vuelve a intentar."
        )
    if "429" in lower or "resource_exhausted" in lower or "quota" in lower:
        return (
            "⚠️ **Límite temporal de cuota alcanzado en tu API Key gratuita de Gemini.** "
            "Espera unos segundos e intenta enviar tu mensaje nuevamente."
        )
    if "api_key_invalid" in lower or "403" in lower or "401" in lower or "invalid api key" in lower:
        return (
            "🔑 **Tu `GEMINI_API_KEY` no es válida o no tiene permisos.** "
            "Cámbiala desde el panel izquierdo."
        )
    return f"⚠️ **Ocurrió un error al comunicarse con Gemini:** `{raw}`"


# ============================================================================
# Ejecución principal de la aplicación
# ============================================================================
def main() -> None:
    st.set_page_config(
        page_title="UPBC English Tutor | Agente IA Generativa",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    init_session_state()
    api_key = get_active_api_key()

    client: genai.Client | None = None
    rag_engine: RAGEngine | None = None
    startup_error: str | None = None

    if api_key:
        try:
            client = get_genai_client(api_key)
            rag_engine = load_rag_engine(api_key)
        except Exception as exc:
            startup_error = format_api_error(exc)

    active_uploaded_entries: list[dict[str, Any]] = []

    # ---------------- Barra lateral izquierda (Sidebar) ----------------
    with st.sidebar:
        st.markdown("### 🏛️ Panel Académico UPBC")
        st.caption("Coordinación de Idiomas · Tutor IA Generativa")

        # 1. Configuración personal de API Key (BYOK por alumno)
        st.markdown("#### 🔑 1. Tu API Key de Gemini")
        if not api_key:
            with st.form("sidebar_api_key_form", clear_on_submit=False):
                raw_key_input = st.text_input(
                    "Ingresa tu GEMINI_API_KEY:",
                    type="password",
                    placeholder="AIzaSy...",
                    help="Tu clave se guarda únicamente en la memoria temporal de tu navegador.",
                )
                save_key_btn = st.form_submit_button(
                    "💾 Guardar API Key",
                    use_container_width=True,
                    type="primary",
                )
            st.caption(
                "¿No tienes una? Obtenla gratis en "
                "[Google AI Studio](https://aistudio.google.com/apikey)."
            )
            if save_key_btn:
                if not raw_key_input.strip():
                    st.error("Por favor escribe tu API Key antes de guardar.")
                else:
                    with st.spinner("Verificando API Key..."):
                        is_valid, result_or_msg = validate_gemini_api_key(raw_key_input)
                    if is_valid:
                        st.session_state.user_api_key = result_or_msg
                        st.rerun()
                    else:
                        st.error(f"❌ {result_or_msg}")
        else:
            st.success(f"✅ API Key activa (`{mask_api_key(api_key)}`)")
            if st.button("🔄 Cambiar / Cerrar API Key", use_container_width=True):
                st.session_state.user_api_key = ""
                st.session_state.uploaded_docs_cache = {}
                st.session_state.last_rag_sources = []
                st.rerun()

        st.divider()

        # 2. Carga de documentos de clase (.pdf, .txt, .md) para ampliar el RAG
        st.markdown("#### 📂 2. Material de tu Clase (RAG)")
        uploaded_files = st.file_uploader(
            "Sube tu temario o apuntes (.pdf, .txt, .md):",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            disabled=not bool(api_key),
            help=(
                "Los archivos subidos se indexan en FAISS durante tu sesión para que el "
                "agente responda tomando en cuenta lo visto en tu clase."
            ),
        )

        if api_key and rag_engine is not None and uploaded_files:
            try:
                active_uploaded_entries, upload_warnings = sync_uploaded_documents(
                    uploaded_files=uploaded_files,
                    rag_engine=rag_engine,
                )
                for warn_msg in upload_warnings:
                    st.warning(warn_msg)
                if active_uploaded_entries:
                    total_user_chunks = sum(len(e["chunks"]) for e in active_uploaded_entries)
                    st.caption(
                        f"✅ **{len(active_uploaded_entries)} archivo(s) activos** "
                        f"({total_user_chunks} fragmentos indexados en sesión)."
                    )
            except Exception as exc:
                st.error(format_api_error(exc))
        elif not api_key:
            st.caption("Guarda primero tu API Key arriba para habilitar la carga de archivos.")

        st.divider()

        # 3. Nivel MCER y opciones de voz
        st.markdown("#### 🎯 3. Nivel y Voz")
        selected_level = st.radio(
            "Nivel de inglés actual:",
            options=["Básico (A1-A2)", "Intermedio (B1-B2)"],
            key="english_level",
            help="Ajusta el vocabulario, los ejemplos y la dificultad de los mini retos.",
        )

        auto_tts = st.toggle(
            "🔊 Auto-reproducir frases en inglés",
            value=False,
            key="auto_tts_enabled",
            help=(
                "Desactivado por defecto: tú decides cuándo escuchar haciendo clic en "
                "'🔊 Escuchar frases en inglés' debajo de cada respuesta."
            ),
        )
        slow_tts = st.toggle(
            "🐢 Pronunciación lenta (Listening)",
            value=False,
            key="slow_tts_enabled",
            help="Reduce la velocidad al pronunciar las frases en inglés para facilitar su comprensión.",
        )

        st.divider()
        st.markdown("#### 💡 Prompts sugeridos")
        st.caption("Haz clic en un ejemplo para enviarlo directamente al chat:")

        for idx, item in enumerate(SUGGESTED_PROMPTS_BY_LEVEL[selected_level]):
            if st.button(
                item["label"],
                key=f"suggested_btn_{idx}",
                use_container_width=True,
                disabled=not bool(api_key),
            ):
                st.session_state.pending_prompt = item["prompt"]

        st.divider()
        if st.button("🗑️ Limpiar conversación", use_container_width=True):
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": WELCOME_MESSAGE,
                    "sources": [],
                }
            ]
            st.session_state.last_rag_sources = []
            st.rerun()

        with st.expander("📚 Fuentes RAG consultadas", expanded=False):
            rag_sidebar_placeholder = st.empty()
            render_rag_sources(rag_sidebar_placeholder, st.session_state.last_rag_sources)

        st.divider()
        st.caption(
            f"**Modelo:** `{MODEL_NAME}`  \n"
            f"**Parámetros:** `temp={TEMPERATURE}` · `top_p={TOP_P}` · `max_tokens={MAX_OUTPUT_TOKENS}`  \n"
            "**Vector Store:** `FAISS` (Base UPBC + Archivos de clase)"
        )

    # ---------------- Encabezado institucional (sin sangría Markdown para evitar bloques <pre>) ----------------
    badges_list = [
        f'<span class="upbc-badge upbc-badge-gold">Nivel activo: {selected_level}</span>',
    ]
    if active_uploaded_entries:
        badges_list.append(
            f'<span class="upbc-badge upbc-badge-gold">📎 {len(active_uploaded_entries)} archivo(s) de clase</span>'
        )
    badges_list.extend(
        [
            '<span class="upbc-badge">🎙️ Speaking &amp; Listening</span>',
            f'<span class="upbc-badge">Modelo: {MODEL_NAME}</span>',
            '<span class="upbc-badge">RAG: FAISS + PDF/TXT/MD</span>',
        ]
    )
    header_html = (
        '<div class="upbc-header">'
        "<h1>🎓 UPBC English Tutor</h1>"
        "<p>Universidad Politécnica de Baja California · Asistente Formativo de Gramática y Programa de Idiomas</p>"
        f'<div class="upbc-badges">{"".join(badges_list)}</div>'
        "</div>"
    )
    st.markdown(header_html, unsafe_allow_html=True)

    # Bloqueo cordial hasta que cada alumno ingrese su propia API Key en la barra lateral
    if not api_key:
        st.info(
            "👈 **Para comenzar:** Ingresa tu propia **`GEMINI_API_KEY`** en la sección "
            "**1. Tu API Key de Gemini** de la barra lateral izquierda y haz clic en **💾 Guardar API Key**. "
            "Una vez guardada, se activarán el chat, el micrófono y la carga de apuntes o temarios."
        )
        for message in st.session_state.messages:
            avatar = "🎓" if message["role"] == "assistant" else "🧑‍💻"
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])
        st.chat_input(
            "Guarda primero tu API Key en la barra lateral izquierda para chatear o usar el micrófono...",
            disabled=True,
            accept_audio=True,
        )
        st.stop()

    if startup_error or client is None or rag_engine is None:
        st.error(startup_error or "No fue posible inicializar el cliente de Gemini.")
        st.stop()

    # ---------------- Contenedor de mensajes (siempre arriba del grabador e input) ----------------
    chat_container = st.container()
    with chat_container:
        for msg_idx, message in enumerate(st.session_state.messages):
            avatar = "🎓" if message["role"] == "assistant" else "🧑‍💻"
            with st.chat_message(message["role"], avatar=avatar):
                if message.get("is_voice"):
                    st.caption("🎙️ Mensaje enviado por voz (Speaking)")
                st.markdown(message["content"])
                if message["role"] == "user" and message.get("user_audio"):
                    st.audio(message["user_audio"], format=message.get("user_audio_mime", "audio/wav"))
                if message["role"] == "assistant":
                    render_assistant_english_audio(message, msg_idx=msg_idx, slow_tts=slow_tts)

    # ---------------- Entrada del estudiante (voz directa, chat o botón sugerido) ----------------
    quick_voice_recording = st.audio_input(
        "🎙️ Practicar Speaking (graba tu voz y al presionar Detener se enviará automáticamente):",
        key="quick_voice_recorder",
    )
    chat_submission = st.chat_input(
        "Escribe aquí tu frase en inglés o tu duda sobre tus apuntes / programa UPBC...",
        accept_audio=True,
        audio_sample_rate=16000,
    )
    pending_prompt = st.session_state.pop("pending_prompt", None)

    user_prompt: str | None = None
    is_voice_message = False
    user_audio_bytes: bytes | None = None
    user_audio_mime = "audio/wav"

    # 1. Prioridad: Prompts sugeridos desde la barra lateral
    if pending_prompt:
        user_prompt = pending_prompt

    # 2. Entrada de texto o audio desde la barra de chat inferior
    elif chat_submission is not None:
        if isinstance(chat_submission, str):
            user_prompt = chat_submission.strip() or None
        else:
            typed_text = (chat_submission.text or "").strip()
            audio_file = chat_submission.audio
            if audio_file is not None:
                user_audio_bytes = audio_file.getvalue()
                user_audio_mime = audio_file.type or "audio/wav"
                with st.spinner("🎙️ Transcribiendo tu mensaje de voz..."):
                    try:
                        transcript = transcribe_audio_bytes(
                            client=client,
                            audio_bytes=user_audio_bytes,
                            mime_type=user_audio_mime,
                        )
                    except Exception as exc:
                        st.error(format_api_error(exc))
                        transcript = ""

                if not transcript and not typed_text:
                    st.warning(
                        "🎙️ No se detectó voz clara en la grabación. Intenta hablar un poco más cerca del micrófono."
                    )
                else:
                    is_voice_message = True
                    user_prompt = (
                        f"{typed_text}\n{transcript}".strip()
                        if typed_text and transcript
                        else (transcript or typed_text)
                    )
            elif typed_text:
                user_prompt = typed_text

    # 3. Grabador rápido de 1 clic (se envía en cuanto el usuario detiene la grabación)
    elif quick_voice_recording is not None:
        raw_voice = quick_voice_recording.getvalue()
        voice_hash = hashlib.sha256(raw_voice).hexdigest()
        if raw_voice and voice_hash != st.session_state.get("last_processed_voice_hash"):
            st.session_state.last_processed_voice_hash = voice_hash
            user_audio_bytes = raw_voice
            user_audio_mime = quick_voice_recording.type or "audio/wav"
            with st.spinner("🎙️ Transcribiendo tu mensaje de voz..."):
                try:
                    transcript = transcribe_audio_bytes(
                        client=client,
                        audio_bytes=user_audio_bytes,
                        mime_type=user_audio_mime,
                    )
                except Exception as exc:
                    st.error(format_api_error(exc))
                    transcript = ""

            if not transcript:
                st.warning(
                    "🎙️ No se detectó voz clara en la grabación. Intenta hablar un poco más cerca del micrófono."
                )
            else:
                is_voice_message = True
                user_prompt = transcript

    if user_prompt:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_prompt,
                "sources": [],
                "is_voice": is_voice_message,
                "user_audio": user_audio_bytes,
                "user_audio_mime": user_audio_mime,
            }
        )
        with chat_container:
            with st.chat_message("user", avatar="🧑‍💻"):
                if is_voice_message:
                    st.caption("🎙️ Mensaje enviado por voz (Speaking)")
                st.markdown(user_prompt)
                if user_audio_bytes:
                    st.audio(user_audio_bytes, format=user_audio_mime)

            with st.chat_message("assistant", avatar="🎓"):
                try:
                    retrieved_chunks = rag_engine.retrieve(
                        user_prompt,
                        top_k=TOP_K_DEFAULT,
                        extra_doc_entries=active_uploaded_entries,
                    )
                    st.session_state.last_rag_sources = retrieved_chunks
                    render_rag_sources(rag_sidebar_placeholder, retrieved_chunks)

                    uploaded_names = [entry["name"] for entry in active_uploaded_entries]
                    augmented_prompt = build_rag_augmented_prompt(
                        user_message=user_prompt,
                        retrieved_chunks=retrieved_chunks,
                        english_level=selected_level,
                        from_voice=is_voice_message,
                        uploaded_file_names=uploaded_names,
                    )
                    # Ya transcrito el audio con precisión, enviamos solo texto enriquecido para respuesta ~1s
                    contents = build_conversation_contents(
                        history=st.session_state.messages,
                        augmented_user_prompt=augmented_prompt,
                    )

                    assistant_reply = st.write_stream(
                        stream_gemini_response(client=client, contents=contents)
                    )

                    english_phrases = extract_english_phrases_for_tts(assistant_reply)
                    new_assistant_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": assistant_reply,
                        "sources": retrieved_chunks,
                        "english_phrases": english_phrases,
                    }
                    st.session_state.messages.append(new_assistant_msg)
                    new_msg_idx = len(st.session_state.messages) - 1

                    if auto_tts and english_phrases:
                        with st.spinner("Generando pronunciación en inglés..."):
                            audio_bytes = synthesize_english_speech(english_phrases, slow=slow_tts)
                            if audio_bytes:
                                new_assistant_msg["tts_audio"] = audio_bytes
                                new_assistant_msg["tts_slow"] = slow_tts
                                st.session_state.autoplay_msg_idx = new_msg_idx

                    render_assistant_english_audio(
                        new_assistant_msg,
                        msg_idx=new_msg_idx,
                        slow_tts=slow_tts,
                    )
                except Exception as exc:
                    error_msg = format_api_error(exc)
                    st.error(error_msg)


if __name__ == "__main__":
    main()
