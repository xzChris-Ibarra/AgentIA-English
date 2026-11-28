"""UPBC English Tutor — Agente de IA Generativa con RAG para la UPBC."""

from __future__ import annotations

import os
from typing import Any, Iterator

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from prompts import (
    SUGGESTED_PROMPTS_BY_LEVEL,
    SYSTEM_PROMPT,
    build_rag_augmented_prompt,
)
from rag_engine import TOP_K_DEFAULT, load_rag_engine

# ============================================================================
# Parámetros del modelo y configuración explícita anti-alucinación
# ============================================================================
MODEL_NAME = "gemini-3.6-flash"
FALLBACK_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]
TEMPERATURE = 0.2
TOP_P = 0.85
MAX_OUTPUT_TOKENS = 800

WELCOME_MESSAGE = (
    "¡Hola! Soy **UPBC English Tutor**, tu asistente académico de inglés para la "
    "**Universidad Politécnica de Baja California (UPBC)**.\n\n"
    "Puedo ayudarte de tres maneras:\n"
    "1. **Corregir tus frases o párrafos breves en inglés** con retroalimentación paso a paso y un mini reto.\n"
    "2. **Orientarte en tus tareas de redacción** con ideas clave y conectores (respetando la integridad académica UPBC).\n"
    "3. **Resolver dudas básicas sobre el programa de inglés de la UPBC** consultando mi base de conocimientos oficial.\n\n"
    "*Selecciona tu nivel en la barra lateral, elige un prompt sugerido o escribe tu mensaje abajo para comenzar.*"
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
# Gestión de credenciales y cliente Gemini
# ============================================================================
def get_gemini_api_key() -> str | None:
    """Obtiene GEMINI_API_KEY desde st.secrets (Streamlit Cloud) con fallback a .env local."""
    placeholder_values = {"", "tu_api_key_de_gemini_aqui", "your_actual_gemini_api_key_here"}

    # 1. Prioridad: st.secrets (Streamlit Community Cloud o .streamlit/secrets.toml)
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key and str(secret_key).strip() not in placeholder_values:
            return str(secret_key).strip()
    except Exception:
        pass

    # 2. Fallback: archivo .env local mediante python-dotenv
    load_dotenv(override=False)
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key and env_key not in placeholder_values:
        return env_key

    # 3. Fallback opcional de sesión si el usuario la introduce manualmente en la interfaz
    session_key = st.session_state.get("manual_api_key", "").strip()
    if session_key and session_key not in placeholder_values:
        return session_key

    return None


@st.cache_resource(show_spinner=False)
def get_genai_client(api_key: str) -> genai.Client:
    """Inicializa y reutiliza el cliente oficial de Google GenAI con reintentos ágiles."""
    http_options = types.HttpOptions(
        retry_options=types.HttpRetryOptions(
            attempts=2,
            initial_delay=0.8,
            max_delay=2.0,
        )
    )
    return genai.Client(api_key=api_key, http_options=http_options)


def init_session_state() -> None:
    """Inicializa la memoria conversacional y metadatos en st.session_state."""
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


def render_rag_sources(container: Any, sources: list[dict[str, Any]]) -> None:
    """Muestra los fragmentos recuperados por FAISS para transparencia y explicabilidad."""
    with container.container():
        if not sources:
            st.caption(
                "Aún no se han consultado fragmentos en esta sesión. Envía una consulta "
                "para inspeccionar los top-3 chunks recuperados desde `knowledge_base/`."
            )
            return

        for rank, src in enumerate(sources, start=1):
            snippet = src["content"]
            if len(snippet) > 280:
                snippet = snippet[:280].rstrip() + "..."
            st.markdown(
                f"""
                <div class="rag-card">
                    <div class="rag-card-header">#{rank} · {src['source']}</div>
                    <div class="rag-card-meta">Chunk #{src['chunk_id']} · Similitud coseno: {src['score']:.3f}</div>
                    <div>{snippet}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def build_conversation_contents(
    history: list[dict[str, Any]],
    augmented_user_prompt: str,
    max_history_messages: int = 10,
) -> list[types.Content]:
    """Construye el historial multi-turno compatible con la API de Gemini."""
    contents: list[types.Content] = []

    # Excluye el saludo estático inicial y conserva los últimos turnos reales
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

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=augmented_user_prompt)],
        )
    )
    return contents


def _build_generation_config(model_name: str) -> types.GenerateContentConfig:
    """Construye la configuración anti-alucinación adaptada al modelo seleccionado."""
    kwargs: dict[str, Any] = {
        "system_instruction": SYSTEM_PROMPT,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
    }
    # Los modelos Flash estándar soportan thinking_budget=0; las variantes lite no requieren este campo
    if "lite" not in model_name.lower():
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    return types.GenerateContentConfig(**kwargs)


def _is_retriable_model_error(exc: Exception) -> bool:
    """Determina si el fallo amerita conmutar automáticamente a un modelo de respaldo."""
    msg = str(exc).lower()
    retriable_markers = (
        "503",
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
            "⚠️ **Límite temporal de cuota alcanzado (API gratuita de Gemini).** "
            "Espera unos segundos e intenta enviar tu mensaje nuevamente."
        )
    if "api_key_invalid" in lower or "403" in lower or "401" in lower or "invalid api key" in lower:
        return (
            "🔑 **La clave `GEMINI_API_KEY` no es válida o no tiene permisos.** "
            "Verifica tu clave en `.env` o en `st.secrets`."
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
    api_key = get_gemini_api_key()

    # ---------------- Barra lateral (Sidebar) ----------------
    with st.sidebar:
        st.markdown("### 🏛️ Panel Académico UPBC")
        st.caption("Coordinación de Idiomas · Tutor IA Generativa")

        selected_level = st.radio(
            "Nivel de inglés actual:",
            options=["Básico (A1-A2)", "Intermedio (B1-B2)"],
            key="english_level",
            help="Ajusta el vocabulario, los ejemplos y la dificultad de los mini retos.",
        )

        st.divider()
        st.markdown("#### 💡 Prompts sugeridos")
        st.caption("Haz clic en un ejemplo para enviarlo directamente al chat:")

        for idx, item in enumerate(SUGGESTED_PROMPTS_BY_LEVEL[selected_level]):
            if st.button(
                item["label"],
                key=f"suggested_btn_{idx}",
                use_container_width=True,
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
            "**Vector Store:** `FAISS` (`top-3` chunks)"
        )

    # ---------------- Encabezado institucional ----------------
    st.markdown(
        f"""
        <div class="upbc-header">
            <h1>🎓 UPBC English Tutor</h1>
            <p>Universidad Politécnica de Baja California · Asistente Formativo de Gramática y Programa de Idiomas</p>
            <div class="upbc-badges">
                <span class="upbc-badge upbc-badge-gold">Nivel activo: {selected_level}</span>
                <span class="upbc-badge">Modelo: {MODEL_NAME}</span>
                <span class="upbc-badge">RAG: FAISS + Gemini Embeddings</span>
                <span class="upbc-badge">Guardrail de Integridad Académica</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Validación amigable si aún no hay GEMINI_API_KEY configurada
    if not api_key:
        st.warning(
            "🔑 **No se detectó `GEMINI_API_KEY`.** Configúrala en `.env` (ejecución local) o en "
            "`st.secrets` (Streamlit Community Cloud). También puedes ingresarla temporalmente abajo para probar la app."
        )
        manual_input = st.text_input(
            "Ingresa tu GEMINI_API_KEY temporal para esta sesión:",
            type="password",
            placeholder="AIzaSy...",
        )
        if manual_input.strip():
            st.session_state.manual_api_key = manual_input.strip()
            st.rerun()
        st.stop()

    # Inicialización cacheada del cliente y del índice FAISS (@st.cache_resource)
    try:
        client = get_genai_client(api_key)
        rag_engine = load_rag_engine(api_key)
    except Exception as exc:
        st.error(format_api_error(exc))
        st.stop()

    # ---------------- Renderizado del historial de chat ----------------
    for message in st.session_state.messages:
        avatar = "🎓" if message["role"] == "assistant" else "🧑‍💻"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])

    # ---------------- Entrada del estudiante (chat o botón sugerido) ----------------
    chat_input_text = st.chat_input(
        "Escribe tu frase en inglés para corregir o tu duda sobre el programa de inglés UPBC..."
    )
    pending_prompt = st.session_state.pop("pending_prompt", None)
    user_prompt = chat_input_text or pending_prompt

    if user_prompt:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_prompt,
                "sources": [],
            }
        )
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(user_prompt)

        with st.chat_message("assistant", avatar="🎓"):
            try:
                retrieved_chunks = rag_engine.retrieve(user_prompt, top_k=TOP_K_DEFAULT)
                st.session_state.last_rag_sources = retrieved_chunks
                render_rag_sources(rag_sidebar_placeholder, retrieved_chunks)

                augmented_prompt = build_rag_augmented_prompt(
                    user_message=user_prompt,
                    retrieved_chunks=retrieved_chunks,
                    english_level=selected_level,
                )
                contents = build_conversation_contents(
                    history=st.session_state.messages,
                    augmented_user_prompt=augmented_prompt,
                )

                assistant_reply = st.write_stream(
                    stream_gemini_response(client=client, contents=contents)
                )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": assistant_reply,
                        "sources": retrieved_chunks,
                    }
                )
            except Exception as exc:
                error_msg = format_api_error(exc)
                st.error(error_msg)


if __name__ == "__main__":
    main()
