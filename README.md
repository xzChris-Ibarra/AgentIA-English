# 🎓 UPBC English Tutor — Agente de IA Generativa con RAG

Agente conversacional educativo desarrollado en Python y Streamlit para apoyar a estudiantes de la **Universidad Politécnica de Baja California (UPBC)** en la práctica gramatical del idioma inglés y la consulta de lineamientos básicos del programa institucional de idiomas.

Proyecto final de Ingeniería en IA Generativa — listo para ejecución local y despliegue directo en **Streamlit Community Cloud**.

---

## ✨ Características Técnicas

- **Modelo Generativo con Alta Disponibilidad:** `gemini-3.6-flash` mediante el SDK oficial `google-genai`, con cadena de respaldo automática (*failover* hacia `gemini-3.5-flash` y `gemini-3.5-flash-lite` ante picos `503`), streaming en tiempo real (`st.write_stream`) y memoria conversacional multi-turno (`st.session_state`).
- **Control Explícito Anti-Alucinación:**
  - `temperature = 0.2`
  - `top_p = 0.85`
  - `max_output_tokens = 800`
  - Regla estricta de apego documental RAG con derivación explícita a la Coordinación de Idiomas de la UPBC ante datos no disponibles.
- **Pipeline RAG Ligero y Cacheado:**
  - Segmentación semántica de archivos `.md` y `.txt` en `knowledge_base/` con `RecursiveCharacterTextSplitter`.
  - Vectorización con `gemini-embedding-001` (con fallback a `text-embedding-004`) e indexación vectorial local con `faiss-cpu` (`top-3` fragmentos por consulta).
  - Caché en memoria con `@st.cache_resource` y caché persistente en disco (`.faiss_cache/`) para evitar reindexar en cada mensaje.
- **Diseño Pedagógico y Ético:**
  - **Modo 1 (Corrección Gramatical):** Respuesta estructurada obligatoria en 4 bloques (*Tu frase corregida*, *Qué cambió y por qué*, *Ejemplo extra*, *Mini reto*).
  - **Modo 2 (Guardrail Pedagógico):** Prevención de deshonestidad académica mediante guía formativa en 3 pasos cuando el alumno solicita que le redacten o traduzcan tareas completas.
  - **Explicabilidad:** Panel lateral desplegable con los fragmentos RAG recuperados, archivo fuente y puntaje de similitud coseno.

---

## 📁 Estructura del Proyecto

```text
AGENT-IA-ENGLISH/
├── .streamlit/
│   └── config.toml                        # Tema visual institucional UPBC
├── knowledge_base/
│   ├── guia_gramatica_ingles.md           # Errores frecuentes de hispanohablantes en inglés
│   ├── politica_integridad_academica.md   # Política de uso ético de IA en la UPBC
│   └── upbc_idiomas_info.md               # Plantilla institucional del programa de inglés UPBC
├── app.py                                 # Interfaz Streamlit, sesión, sidebar y streaming
├── prompts.py                             # System Prompt oficial y plantillas de contexto RAG
├── rag_engine.py                          # Carga documental, chunking, embeddings y FAISS
├── requirements.txt                       # Dependencias compatibles con Python 3.11+
├── .env.example                           # Plantilla de variables de entorno locales
├── .gitignore                             # Exclusión de .env, secretos y cachés
└── README.md                              # Documentación de ejecución y despliegue
```

---

## 🚀 Ejecución Local

1. **Crear y activar un entorno virtual (Python 3.11 recomendado):**
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(En Linux/macOS o si Python 3.11 es tu versión predeterminada, usa `python -m venv .venv`).*

2. **Instalar dependencias:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configurar tu API Key gratuita de Google Gemini:**
   - Obtén una clave gratuita en [Google AI Studio](https://aistudio.google.com/apikey).
   - Copia `.env.example` a `.env` y reemplaza el valor:
     ```powershell
     Copy-Item .env.example .env
     ```
     Contenido de `.env`:
     ```env
     GEMINI_API_KEY="AIzaSy..."
     ```

4. **Iniciar la aplicación:**
   ```powershell
   streamlit run app.py
   ```

---

## ☁️ Despliegue en Streamlit Community Cloud

1. Sube este repositorio a **GitHub** (asegurándote de que `.env` esté ignorado por `.gitignore`).
2. Ingresa a [share.streamlit.io](https://share.streamlit.io/) y haz clic en **Create app**.
3. Selecciona tu repositorio, la rama principal y define `app.py` como **Main file path**.
4. En **Advanced settings**:
   - Selecciona **Python version: `3.11`**.
   - En el cuadro **Secrets**, agrega tu clave en formato TOML:
     ```toml
     GEMINI_API_KEY = "AIzaSyTuClaveRealDeGemini"
     ```
5. Haz clic en **Deploy!**. La aplicación leerá automáticamente `st.secrets["GEMINI_API_KEY"]` e indexará la base de conocimientos en el primer arranque.

---

## 📝 Nota Institucional
El archivo `knowledge_base/upbc_idiomas_info.md` incluye etiquetas `[VERIFICAR DATO]` en cifras sujetas a actualización cuatrimestral (puntajes exactos de acreditación, horarios o correos de ventanilla). Antes de un uso administrativo oficial, dichos campos deben validarse con la **Coordinación de Idiomas de la UPBC**.
