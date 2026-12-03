# 🎓 UPBC English Tutor — Agente de IA Generativa con RAG y Voz

Agente conversacional educativo desarrollado en Python y Streamlit para apoyar a estudiantes de la **Universidad Politécnica de Baja California (UPBC)** en la práctica gramatical y oral del idioma inglés, el estudio con apuntes propios de clase y la consulta de lineamientos del programa institucional de idiomas.

Proyecto final de Ingeniería en IA Generativa — listo para ejecución local y despliegue multi-usuario en **Streamlit Community Cloud**.

---

## ✨ Características Técnicas

- **Modelo BYOK (*Bring Your Own Key*) por Estudiante:**
  - La aplicación no expone claves preconfiguradas del desarrollador: cada alumno ingresa y guarda su propia `GEMINI_API_KEY` en la barra lateral izquierda al iniciar su sesión (`st.session_state` aislado por navegador).
- **Modelo Generativo Ultrarrápido con Alta Disponibilidad:** `gemini-3.5-flash-lite` (~1.3 s de respuesta) mediante el SDK oficial `google-genai`, con cadena de respaldo automática (*failover* hacia `gemini-3.1-flash-lite`, `gemini-flash-lite-latest` y `gemini-3.6-flash` ante errores `503`/`504`), streaming en tiempo real (`st.write_stream`) y memoria conversacional multi-turno.
- **Control Explícito Anti-Alucinación:**
  - `temperature = 0.2`
  - `top_p = 0.85`
  - `max_output_tokens = 800`
  - Regla estricta de apego documental RAG con derivación explícita a la Coordinación de Idiomas de la UPBC ante datos no disponibles.
- **Pipeline RAG Híbrido (Base Institucional + Documentos de Clase del Alumno):**
  - **Base fija (`knowledge_base/`):** Segmentación con `RecursiveCharacterTextSplitter`, embeddings `gemini-embedding-001` e índice `faiss-cpu` cacheado en `.faiss_cache/` y `@st.cache_resource`.
  - **Carga dinámica en la barra lateral (`.pdf`, `.txt`, `.md`):** El estudiante puede subir el temario de su materia o apuntes vistos en clase (`pypdf` + decodificación tolerante) para indexarlos al vuelo en su propia sesión y combinarlos con la base institucional.
- **Práctica de Speaking & Listening optimizada para cuota gratuita:**
  - **Speaking:** Micrófono nativo integrado en la barra de chat (`accept_audio=True` a `16 kHz`) con transcripción fiel bilingüe y análisis multimodal.
  - **Listening bajo demanda (0 cuota de Gemini):** Botón `🔊 Escuchar frases en inglés` debajo de cada respuesta que extrae únicamente las oraciones modelo en inglés (omitiendo explicaciones largas en español) y las pronuncia con voz neuronal (`edge-tts` con respaldo `gTTS`), con opción de velocidad lenta.
- **Diseño Pedagógico y Ético:**
  - **Modo 1 (Corrección Gramatical):** Respuesta estructurada obligatoria en 4 bloques (*Tu frase corregida*, *Qué cambió y por qué*, *Ejemplo extra*, *Mini reto*).
  - **Modo 2 (Guardrail Pedagógico):** Prevención de deshonestidad académica mediante guía formativa en 3 pasos ante solicitudes de tareas o ensayos completos.
  - **Explicabilidad:** Panel lateral desplegable con los fragmentos RAG recuperados (`📎 Tu archivo` vs `🏛️ Base UPBC`) y similitud coseno.

---

## 📁 Estructura del Proyecto

```text
AGENT-IA-ENGLISH/
├── .streamlit/
│   └── config.toml                        # Tema visual institucional UPBC
├── docs/
│   ├── DOCUMENTACION_TECNICA.md           # Arquitectura, RAG, voz y decisiones de ingeniería
│   └── MANUAL_DE_USUARIO.md               # Guía paso a paso para estudiantes y docentes UPBC
├── knowledge_base/
│   ├── guia_gramatica_ingles.md           # Errores frecuentes de hispanohablantes en inglés
│   ├── politica_integridad_academica.md   # Política de uso ético de IA en la UPBC
│   └── upbc_idiomas_info.md               # Plantilla institucional del programa de inglés UPBC
├── app.py                                 # Interfaz Streamlit, BYOK, subida de archivos y chat
├── prompts.py                             # System Prompt oficial y ensamblador de contexto RAG
├── rag_engine.py                          # Carga PDF/TXT/MD, chunking, embeddings y FAISS híbrido
├── voice_engine.py                        # Transcripción STT y síntesis TTS selectiva en inglés
├── requirements.txt                       # Dependencias compatibles con Python 3.11+
├── .env.example                           # Referencia opcional de variable de entorno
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

3. **Iniciar la aplicación:**
   ```powershell
   streamlit run app.py
   ```

4. **Ingresar tu API Key en la interfaz:**
   - Obtén tu clave gratuita en [Google AI Studio](https://aistudio.google.com/apikey).
   - Pégala en la sección **🔑 1. Tu API Key de Gemini** de la barra lateral izquierda y presiona **💾 Guardar API Key**.

---

## ☁️ Despliegue en Streamlit Community Cloud

1. Sube este repositorio a **GitHub** (`.gitignore` ya excluye cualquier archivo `.env` local).
2. Ingresa a [share.streamlit.io](https://share.streamlit.io/) y haz clic en **Create app**.
3. Selecciona tu repositorio, la rama principal y define `app.py` como **Main file path**.
4. En **Advanced settings**, elige **Python version: `3.11`** (no necesitas configurar `Secrets`, ya que cada estudiante o evaluador ingresará su propia API Key al abrir la app).
5. Haz clic en **Deploy!**.
