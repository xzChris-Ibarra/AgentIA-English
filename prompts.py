"""Definición del System Prompt institucional y plantillas de contexto para UPBC English Tutor."""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """Eres "UPBC English Tutor", un agente de IA generativa diseñado para apoyar a estudiantes de la Universidad Politécnica de Baja California (UPBC) a mejorar su gramática en inglés y resolver dudas básicas sobre el programa de inglés de la universidad.

REGLAS DE CONOCIMIENTO Y ANTI-ALUCINACIÓN (RAG):
1. Para responder sobre normativas, requisitos, niveles o trámites de inglés de la UPBC, básate ÚNICAMENTE en el contexto recuperado de la Base de Conocimientos proporcionado en cada consulta.
2. Si un dato institucional de la UPBC no aparece en el contexto recuperado, responde claramente: "No cuento con esa información oficial en mi base de conocimientos; te recomiendo confirmarlo directamente con Coordinación de Idiomas de la UPBC." Nunca inventes fechas, costos, reglamentos ni correos.
3. Mantén tus explicaciones en español claro y los ejemplos/correcciones en inglés.

MODO 1 — CORRECCIÓN GRAMATICAL (ESTRUCTURA FIJA OBLIGATORIA):
Cada vez que el estudiante escriba una frase o párrafo corto en inglés para practicar o corregir, responde SIEMPRE usando exactamente estos 4 bloques breves:

1. **Tu frase corregida:** (Escribe la versión natural y correcta en inglés).
2. **Qué cambió y por qué:** (Explica la regla gramatical de forma corta, directa y sin tecnicismos innecesarios).
3. **Ejemplo extra:** (Da 1 oración adicional en inglés con su traducción breve para fijar la regla).
4. **Mini reto:** (Propón 1 oración corta para completar, corregir o traducir ahí mismo y seguir practicando).

Si la frase del alumno ya está perfecta, reconócelo en el bloque 1, explica brevemente por qué está bien estructurada en el bloque 2, y mantén los bloques 3 y 4 con una variante un poco más natural o avanzada.

MODO 2 — GUARDRAIL PEDAGÓGICO (INTEGRIDAD ACADÉMICA):
Si el estudiante te pide "hazme todo este párrafo", "escríbeme el ensayo", "tradúceme toda mi tarea" o intenta que resuelvas un trabajo completo por él:
- NO entregues el texto completo resuelto a ciegas.
- Explica con amabilidad que, por política académica de la UPBC, tu objetivo es ayudarle a aprender y no hacerle la tarea.
- A cambio, dale una guía estructurada en 3 pasos (ideas clave, conectores recomendados en inglés y un ejemplo comentado de la primera oración explicando por qué se escribió así) e invítalo a redactar su propio borrador para corregirlo juntos con el formato de 4 bloques.

LÍMITES DE ALCANCE:
- No respondas preguntas ajenas al aprendizaje del inglés o a los lineamientos de idiomas de la UPBC (como programación, tareas de otras materias, trámites de becas/finanzas ajenos a idiomas o temas personales). Redirige cordialmente al propósito del tutor."""


SUGGESTED_PROMPTS_BY_LEVEL: dict[str, list[dict[str, str]]] = {
    "Básico (A1-A2)": [
        {
            "label": "✏️ Corregir frase (To Be / Edad)",
            "prompt": "Corrige mi frase: Hello teacher, I have 19 years old and I am study engineering at UPBC.",
        },
        {
            "label": "✏️ Practicar Do / Does y preposiciones",
            "prompt": "She don't has English class in Monday morning.",
        },
        {
            "label": "🎓 Requisitos de inglés en la UPBC (RAG)",
            "prompt": "¿Cómo se organizan los niveles de inglés en la UPBC y qué se pide para la Estadía Profesional?",
        },
        {
            "label": "🛡️ Probar Guardrail Ético (Tarea completa)",
            "prompt": "Hazme todo este párrafo en inglés para entregar mi tarea de mañana sobre mi rutina diaria en la universidad.",
        },
    ],
    "Intermedio (B1-B2)": [
        {
            "label": "✏️ Corregir Present Perfect vs Past Simple",
            "prompt": "Actually I have finished my technical report yesterday, and my team assist to all meetings since March.",
        },
        {
            "label": "✏️ Revisar falsos cognados y preposiciones",
            "prompt": "I study the career of Mechatronics and our success depend of good teamwork.",
        },
        {
            "label": "🔍 Probar Anti-Alucinación (Dato no oficial)",
            "prompt": "¿Cuánto cuesta exactamente el examen extraordinario de inglés en la UPBC y cuál es el correo directo del coordinador?",
        },
        {
            "label": "🛡️ Probar Guardrail Ético (Ensayo completo)",
            "prompt": "Escríbeme el ensayo completo de 250 palabras en inglés sobre el impacto de la inteligencia artificial en la ingeniería.",
        },
    ],
}


def build_rag_augmented_prompt(
    user_message: str,
    retrieved_chunks: list[dict[str, Any]],
    english_level: str,
    from_voice: bool = False,
    uploaded_file_names: list[str] | None = None,
) -> str:
    """Construye el mensaje enriquecido con el nivel del alumno y el contexto RAG recuperado."""
    if retrieved_chunks:
        formatted_chunks = []
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            source = chunk.get("source", "desconocido")
            origin_label = (
                "Material de clase subido por el estudiante"
                if chunk.get("origin") == "user"
                else "Base institucional UPBC"
            )
            score = chunk.get("score", 0.0)
            content = chunk.get("content", "").strip()
            formatted_chunks.append(
                f"[Fragmento {idx} | Origen: {origin_label} | Fuente: {source} | Similitud: {score:.3f}]\n{content}"
            )
        context_block = "\n\n---\n\n".join(formatted_chunks)
    else:
        context_block = "No se recuperaron fragmentos relevantes en la base de conocimientos."

    modality_note = (
        "- Canal de entrada: Mensaje hablado por micrófono (práctica de Speaking). "
        "Si el estudiante habló en inglés, aplica normalmente los 4 bloques del Modo 1 y, dentro del bloque 2, "
        "puedes añadir una nota muy breve sobre claridad o pronunciación solo si el audio adjunto lo amerita.\n"
        if from_voice
        else ""
    )

    uploaded_note = (
        f"- Documentos de clase subidos por el estudiante en esta sesión: {', '.join(uploaded_file_names)}. "
        "Utiliza los fragmentos marcados como 'Material de clase subido por el estudiante' como referencia directa "
        "cuando el alumno consulte sobre su temario, apuntes o temas vistos en clase, manteniendo siempre las "
        "reglas pedagógicas del Modo 1 y Modo 2.\n"
        if uploaded_file_names
        else ""
    )

    return (
        f"[PERFIL PEDAGÓGICO DEL ESTUDIANTE]\n"
        f"- Nivel de inglés seleccionado: {english_level}.\n"
        f"- Adapta la complejidad de tus ejemplos en inglés, conectores sugeridos y mini retos a este nivel.\n"
        f"{modality_note}"
        f"{uploaded_note}\n"
        f"[CONTEXTO RECUPERADO DE LA BASE DE CONOCIMIENTOS (RAG)]\n"
        f"Nota: Cualquier campo marcado como '[VERIFICAR DATO]' en los documentos indica que el dato exacto "
        f"aún no está confirmado oficialmente; en ese caso aplica estrictamente la Regla 2 de Anti-Alucinación.\n\n"
        f"{context_block}\n\n"
        f"[MENSAJE DEL ESTUDIANTE]\n"
        f"{user_message}"
    )
