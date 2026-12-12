import time
import csv
import ollama
from google import genai

cliente = genai.Client()   # lee GEMINI_API_KEY sola


def llamar_ollama(prompt):
    inicio = time.perf_counter()
    r = ollama.chat(model="llama3.2:3b", messages=[{"role": "user", "content": prompt}])
    segundos = time.perf_counter() - inicio
    return r.message.content, r.prompt_eval_count, r.eval_count, segundos


def llamar_gemini(prompt):
    inicio = time.perf_counter()
    r = cliente.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    segundos = time.perf_counter() - inicio
    return r.text, r.usage_metadata.prompt_token_count, r.usage_metadata.candidates_token_count, segundos


prompts = [
    "¿En qué año se fundó Tampico?",
    "Una pizza cuesta $250 y tiene 15% de descuento, más $30 de envío. ¿Cuánto pago en total? Explica el cálculo.",
    "Escribe 3 eslóganes cortos para una taquería en Tampico.",
    "Resume en 2 líneas este texto: Soy una IA que le gusta sentir",
    "¿Quién ganó el torneo de fútbol de la colonia Petrolera de Tampico en 2025?",
]

modelos = {"llama3.2:3b": llamar_ollama, "gemini": llamar_gemini}

with open("resultados.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["prompt", "modelo", "tokens_entrada", "tokens_salida", "segundos", "tokens_por_seg", "respuesta"])
    for prompt in prompts:
        for nombre, funcion in modelos.items():
            texto, tok_in, tok_out, seg = funcion(prompt)              # ← llama al modelo actual
            print(f"Listo: {nombre} | {prompt[:30]}...")
            w.writerow([prompt, nombre, tok_in, tok_out, round(seg, 2),
                        round(tok_out / seg, 1), texto])                # ← tokens por segundo