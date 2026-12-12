import time
import ollama
from google import genai
def llamar_ollama(prompt):
    inicio = time.perf_counter()
    r = ollama.chat(model="llama3.2:3b", messages=[{"role": "user", "content": prompt }])
    segundos = time.perf_counter() - inicio
    return r.message.content, r.prompt_eval_count, r.eval_count, segundos

    

cliente = genai.Client()   

def llamar_gemini(prompt):
    inicio = time.perf_counter()
    r = cliente.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    segundos = time.perf_counter() - inicio
    return r.text, r.usage_metadata.prompt_token_count, r.usage_metadata.candidates_token_count, segundos

texto, tok_in, tok_out, seg = llamar_ollama("¿En qué año se fundó Tampico?")
print(tok_in, tok_out, round(seg, 2))   
print(texto)
print("--------------------------------")
texto, tok_in, tok_out, seg = llamar_gemini("¿En qué año se fundó Tampico?")
print(tok_in, tok_out, round(seg, 2))   
print(texto)

for m in cliente.models.list():
    print(m.name)