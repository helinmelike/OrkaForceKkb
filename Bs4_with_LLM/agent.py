# agent.py
import re
import os
import json
import time
import openai
from dotenv import load_dotenv

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")  # .env içindeki anahtar

# Basit keyword extraction
def extract_keywords(question):
    words = re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", question)
    kws = [w.lower() for w in words if len(w) > 3]
    stop = {"şirket", "soru", "yıl", "kaç"}
    return [w for w in kws if w not in stop]

# İlgili sayfaları bul
def find_relevant_pages(pages, keywords):
    relevant = []
    kws = [k.lower() for k in keywords]
    for page in pages:
        text = page["text"].lower()
        if any(k in text for k in kws):
            relevant.append(page)
    return relevant

# Metni chunk'lara böl
def chunk_text(text, max_chars=3000):
    words = text.split()
    chunks = []
    cur = []
    cur_len = 0
    for w in words:
        cur.append(w)
        cur_len += len(w) + 1
        if cur_len > max_chars:
            chunks.append(" ".join(cur))
            cur = []
            cur_len = 0
    if cur:
        chunks.append(" ".join(cur))
    return chunks

# LLM'e sorma (v1.0+ uyumlu)
def ask_llm(question, context_text, model="gpt-4o-mini", max_retries=3):
    prompt = f"""Aşağıdaki metin şirket web sitesinden alınmıştır.

Soru:
{question}

Metin:
\"\"\"
{context_text}
\"\"\"

Lütfen soruyu metne dayanarak kısa ve net şekilde cevapla. Eğer metinde doğrudan cevap yoksa, "Bulunamadı" yaz ve hangi ifadeye baktığını kısaca belirt.
Cevap JSON formatında ver:
{{"answer":"...", "reason":"..."}}
"""
    for attempt in range(max_retries):
        try:
            resp = openai.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=600,
            )
            txt = resp.choices[0].message.content
            try:
                parsed = json.loads(txt)
                return parsed
            except Exception:
                return {"answer_raw": txt}
        except Exception as e:
            print(f"[LLM ERROR] {e} (retry {attempt+1}/{max_retries})")
            time.sleep(1 + attempt*2)
    return {"answer":"error", "reason":"LLM çağrısı başarısız."}

# Ana fonksiyon
def answer_question(question, pages):
    keywords = extract_keywords(question)
    print(f"[KEYWORDS] {keywords}")

    relevant = find_relevant_pages(pages, keywords)
    if not relevant:
        return {"question": question, "answer": "Bulunamadı", "reason": "Hiçbir sayfa ilgili anahtar kelimeleri içermiyor."}

    answers = []
    for page in relevant:
        chunks = chunk_text(page["text"], max_chars=2500)
        for c in chunks:
            res = ask_llm(question, c)
            res_meta = {"url": page["url"], "res": res}
            answers.append(res_meta)

    # İlk anlamlı cevabı döndür
    for a in answers:
        r = a["res"]
        if isinstance(r, dict):
            if r.get("answer") and r["answer"].lower() not in ["bulunamadı","not found",""]:
                return {"question": question, "answer": r.get("answer"), "reason": r.get("reason", ""), "source": a["url"]}

    if answers:
        return {"question": question, "answer": "Bulunamadı (structured)", "raws": answers[:3]}

    return {"question": question, "answer": "Bulunamadı", "reason": "Beklenmedik durum."}
