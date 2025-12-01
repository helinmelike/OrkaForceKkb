#!/usr/bin/env python3
import os
import re
import json
import time
from firecrawl import Firecrawl
from dotenv import load_dotenv
import openai

# --------------------------
# ENV YÜKLE
# --------------------------
load_dotenv()
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not FIRECRAWL_API_KEY:
    print("HATA: .env dosyasında FIRECRAWL_API_KEY eksik!")
    exit()
if not OPENAI_API_KEY:
    print("HATA: .env dosyasında OPENAI_API_KEY eksik!")
    exit()

openai.api_key = OPENAI_API_KEY

# --------------------------
# 1) Firecrawl ile siteyi tara – MİNİMAL VE GÜVENLİ VERSİYON
# --------------------------
def crawl_site(url: str, limit: int = 15):
    print(f"[BAŞLIYOR] {url} adresi taranıyor... (max {limit} sayfa)")
    client = Firecrawl(api_key=FIRECRAWL_API_KEY)
    
    # En temel crawl: sadece url ve limit, wait ile bekle
    job = client.crawl(
        url=url,
        limit=limit,              # Sayfa limiti  
    )
    
    # Data'ya eriş (job.data liste olmalı)
    if hasattr(job, 'data') and job.data:
        pages = job.data
    else:
        # Yedek: Manuel bekle
        print("[BEKLİYOR] Crawl tamamlanıyor...")
        if hasattr(job, 'wait'):
            job.wait()
        pages = getattr(job, 'data', []) or []
    
    print(f"[BİTTİ] {len(pages) if pages else 0} sayfa bulundu.\n")
    return pages

# 2) Basit kelime bulma (keyword)
# --------------------------
def extract_keywords(soru):
    kelimeler = re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", soru)
    uzunlar = [k.lower() for k in kelimeler if len(k) > 3]
    durdur = {"şirket", "soru", "yıl", "kaç", "kim", "ne", "hangi"}
    return [k for k in uzunlar if k not in durdur]

# --------------------------
# 3) İlgili sayfaları bul
# --------------------------
def ilgili_sayfalari_bul(pages, keywords):
    ilgili = []
    for page in pages:
        text = (page.markdown or "").lower()
        if any(kw in text for kw in keywords):
            ilgili.append(page)
    return ilgili

# --------------------------
# 4) Metni küçük parçalara böl (LLM token limiti için)
# --------------------------
def metni_parcala(text, max_karakter=2500):
    kelimeler = text.split()
    parcalar = []
    su_an = []
    uzunluk = 0
    for kelime in kelimeler:
        su_an.append(kelime)
        uzunluk += len(kelime) + 1
        if uzunluk > max_karakter:
            parcalar.append(" ".join(su_an))
            su_an = []
            uzunluk = 0
    if su_an:
        parcalar.append(" ".join(su_an))
    return parcalar

# --------------------------
# 5) OpenAI'ye sor
# --------------------------
def sor_llm(soru, metin):
    prompt = f"""Web sitesinden alınan metin aşağıda. Soruya KESİN ve KISA cevap ver.
Eğer cevap metinde yoksa "Bulunamadı" yaz.

Soru: {soru}

Metin:
\"\"\"{metin}\"\"\"

Cevabını sadece şu JSON formatında ver:
{{"cevap": "buraya cevap", "kaynak": "kısaca hangi sayfada gördün"}}

"""

    try:
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=500
        )
        gelen = response.choices[0].message.content.strip()
        try:
            return json.loads(gelen)
        except:
            return {"cevap": gelen, "kaynak": "JSON hatası"}
    except Exception as e:
        return {"cevap": "Hata", "kaynak": str(e)}

# --------------------------
# 6) Ana agent: soruyu cevapla
# --------------------------
def agent_soru_sor(soru, pages):
    print(f"→ Soru: {soru}")
    anahtar_kelimeler = extract_keywords(soru)
    print(f"   Anahtar kelimeler: {anahtar_kelimeler}")

    ilgili_sayfalar = ilgili_sayfalari_bul(pages, anahtar_kelimeler)

    if not ilgili_sayfalar:
        return {"soru": soru, "cevap": "Bulunamadı", "kaynak": "İlgili kelime bulunamadı"}

    for page in ilgili_sayfalar:
        url = page.metadata.source_url if page.metadata else "Bilinmiyor"
        parcalar = metni_parcala(page.markdown or "")
        for parca in parcalar:
            sonuc = sor_llm(soru, parca)
            if "bulunamadı" not in sonuc["cevap"].lower():
                sonuc["url"] = url
                return sonuc

    return {"soru": soru, "cevap": "Bulunamadı", "kaynak": "İlgili sayfalarda bile cevap yok"}

# ========================
# MAIN – BURAYI DEĞİŞTİR
# ========================
def main():
    URL = "https://www.akbank.com"      # istediğin site
    LIMIT = 15                          # kaç sayfa tarasın (15-20 iyi başlıyor)
    SORU = "Akbank'ın sürdürülebilirlik ve geri dönüşüm ile ilgili yönetmelikleri var mı?"      # <-- buraya istediğin soruyu yaz

    # 1) Siteyi tara
    sayfalar = crawl_site(URL, LIMIT)

    # 2) Soruyu cevapla
    cevap = agent_soru_sor(SORU, sayfalar)

    # 3) Güzel göster
    print("\n" + "="*50)
    print("SONUÇ".center(50))
    print("="*50)
    print(json.dumps(cevap, ensure_ascii=False, indent=2))
    print("="*50)

if __name__ == "__main__":
    main()