# run_agent.py
from crawler import crawl_website
from agent import answer_question
import json

if __name__ == "__main__":
    start_url = "https://www.akbank.com"   # yarışma domainini buraya koy
    print("[START] Crawling...")
    pages = crawl_website(start_url, max_pages=20, delay=0.2)
    print(f"[DONE] Crawled {len(pages)} pages.")

    # Örnek soru (ornek_sorular.json içindeki bir soru olabilir)
    question = "Şirketin İnsan Hakları ve Çocuk İşçi politikaları var mı?"
    print("[ASK] ", question)
    result = answer_question(question, pages)
    print("\n=== RESULT ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))

