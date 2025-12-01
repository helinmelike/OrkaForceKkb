
# crawler.py
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from collections import deque
import time

HEADERS = {"User-Agent": "MyCrawler/0.1 (+https://example.local)"}

def clean_text(html):
    soup = BeautifulSoup(html, "lxml")  # lxml önerilir; yoksa "html.parser" kullan
    # Temel gürültü etiketlerini kaldır
    for tag in soup(["script", "style", "noscript", "iframe"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    return " ".join(text.split())

def extract_links(base_url, html, domain):
    soup = BeautifulSoup(html, "lxml")
    links = set()
    for a in soup.find_all("a", href=True):
        link = urljoin(base_url, a["href"])
        # normalize: urlparse.netloc içinde domain geçiyorsa al
        if domain in link:
            links.add(link.split('#')[0])  # #fragmentleri çıkar
    return links

def crawl_website(start_url, max_pages=30, delay=0.3):
    visited = set()
    queue = deque([start_url])
    domain = urlparse(start_url).netloc
    results = []

    while queue and len(visited) < max_pages:
        url = queue.popleft()
        if url in visited:
            continue
        print(f"[CRAWL] {url}")
        visited.add(url)
        try:
            resp = requests.get(url, headers=HEADERS, timeout=8)
            if resp.status_code != 200:
                print(f"[WARN] {url} returned status {resp.status_code}")
                continue
            html = resp.text
        except Exception as e:
            print(f"[ERR] fetch {url} -> {e}")
            continue

        text = clean_text(html)
        results.append({"url": url, "text": text})

        links = extract_links(url, html, domain)
        for link in links:
            if link not in visited and link not in queue:
                queue.append(link)

        time.sleep(delay)  # sitenin yükünü azalt

    return results
