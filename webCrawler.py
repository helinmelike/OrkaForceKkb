import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from collections import deque

def clean_text(html):
    soup = BeautifulSoup(html, 'html.parser')

    for tag in soup(["script", "style","noscript"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)
    return " ".join(text.split())   

def extract_links(url, html, domain):
    soup = BeautifulSoup(html, 'html.parser')
    links = set()

    for a in soup.find_all('a', href=True):
        link = urljoin(url, a['href'])

        if domain in link:
            links.add(link)

    return links

def crawl_webaite(start_url, max_pages=30):
    visited = set()
    queue = deque([start_url])

    domain = urlparse(start_url).netloc
    results = []

    while queue and len(visited) < max_pages:
        url = queue.popleft()

        if url in visited:
            continue

        print(f"[CRAWL {url}]")
        visited.add(url)

        try:
            response = requests.get(url, timeout=8)
            html = response.text
        except Exception as e:
            print(f"[HATA] {url}")
            continue

        text  = clean_text(html)
        results.append({'url': url, 'text': text})

        links = extract_links(url, html, domain)

        for link in links:
            if link not in visited:
                queue.append(link)

    return results           

if __name__ == "__main__":
    start_url = "https://www.akbank.com"

    pages = crawl_webaite(start_url, max_pages=20)

    for p in pages:
        print("\n=== URL ===")
        print(p["url"])
        print("\n=== METİN (ilk 400 karakter) ===")
        print(p["text"][:400])



