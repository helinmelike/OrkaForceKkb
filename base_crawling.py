from firecrawl import Firecrawl

firecrawl = Firecrawl(api_key="fc-abc92b2acda24177a6bef3b79e92b575")

docs = firecrawl.crawl(
    url="https://www.akbank.com",
    limit=10)

print(docs)