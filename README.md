# OrkaForce

**OrkaForce**, PDF, Excel ve Web kaynaklarından akıllı soru-cevap yapabilen, LLM destekli bir **Retrieval-Augmented Generation (RAG)** sistemidir. ESG (Environmental, Social, Governance) formlarının otomatik doldurulması için tasarlanmıştır.

## Özellikler

### Belge İşleme
- **PDF Analizi**: pdfplumber + PyMuPDF ile metin ve tablo çıkarma
- **Excel Analizi**: Akıllı header tespiti, satır bazlı chunking
- **Semantic Chunking**: Dokümanları anlamsal bütünlüğü koruyarak parçalara ayırma

### Web Scraping
- **Multi-URL Desteği**: Birden fazla web sitesinden eşzamanlı veri çekme
- **Crawl4AI Entegrasyonu**: Dinamik web içeriği için akıllı tarama
- **Subpage Discovery**: Anahtar kelimelere göre alt sayfa keşfi

### Akıllı Routing
- Soru tipine göre otomatik kaynak seçimi (PDF / Excel / Web)
- Keyword-based matching ile içerik eşleştirme
- Fallback mekanizması: Bir kaynakta bulunamazsa diğerine geçiş

### Semantic Search
- **Embedding-based Search**: qwen3-embedding-8b ile vektör araması
- **BGE Reranker**: BAAI/bge-reranker-base ile sonuç sıralaması

### LLM Entegrasyonu
- OpenAI-uyumlu API desteği
- Çoklu seçenekli ve tek seçenekli soru desteği

## Proje Yapısı

```
OrkaForce/
├── app.py                  # Flask web uygulaması
├── backend.py              # RAG motoru ve iş mantığı
├── run_agent_firecrawl.py  # Firecrawl + OpenAI web agent
├── Bs4_with_LLM/           # BeautifulSoup + LLM modülü
│   ├── agent.py
│   ├── crawler.py
│   └── run_agent.py
├── templates/
│   └── index.html          # Web arayüzü
├── requirements.txt
├── .env.example
└── LICENSE
```

## Kurulum

### Gereksinimler
- Python 3.12+
- pip

### 1. Projeyi Klonlayın

```bash
git clone https://github.com/helinmelike/OrkaForce.git
cd OrkaForce
```

### 2. Sanal Ortam Oluşturun

**Windows:**
```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Bağımlılıkları Yükleyin

```bash
pip install -r requirements.txt
```

### 4. Ortam Değişkenlerini Ayarlayın

`.env.example` dosyasını `.env` olarak kopyalayın ve düzenleyin:

```bash
cp .env.example .env
```

```env
KKB_API_KEY=YOUR_API_KEY
KKB_BASE_URL=https://your-llm-api-endpoint.com/v1
GPT_MODEL=gpt-oss-120b
EMBEDDING_MODEL=qwen3-embedding-8b
CHUNK_SIZE=1200
CHUNK_OVERLAP=200
TOP_K_RESULTS=5
```

## Çalıştırma

**Windows:**
```powershell
.venv\Scripts\python.exe app.py
```

**macOS/Linux:**
```bash
python app.py
```

Uygulama `http://localhost:5000` adresinde çalışır.

## Kullanım

1. Tarayıcıda `http://localhost:5000` adresine gidin
2. PDF dosyası yükleyin (Faaliyet Raporu)
3. Excel dosyası yükleyin (ÇYS Veri Seti)
4. Soru formu yükleyin (Excel veya JSON)
5. Web URL'lerini girin
6. "Otomatik Doldurma Başlat" butonuna tıklayın
7. Sonuçları Excel olarak indirin

### Soru Formu Formatı

**Excel:**
| question_id | question | question_type | answers |
|-------------|----------|---------------|---------|
| Q1 | Şirket kaç ton CO2 salımı yaptı? | numeric | |

**JSON:**
```json
[
  {
    "question_id": "Q1",
    "question": "Şirket kaç ton CO2 salımı yaptı?",
    "question_type": "numeric"
  }
]
```

## Konfigürasyon

`backend.py` dosyasında ayarlanabilir parametreler:

| Parametre | Varsayılan | Açıklama |
|-----------|------------|----------|
| CHUNK_SIZE | 1000 | Belge parça boyutu |
| CHUNK_OVERLAP | 300 | Parçalar arası örtüşme |
| COSINE_TOP_K | 30 | İlk aşama arama sonuç sayısı |
| RERANK_TOP_K | 8 | Reranking sonrası sonuç sayısı |
| WEB_SCRAPE_TIMEOUT | 20 | Web scraping zaman aşımı (sn) |

## Sorun Giderme

### ModuleNotFoundError
```bash
# Sanal ortamı aktifleştirin
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/macOS

# Bağımlılıkları yeniden yükleyin
pip install -r requirements.txt
```

### API Key Hatası
`.env` dosyasında `KKB_API_KEY` ve `KKB_BASE_URL` değerlerini kontrol edin.

## Lisans

MIT License - Detaylar için [LICENSE](LICENSE) dosyasına bakın.

## Geliştirici

[helinmelike](https://github.com/helinmelike)
