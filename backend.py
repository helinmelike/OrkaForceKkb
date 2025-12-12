import os
import json
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import requests
from dotenv import load_dotenv
import re
from io import BytesIO
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time
import asyncio
import concurrent.futures
from threading import Lock

try:
    from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
    CRAWL4AI_AVAILABLE = True
except ImportError:
    CRAWL4AI_AVAILABLE = False
    print("⚠ Crawl4AI not available")

from sentence_transformers import CrossEncoder
from collections import Counter
import pdfplumber
import sys

try:
    import fitz
    FITZ_AVAILABLE = True
except ImportError:
    FITZ_AVAILABLE = False
    print("⚠ PyMuPDF not available")

load_dotenv()

KKB_API_KEY = os.getenv("KKB_API_KEY")
KKB_BASE_URL = os.getenv("KKB_BASE_URL")
GPT_MODEL = os.getenv("GPT_MODEL", "gpt-oss-120b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding-8b")

# Performance-tuned parameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 300
COSINE_TOP_K = 25
RERANK_TOP_K = 5
RERANK_TRUNCATION = 400
RERANKER_MODEL = "BAAI/bge-reranker-base"
WEB_SCRAPE_TIMEOUT = 20
MAX_EMBEDDING_WORKERS = 4

# Fallback thresholds
WEB_CONFIDENCE_THRESHOLD = 0.6
EXCEL_CONFIDENCE_THRESHOLD = 0.3

def log(msg):
    print(msg, file=sys.stderr, flush=True)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class DocumentChunk:
    text: str
    source: str
    source_type: str
    page: Optional[int] = None
    metadata: Optional[Dict] = None
    is_numeric: bool = False

@dataclass
class RoutingDecision:
    target_source: str
    confidence: float
    reasoning: str
    keywords: List[str]
    is_numeric: bool
    is_temporal: bool

@dataclass
class SearchResult:
    chunks: List[Dict]
    confidence: float
    sources: List[str]

@dataclass
class AnswerResult:
    question_id: str
    answer: Any
    confidence: float
    sources: List[str]
    reasoning: str
    source_used: str

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def clean_text(text: str) -> str:
    text = re.sub(r'!\[.*?\]\(.*?\)', '', text)
    text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]', '', text)
    return text.strip()

def semantic_chunk_text(text: str, chunk_size: int = CHUNK_SIZE, 
                       chunk_overlap: int = CHUNK_OVERLAP) -> List[str]:
    if not text or len(text) == 0:
        return []
    separators = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]
    return _split_text_recursive(text, chunk_size, chunk_overlap, separators)

def _split_text_recursive(text: str, chunk_size: int, chunk_overlap: int, 
                         separators: List[str]) -> List[str]:
    final_chunks = []
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []
    
    separator = separators[0] if separators else ""
    new_separators = separators[1:] if len(separators) > 1 else separators
    splits = _split_text_with_separator(text, separator) if separator else [text]
    current_chunk = ""
    
    for split in splits:
        split = split.strip()
        if not split:
            continue
        if len(split) > chunk_size:
            if current_chunk:
                final_chunks.append(current_chunk.strip())
                current_chunk = ""
            sub_chunks = _split_text_recursive(split, chunk_size, chunk_overlap, new_separators)
            final_chunks.extend(sub_chunks)
        elif len(current_chunk) + len(split) + len(separator) <= chunk_size:
            current_chunk = current_chunk + separator + split if current_chunk else split
        else:
            if current_chunk:
                final_chunks.append(current_chunk.strip())
            current_chunk = split
    
    if current_chunk:
        final_chunks.append(current_chunk.strip())
    
    if chunk_overlap > 0 and len(final_chunks) > 1:
        final_chunks = _add_overlap(final_chunks, chunk_overlap, separators[0] if separators else " ")
    
    return final_chunks

def _split_text_with_separator(text: str, separator: str) -> List[str]:
    if separator:
        if separator == " ":
            return text.split(separator)
        else:
            splits = re.split(f"({re.escape(separator)})", text)
            result = []
            for i in range(0, len(splits), 2):
                if i + 1 < len(splits):
                    result.append(splits[i] + splits[i + 1])
                else:
                    result.append(splits[i])
            return result
    return [text]

def _add_overlap(chunks: List[str], overlap_size: int, separator: str) -> List[str]:
    if len(chunks) <= 1 or overlap_size <= 0:
        return chunks
    overlapped_chunks = [chunks[0]]
    for i in range(1, len(chunks)):
        prev_chunk = chunks[i - 1]
        current_chunk = chunks[i]
        if len(prev_chunk) > overlap_size:
            overlap_text = prev_chunk[-overlap_size:].lstrip()
            if separator in overlap_text:
                parts = overlap_text.split(separator, 1)
                if len(parts) > 1:
                    overlap_text = parts[1]
            current_chunk = overlap_text + separator + current_chunk
        overlapped_chunks.append(current_chunk)
    return overlapped_chunks

def format_table_as_text(table: List[List]) -> str:
    if not table:
        return ""
    lines = []
    for row in table:
        row_text = " | ".join([str(cell) if cell else "" for cell in row])
        lines.append(row_text)
    return "\n".join(lines)

# ============================================================================
# PDF & EXCEL EXTRACTION
# ============================================================================

def extract_pdf_chunks(pdf_bytes: bytes, filename: str) -> List[DocumentChunk]:
    chunks = []
    log(f"\n📄 Extracting PDF: {filename}")
    
    try:
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            for page_num, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                if tables:
                    for table_idx, table in enumerate(tables):
                        table_text = format_table_as_text(table)
                        if len(table_text) > 50:
                            chunks.append(DocumentChunk(
                                text=f"[TABLE - Page {page_num + 1}]\n{table_text}",
                                source=filename,
                                source_type="pdf",
                                page=page_num + 1,
                                metadata={"type": "table", "table_index": table_idx},
                                is_numeric=True
                            ))
        log(f"   → pdfplumber: {len(chunks)} table chunks")
    except Exception as e:
        log(f"   ⚠ pdfplumber error: {e}")
    
    if FITZ_AVAILABLE:
        try:
            doc = fitz.open(stream=BytesIO(pdf_bytes), filetype="pdf")
            text_count = 0
            
            for page_num, page in enumerate(doc):
                blocks = page.get_text("blocks")
                blocks.sort(key=lambda b: (b[1], b[0]))
                page_text = ""
                
                for b in blocks:
                    block_text = clean_text(b[4])
                    if len(block_text) > 50:
                        page_text += block_text + "\n\n"
                
                if page_text.strip():
                    text_chunks = semantic_chunk_text(page_text, chunk_size=1200, chunk_overlap=300)
                    for chunk_text in text_chunks:
                        chunks.append(DocumentChunk(
                            text=chunk_text,
                            source=filename,
                            source_type="pdf",
                            page=page_num + 1,
                            metadata={"type": "text"},
                            is_numeric=False
                        ))
                        text_count += 1
            
            doc.close()
            log(f"   → PyMuPDF: {text_count} text chunks")
        except Exception as e:
            log(f"   ⚠ PyMuPDF error: {e}")
    
    log(f"✅ PDF extraction complete: {len(chunks)} total chunks")
    return chunks

def _detect_header_row(df_raw: pd.DataFrame, max_rows: int = 20) -> Optional[int]:
    best_score = 0
    best_row_idx = None
    header_keywords = ['yıl', 'year', 'tarih', 'date', 'ad', 'name', 'kategori', 
                      'metrik', 'metric', 'değer', 'value', 'toplam', 'total', 
                      'kapsam', 'scope', 'emisyon']
    
    for row_idx in range(min(max_rows, len(df_raw))):
        row = df_raw.iloc[row_idx]
        if row.isna().all():
            continue
        
        non_null_cells = row.notna().sum()
        if non_null_cells == 0:
            continue
        
        string_cells = sum(1 for val in row if pd.notna(val) and not isinstance(val, (int, float)))
        string_density = string_cells / non_null_cells if non_null_cells > 0 else 0
        
        keyword_count = sum(1 for val in row if pd.notna(val) and 
                          any(kw in str(val).lower() for kw in header_keywords))
        
        score = string_density * 0.5 + (0.3 if keyword_count >= 2 else 0.15 if keyword_count == 1 else 0)
        
        if score > best_score:
            best_score = score
            best_row_idx = row_idx
    
    return best_row_idx if best_score > 0.25 else 0

def _handle_merged_headers(df_raw: pd.DataFrame, header_row_idx: int) -> Tuple[List[str], int]:
    header_row_1 = df_raw.iloc[header_row_idx]
    
    if header_row_idx + 1 >= len(df_raw):
        return _clean_column_names(header_row_1), header_row_idx + 1
    
    header_row_2 = df_raw.iloc[header_row_idx + 1]
    non_null_count = header_row_2.notna().sum()
    
    if non_null_count == 0:
        return _clean_column_names(header_row_1), header_row_idx + 1
    
    text_count = sum(1 for val in header_row_2 if pd.notna(val) and not isinstance(val, (int, float)))
    text_ratio = text_count / non_null_count if non_null_count > 0 else 0
    
    if text_ratio < 0.5:
        return _clean_column_names(header_row_1), header_row_idx + 1
    
    row1_filled = []
    last_year = None
    year_pattern = r'\b(201[9]|202[0-9]|2030)\b'
    
    for val in header_row_1:
        val_str = str(val).strip()
        if pd.notna(val) and re.search(year_pattern, val_str):
            last_year = val_str
            row1_filled.append(last_year)
        elif last_year:
            row1_filled.append(last_year)
        else:
            row1_filled.append(val_str if pd.notna(val) else "")
    
    combined_columns = []
    for i, (val1, val2) in enumerate(zip(row1_filled, header_row_2)):
        val1_clean = str(val1).strip() if val1 else ""
        val2_clean = str(val2).strip() if pd.notna(val2) else ""
        
        if 'unnamed' in val1_clean.lower() or val1_clean.lower() == 'nan':
            val1_clean = ""
        if 'unnamed' in val2_clean.lower() or val2_clean.lower() == 'nan':
            val2_clean = ""
        
        combined = f"{val1_clean} {val2_clean}".strip() if val1_clean and val2_clean else val1_clean or val2_clean or f"Col{i}"
        combined_columns.append(combined)
    
    return combined_columns, header_row_idx + 2

def _clean_column_names(columns) -> List[str]:
    cleaned = []
    year_pattern = r'\b(201[9]|202[0-9]|2030)\b'
    
    for col in columns:
        col_str = str(col).strip()
        
        if col_str.lower() in ['nan', ''] or 'unnamed' in col_str.lower():
            cleaned.append("")
            continue
        
        year_match = re.search(year_pattern, col_str)
        if year_match:
            cleaned.append(year_match.group(0))
            continue
        
        col_str = col_str.replace('İ', 'i').replace('I', 'ı')
        col_str = re.sub(r'\s+', ' ', col_str).strip()
        cleaned.append(col_str if col_str else "")
    
    return cleaned

def _deduplicate_columns(columns: List[str]) -> List[str]:
    seen = {}
    deduped = []
    for col in columns:
        col_str = str(col).strip()
        if not col_str or col_str.lower() in ['nan', 'unnamed']:
            col_str = 'Unnamed'
        if col_str in seen:
            seen[col_str] += 1
            deduped.append(f"{col_str}.{seen[col_str]}")
        else:
            seen[col_str] = 0
            deduped.append(col_str)
    return deduped

def _is_unnamed_column(col_name: str) -> bool:
    if not col_name or col_name.strip() == "":
        return True
    return str(col_name).lower() in ['unnamed', 'nan', ''] or 'unnamed' in str(col_name).lower()

def _extract_metric_name(row: pd.Series, columns: List[str]) -> Optional[str]:
    year_pattern = r'\b(201[9]|202[0-9]|2030)\b'
    
    for i in range(min(5, len(columns))):
        try:
            val = row.iloc[i]
            if pd.isna(val):
                continue
            
            val_str = str(val).strip()
            if len(val_str) == 0 or val_str.lower() == 'nan' or re.search(year_pattern, val_str):
                continue
            
            try:
                if abs(float(val)) > 100:
                    continue
            except (ValueError, TypeError):
                pass
            
            if len(val_str) <= 100:
                return val_str
        except Exception:
            continue
    
    return None

def extract_excel_chunks(excel_bytes: bytes, filename: str) -> List[DocumentChunk]:
    chunks = []
    log(f"\n📊 Extracting Excel: {filename}")
    
    try:
        xl_file = pd.ExcelFile(BytesIO(excel_bytes))
        
        for sheet_name in xl_file.sheet_names:
            try:
                df_raw = pd.read_excel(BytesIO(excel_bytes), sheet_name=sheet_name, header=None)
                df_raw.columns = _deduplicate_columns(df_raw.columns)
            except Exception:
                continue
            
            header_row_idx = _detect_header_row(df_raw) or 0
            combined_columns, data_start_row = _handle_merged_headers(df_raw, header_row_idx)
            
            try:
                df = df_raw.iloc[data_start_row:].reset_index(drop=True)
                df.columns = _deduplicate_columns(combined_columns[:len(df.columns)])
            except Exception:
                df = df_raw.iloc[header_row_idx+1:].reset_index(drop=True)
                df.columns = _clean_column_names(df_raw.iloc[header_row_idx])
            
            sheet_chunks = _process_dataframe_enriched(df, sheet_name, filename)
            chunks.extend(sheet_chunks)
    
    except Exception as e:
        log(f"   ❌ Excel error: {e}")
    
    log(f"✅ Excel extraction complete: {len(chunks)} total chunks")
    return chunks

def _process_dataframe_enriched(df: pd.DataFrame, sheet_name: str, filename: str) -> List[DocumentChunk]:
    chunks = []
    current_chunk = f"[SHEET: {sheet_name}]\n"
    has_numeric = False
    
    for idx, row in df.iterrows():
        if row.isna().all():
            continue
        
        metric_name = _extract_metric_name(row, df.columns)
        if not metric_name:
            continue
        
        row_parts = [f"Metric: {metric_name}"]
        
        for col_idx, col_name in enumerate(df.columns):
            try:
                val = row.iloc[col_idx]
                if pd.isna(val):
                    continue
                
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    has_numeric = True
                    clean_col = col_name if not _is_unnamed_column(col_name) else "Value"
                    
                    if isinstance(val, float):
                        formatted_val = f"{val:.4f}" if abs(val) < 1 and val != 0 else f"{val:.2f}"
                    else:
                        formatted_val = str(val)
                    
                    row_parts.append(f"[{clean_col}: {formatted_val}]")
            except Exception:
                continue
        
        if len(row_parts) == 1:
            continue
        
        row_text = " | ".join(row_parts) + "\n"
        
        if len(current_chunk) + len(row_text) > CHUNK_SIZE:
            if len(current_chunk) > len(f"[SHEET: {sheet_name}]\n"):
                chunks.append(DocumentChunk(
                    text=current_chunk.strip(),
                    source=filename,
                    source_type="excel",
                    metadata={"sheet": sheet_name},
                    is_numeric=has_numeric
                ))
            current_chunk = f"[SHEET: {sheet_name}]\n{row_text}"
            has_numeric = False
        else:
            current_chunk += row_text
    
    if len(current_chunk) > len(f"[SHEET: {sheet_name}]\n"):
        chunks.append(DocumentChunk(
            text=current_chunk.strip(),
            source=filename,
            source_type="excel",
            metadata={"sheet": sheet_name},
            is_numeric=has_numeric
        ))
    
    return chunks

# ============================================================================
# EMBEDDING & LLM API
# ============================================================================

def get_embedding(text: str, retries: int = 3) -> List[float]:
    for attempt in range(retries):
        try:
            response = requests.post(
                f"{KKB_BASE_URL}/embeddings",
                headers={"Authorization": f"Bearer {KKB_API_KEY}", "Content-Type": "application/json"},
                json={"model": EMBEDDING_MODEL, "input": text},
                timeout=60
            )
            response.raise_for_status()
            return response.json()["data"][0]["embedding"]
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(1)
            else:
                raise

def get_embeddings_batch_parallel(texts: List[str]) -> List[List[float]]:
    if len(texts) <= 30:
        try:
            response = requests.post(
                f"{KKB_BASE_URL}/embeddings",
                headers={"Authorization": f"Bearer {KKB_API_KEY}", "Content-Type": "application/json"},
                json={"model": EMBEDDING_MODEL, "input": texts},
                timeout=60
            )
            response.raise_for_status()
            return [item["embedding"] for item in response.json()["data"]]
        except:
            return [get_embedding(t) for t in texts]
    
    results = [None] * len(texts)
    
    def fetch_batch(start_idx, batch_texts):
        try:
            response = requests.post(
                f"{KKB_BASE_URL}/embeddings",
                headers={"Authorization": f"Bearer {KKB_API_KEY}", "Content-Type": "application/json"},
                json={"model": EMBEDDING_MODEL, "input": batch_texts},
                timeout=60
            )
            response.raise_for_status()
            return start_idx, [item["embedding"] for item in response.json()["data"]]
        except:
            return start_idx, None
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_EMBEDDING_WORKERS) as executor:
        futures = []
        for i in range(0, len(texts), 30):
            batch = texts[i:i+30]
            futures.append(executor.submit(fetch_batch, i, batch))
        
        for future in concurrent.futures.as_completed(futures):
            start_idx, embeddings = future.result()
            if embeddings:
                for j, emb in enumerate(embeddings):
                    results[start_idx + j] = emb
    
    for i, emb in enumerate(results):
        if emb is None:
            try:
                results[i] = get_embedding(texts[i])
            except:
                results[i] = [0.0] * 4096
    
    return results

def call_llm(prompt: str, max_tokens: int = 1000) -> str:
    try:
        response = requests.post(
            f"{KKB_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {KKB_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": GPT_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.1
            },
            timeout=60
        )
        
        if response.status_code != 200:
            log(f"⚠ LLM API returned status {response.status_code}")
            return "Calculation failed - API error"
        
        try:
            result = response.json()
        except json.JSONDecodeError as e:
            log(f"⚠ LLM response is not valid JSON: {e}")
            return "Calculation failed - Invalid response format"
        
        content = None
        
        if "choices" in result and len(result["choices"]) > 0:
            message = result["choices"][0].get("message", {})
            content = message.get("content")
        
        if content is None:
            content = result.get("content")
        
        if content is None:
            content = result.get("text")
        
        if content is None:
            log(f"⚠ LLM returned null content. Response keys: {result.keys()}")
            return "Calculation failed - Empty response"
        
        if not isinstance(content, str):
            log(f"⚠ LLM content is not a string: {type(content)}")
            return "Calculation failed - Invalid content type"
        
        content = content.strip()
        
        if not content:
            log(f"⚠ LLM returned empty string after stripping")
            return "Calculation failed - Empty result"
        
        return content
    
    except requests.exceptions.Timeout:
        log(f"❌ LLM request timeout")
        return "Calculation failed - Request timeout"
    
    except requests.exceptions.RequestException as e:
        log(f"❌ LLM request error: {e}")
        return "Calculation failed - Network error"
    
    except Exception as e:
        log(f"❌ LLM unexpected error: {e}")
        import traceback
        log(traceback.format_exc())
        return "Calculation failed - Unexpected error"

# ============================================================================
# SEARCH ENGINE
# ============================================================================

class SearchEngine:
    def __init__(self):
        self.reranker = None
        self._init_reranker()
    
    def _init_reranker(self):
        log(f"\n🔄 Loading reranker: {RERANKER_MODEL}")
        try:
            try:
                from FlagEmbedding import FlagReranker
                self.reranker = FlagReranker(RERANKER_MODEL, use_fp16=True)
                self.use_flag = True
            except:
                self.reranker = CrossEncoder(RERANKER_MODEL, max_length=512)
                self.use_flag = False
            log(f"✅ Reranker loaded")
        except Exception as e:
            log(f"⚠ Reranker failed: {e}")
            self.reranker = None
    
    def search(self, query: str, chunks: List[DocumentChunk], 
               chunk_embeddings: List[List[float]]) -> SearchResult:
        log(f"\n🔍 Searching {len(chunks)} chunks...")
        
        query_embedding = get_embedding(query)
        query_vec = np.array(query_embedding)
        
        similarities = []
        for i, chunk_emb in enumerate(chunk_embeddings):
            chunk_vec = np.array(chunk_emb)
            similarity = np.dot(query_vec, chunk_vec) / (
                np.linalg.norm(query_vec) * np.linalg.norm(chunk_vec)
            )
            similarities.append((i, float(similarity)))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_candidates = similarities[:COSINE_TOP_K]
        
        log(f"   ✅ Cosine similarity: {len(top_candidates)} candidates")
        
        candidates = []
        for idx, score in top_candidates:
            chunk = chunks[idx]
            candidates.append({
                "text": chunk.text,
                "source": chunk.source,
                "source_type": chunk.source_type,
                "page": chunk.page,
                "metadata": chunk.metadata,
                "cosine_score": score
            })
        
        if self.reranker:
            reranked = self._rerank(query, candidates)
        else:
            reranked = candidates[:RERANK_TOP_K]
        
        sources = []
        for r in reranked[:3]:
            src_type = r.get("source_type", "")
            src = r.get("source", "")
            
            if src_type == "pdf":
                page = r.get("page")
                sources.append(f"{src} (page {page})" if page else src)
            elif src_type == "excel":
                sheet = r.get("metadata", {}).get("sheet", "")
                sources.append(f"{src} ({sheet})" if sheet else src)
            else:
                sources.append(src[:80])
        
        avg_score = sum(r.get("rerank_score", r.get("cosine_score", 0)) for r in reranked) / len(reranked) if reranked else 0
        confidence = min(0.95, avg_score * 1.5)
        
        log(f"   🎯 Final results: {len(reranked)} chunks, confidence: {confidence:.2f}")
        
        return SearchResult(
            chunks=reranked,
            confidence=confidence,
            sources=list(set(sources))
        )
    
    def _rerank(self, query: str, candidates: List[Dict]) -> List[Dict]:
        if not self.reranker or not candidates:
            return candidates[:RERANK_TOP_K]
        
        try:
            pairs = [[query, c["text"][:RERANK_TRUNCATION]] for c in candidates]
            
            if self.use_flag:
                scores = self.reranker.compute_score(pairs, normalize=True)
                if not isinstance(scores, list):
                    scores = [scores]
            else:
                scores = self.reranker.predict(pairs)
            
            scores = sigmoid(np.array(scores))
            
            for i, candidate in enumerate(candidates):
                candidate["rerank_score"] = float(scores[i])
            
            reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
            return reranked[:RERANK_TOP_K]
        
        except Exception as e:
            log(f"   ⚠ Reranking error: {e}")
            return candidates[:RERANK_TOP_K]

# ============================================================================
# LIVE WEB AGENT
# ============================================================================

class LiveWebAgent:
    def __init__(self, base_url: str, search_engine: SearchEngine):
        self.base_url = base_url
        self.search_engine = search_engine
    
    def search(self, query: str, keywords: List[str]) -> SearchResult:
        log(f"\n🌐 LIVE WEB AGENT activated")
        log(f"   Keywords: {keywords}")
        
        target_url = self._discover_url(keywords)
        
        log(f"   🕷️ Scraping: {target_url}")
        chunks = self._scrape_live(target_url)
        
        if not chunks:
            log(f"   ❌ No web content found")
            return SearchResult(chunks=[], confidence=0.0, sources=[])
        
        log(f"   ✅ Scraped {len(chunks)} chunks")
        
        log(f"   ⚡ Embedding chunks...")
        chunk_texts = [c.text for c in chunks]
        embeddings = get_embeddings_batch_parallel(chunk_texts)
        
        return self.search_engine.search(query, chunks, embeddings)
    
    def _discover_url(self, keywords: List[str]) -> str:
        if not keywords:
            return self.base_url
        
        try:
            response = requests.get(self.base_url, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
            soup = BeautifulSoup(response.content, 'html.parser')
            
            nav_links = []
            for nav in soup.find_all(['nav', 'header', 'menu']):
                for link in nav.find_all('a', href=True):
                    href = link.get('href', '')
                    text = link.get_text(strip=True).lower()
                    if href and text:
                        full_url = urljoin(self.base_url, href)
                        if urlparse(full_url).netloc == urlparse(self.base_url).netloc:
                            nav_links.append((full_url, text, href))
            
            best_url = self.base_url
            best_score = 0
            
            for url, text, href in nav_links:
                score = 0
                for keyword in keywords:
                    kw_lower = keyword.lower()
                    if kw_lower in text.lower():
                        score += 3
                    if kw_lower in href.lower():
                        score += 2
                
                if score > best_score:
                    best_score = score
                    best_url = url
            
            if best_url != self.base_url:
                log(f"   🔗 Found: {best_url} (score: {best_score})")
            
            return best_url
        
        except Exception as e:
            log(f"   ⚠ URL discovery failed: {e}")
            return self.base_url
    
    def _scrape_live(self, url: str) -> List[DocumentChunk]:
        if CRAWL4AI_AVAILABLE:
            try:
                return asyncio.run(self._crawl4ai_scrape(url))
            except Exception as e:
                log(f"   ⚠ Crawl4AI failed: {e}")
        
        return self._requests_scrape(url)
    
    async def _crawl4ai_scrape(self, base_url: str) -> List[DocumentChunk]:
        chunks = []
        visited = set()
        to_visit = [(base_url, 0)]
        base_domain = urlparse(base_url).netloc
        start_time = time.time()
        
        browser_config = BrowserConfig(headless=True, verbose=False, 
                                      extra_args=["--disable-gpu", "--no-sandbox"])
        crawler_config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS, page_timeout=8000)
        
        async with AsyncWebCrawler(config=browser_config) as crawler:
            while to_visit and len(chunks) < 40 and (time.time() - start_time) < WEB_SCRAPE_TIMEOUT:
                current_url, depth = to_visit.pop(0)
                
                if current_url in visited or depth > 1 or urlparse(current_url).netloc != base_domain:
                    continue
                
                visited.add(current_url)
                
                try:
                    result = await crawler.arun(url=current_url, config=crawler_config)
                    if not result.success:
                        continue
                    
                    text = str(result.markdown) if result.markdown else ""
                    if len(text) < 100:
                        continue
                    
                    text_chunks = semantic_chunk_text(clean_text(text), chunk_size=1200, chunk_overlap=300)
                    for chunk_text in text_chunks:
                        chunks.append(DocumentChunk(
                            text=chunk_text,
                            source=current_url,
                            source_type="web",
                            metadata={"method": "crawl4ai"}
                        ))
                    
                    if depth < 1 and result.links:
                        for link in result.links.get('internal', [])[:10]:
                            if link.get('href'):
                                full_url = urljoin(current_url, link['href']).split('#')[0]
                                if full_url not in visited:
                                    to_visit.append((full_url, depth + 1))
                    
                    await asyncio.sleep(0.2)
                except:
                    continue
        
        return chunks
    
    def _requests_scrape(self, url: str) -> List[DocumentChunk]:
        chunks = []
        visited = set()
        to_visit = [(url, 0)]
        base_domain = urlparse(url).netloc
        start_time = time.time()
        
        while to_visit and len(chunks) < 40 and (time.time() - start_time) < WEB_SCRAPE_TIMEOUT:
            current_url, depth = to_visit.pop(0)
            
            if current_url in visited or depth > 1 or urlparse(current_url).netloc != base_domain:
                continue
            
            visited.add(current_url)
            
            try:
                resp = requests.get(current_url, timeout=8, headers={'User-Agent': 'Mozilla/5.0'})
                resp.raise_for_status()
                soup = BeautifulSoup(resp.content, 'html.parser')
                
                for tag in soup(["script", "style", "nav", "footer", "header"]):
                    tag.decompose()
                
                text = clean_text(soup.get_text(separator=' ', strip=True))
                if len(text) >= 100:
                    text_chunks = semantic_chunk_text(text, chunk_size=1200, chunk_overlap=300)
                    for chunk_text in text_chunks:
                        chunks.append(DocumentChunk(
                            text=chunk_text,
                            source=current_url,
                            source_type="web",
                            metadata={"method": "requests"}
                        ))
                
                if depth < 1:
                    for link in soup.find_all('a', href=True, limit=10):
                        full_url = urljoin(current_url, link['href']).split('#')[0]
                        if urlparse(full_url).netloc == base_domain and full_url not in visited:
                            to_visit.append((full_url, depth + 1))
                
                time.sleep(0.2)
            except:
                continue
        
        return chunks

# ============================================================================
# SEMANTIC ROUTER
# ============================================================================

class SemanticRouter:
    def route(self, question: str, question_metadata: Dict) -> RoutingDecision:
        log(f"\n🧭 ROUTER: Analyzing question...")
        
        qtype = question_metadata.get("questionType", "text")
        
        prompt = f"""You are a RAG routing expert. Analyze the question and select the best data source.

**DATA SOURCES:**
- **EXCEL**: Numerical metrics, KPIs, rates, totals, statistics (emissions, energy, water, employee data, yearly numbers)
- **PDF**: Strategic documents (vision, mission, policies, CEO message, board members, textual information)
- **WEB**: Current information (campaigns, news, products, services, latest updates)

**QUESTION:** {question}
**QUESTION TYPE:** {qtype}

**ROUTING RULES:**
1. If question asks "how much", "how many", "rate", "total", "percentage", "change", or contains numbers → **EXCEL**
2. If question asks "current", "latest", "campaign", "news", "today" → **WEB**
3. If question asks "vision", "policy", "strategy", "who is", "board" → **PDF**
4. If question type is "numeric" → **EXCEL**

**RETURN ONLY JSON:**
{{
  "target_source": "excel" | "pdf" | "web",
  "confidence": 0.85,
  "reasoning": "Brief reason",
  "keywords": ["keyword1", "keyword2"],
  "is_numeric": true/false,
  "is_temporal": true/false
}}"""
        
        try:
            response = call_llm(prompt, max_tokens=300)
            
            if "Calculation failed" in response or not response:
                log(f"   ⚠ Router LLM failed, defaulting to PDF")
                return RoutingDecision(
                    target_source="pdf",
                    confidence=0.5,
                    reasoning="Fallback (LLM error)",
                    keywords=[],
                    is_numeric=False,
                    is_temporal=False
                )
            
            response = re.sub(r'```json\s*', '', response, flags=re.IGNORECASE)
            response = re.sub(r'```', '', response).strip()
            
            json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response)
            if json_match:
                response = json_match.group(0)
            
            parsed = json.loads(response)
            
            decision = RoutingDecision(
                target_source=parsed.get("target_source", "pdf"),
                confidence=float(parsed.get("confidence", 0.6)),
                reasoning=parsed.get("reasoning", "LLM routing"),
                keywords=parsed.get("keywords", []),
                is_numeric=parsed.get("is_numeric", False),
                is_temporal=parsed.get("is_temporal", False)
            )
            
            log(f"   ✅ Route: {decision.target_source.upper()} (conf: {decision.confidence:.2f})")
            log(f"   📌 Keywords: {decision.keywords}")
            
            return decision
        
        except Exception as e:
            log(f"   ⚠ Router failed: {e}, defaulting to PDF")
            return RoutingDecision(
                target_source="pdf",
                confidence=0.5,
                reasoning="Fallback",
                keywords=[],
                is_numeric=False,
                is_temporal=False
            )

# ============================================================================
# AGENTIC PIPELINE
# ============================================================================

class AgenticPipeline:
    def __init__(self, pdf_chunks: List[DocumentChunk], pdf_embeddings: List[List[float]],
                 excel_chunks: List[DocumentChunk], excel_embeddings: List[List[float]],
                 web_base_url: str, search_engine: SearchEngine):
        
        self.pdf_chunks = pdf_chunks
        self.pdf_embeddings = pdf_embeddings
        self.excel_chunks = excel_chunks
        self.excel_embeddings = excel_embeddings
        
        self.search_engine = search_engine
        self.router = SemanticRouter()
        self.live_web_agent = LiveWebAgent(web_base_url, search_engine)
    
    def execute(self, question: str, question_data: Dict) -> AnswerResult:
        qid = question_data.get("questionId", "unknown")
        
        log(f"\n{'='*80}")
        log(f"❓ QUESTION [{qid}]: {question}")
        log(f"{'='*80}")
        
        routing_decision = self.router.route(question, question_data)
        primary_source = routing_decision.target_source
        
        search_result, source_used = self._execute_primary_search(
            question, routing_decision, primary_source
        )
        
        should_fallback = False
        fallback_reason = ""
        
        if primary_source == "web":
            if search_result.confidence < WEB_CONFIDENCE_THRESHOLD:
                should_fallback = True
                fallback_reason = f"Web confidence too low ({search_result.confidence:.2f})"
            elif not search_result.chunks:
                should_fallback = True
                fallback_reason = "Web returned no chunks"
        
        elif primary_source == "excel":
            if search_result.confidence < EXCEL_CONFIDENCE_THRESHOLD:
                should_fallback = True
                fallback_reason = f"Excel confidence too low ({search_result.confidence:.2f})"
            elif not search_result.chunks:
                should_fallback = True
                fallback_reason = "Excel returned no chunks"
        
        if should_fallback and primary_source != "pdf":
            log(f"\n⚠️ FALLBACK: {fallback_reason}")
            log(f"   🔄 Switching to PDF...")
            
            search_result = self.search_engine.search(
                question, self.pdf_chunks, self.pdf_embeddings
            )
            source_used = "PDF (fallback)"
            log(f"   ✅ PDF fallback: conf={search_result.confidence:.2f}")
        
        if not search_result.chunks:
            return AnswerResult(qid, None, 0.0, [], "No data found", source_used)
        
        context = self._build_context(search_result.chunks)
        qtype = question_data.get("questionType", "text")
        
        log(f"\n🤖 LLM generating answer...")
        
        use_calculation_engine = (
            primary_source == "excel" or 
            routing_decision.is_numeric or 
            qtype == "numeric"
        )
        
        final_answer = self._generate_answer(
            question, question_data, context, qtype, 
            primary_source, use_calculation_engine
        )
        
        is_valid, msg, adj_conf = self._validate(
            question, final_answer, search_result.sources, search_result.confidence
        )
        
        log(f"\n{'='*80}")
        log(f"📊 RESULT [{qid}]: {final_answer if is_valid else 'NO ANSWER'}")
        log(f"🎯 Source: {source_used} | Confidence: {adj_conf:.2f}")
        log(f"{'='*80}\n")
        
        return AnswerResult(
            question_id=qid,
            answer=final_answer if is_valid else None,
            confidence=adj_conf,
            sources=search_result.sources,
            reasoning=f"{msg} | {routing_decision.reasoning}",
            source_used=source_used
        )
    
    def _execute_primary_search(self, question: str, routing_decision: RoutingDecision, 
                               primary_source: str) -> Tuple[SearchResult, str]:
        
        if primary_source == "excel":
            log(f"\n📊 Searching EXCEL...")
            search_result = self.search_engine.search(
                question, self.excel_chunks, self.excel_embeddings
            )
            source_used = "EXCEL"
        
        elif primary_source == "web":
            log(f"\n🌐 Activating WEB AGENT...")
            search_result = self.live_web_agent.search(question, routing_decision.keywords)
            source_used = "WEB"
        
        else:
            log(f"\n📄 Searching PDF...")
            search_result = self.search_engine.search(
                question, self.pdf_chunks, self.pdf_embeddings
            )
            source_used = "PDF"
        
        return search_result, source_used
    
    def _build_context(self, chunks: List[Dict]) -> str:
        context_parts = []
        for c in chunks[:8]:
            text = clean_text(c["text"])
            source_type = c.get("source_type", "DOC").upper()
            context_parts.append(f"[{source_type}] {text}")
        return "\n---\n".join(context_parts)
    
    def _generate_answer(self, question: str, question_data: Dict, context: str, 
                        qtype: str, source_type: str, use_calculation_engine: bool) -> str:
        
        if use_calculation_engine:
            prompt = self._build_excel_calculation_prompt(question, context)
        elif qtype == "multiChoice":
            prompt = self._build_multichoice_prompt(question, question_data.get("answers", []), context)
        elif qtype == "singleChoice":
            prompt = self._build_singlechoice_prompt(question, question_data.get("answers", []), context)
        else:
            if source_type == "web":
                prompt = self._build_web_prompt(question, context)
            else:
                prompt = self._build_pdf_analyst_prompt(question, context)
        
        answer = call_llm(prompt, max_tokens=1200)
        
        if "Calculation failed" in answer:
            log(f"   ⚠ LLM calculation failed")
            return "Information not available"
        
        return self._postprocess_answer(answer, qtype)
    
    def _build_excel_calculation_prompt(self, question: str, context: str) -> str:
        return f"""You are an EXPERT DATA ANALYST and CALCULATOR. Your task is to perform EXPLICIT CALCULATIONS and provide INTELLIGENT INTERPRETATIONS.

**QUESTION:** {question}

**CONTEXT (Excel Tables):**
{context}

**⚠️ MANDATORY 5-STEP PROCESS:**

**STEP 1: IDENTIFY THE QUESTION TYPE**

Determine what type of calculation is needed:

A) **SIMPLE RATIO/PERCENTAGE** (e.g., "What is the female employee ratio?")
   → Formula: (Part / Total) × 100

B) **CHANGE RATE / GROWTH RATE** (e.g., "What is the change rate between 2022 and 2023?")
   → Formula: ((Value_New - Value_Old) / Value_Old) × 100
   → Keywords: "change", "growth", "increase", "decrease", "değişim", "artış", "azalış"

C) **SIMPLE VALUE EXTRACTION** (e.g., "What is the total in 2023?")
   → No calculation needed, just find the value

D) **SUM/AGGREGATION** (e.g., "Total across all categories")
   → Formula: Sum of components

**STEP 2: LOCATE THE VALUES**

Based on the question type, find the required values in the context:

For RATIO:
- Find the NUMERATOR (e.g., "Female Employees [2023]")
- Find the DENOMINATOR (e.g., "Total Employees [2023]")

For CHANGE RATE:
- Find the OLD VALUE (earlier year, e.g., [2022])
- Find the NEW VALUE (later year, e.g., [2023])

**CRITICAL:** Only use values from the EXACT years mentioned in the question.

**Example Context Parsing:**
```
Metric: Scope 1 Emissions | [2022: 5000] | [2023: 4500]
```

If question asks "What is the change rate from 2022 to 2023?":
- Old Value = 5000 (from 2022)
- New Value = 4500 (from 2023)

**STEP 3: SELECT AND APPLY FORMULA**

Apply the appropriate formula:

**For CHANGE RATE:**
```
Formula: ((New - Old) / Old) × 100

Example:
Old (2022): 5000
New (2023): 4500
Calculation: ((4500 - 5000) / 5000) × 100
           = (-500 / 5000) × 100
           = -0.10 × 100
           = -10%
```

**For RATIO:**
```
Formula: (Part / Total) × 100

Example:
Female Employees: 450
Total Employees: 1000
Calculation: (450 / 1000) × 100
           = 0.45 × 100
           = 45%
```

**STEP 4: INTERPRET THE RESULT**

Provide a brief interpretation:

**For NEGATIVE change rates:**
- "This represents a *significant decrease* of X%, indicating..."
- "The metric dropped by X%, suggesting..."

**For POSITIVE change rates:**
- "This shows a *notable increase* of X%, demonstrating..."
- "The metric grew by X%, reflecting..."

**For RATIOS:**
- "This indicates that X% of the total consists of..."
- "The proportion stands at X%, which means..."

**STEP 5: FINAL ANSWER**

Format your complete response:
```
ANALYSIS:
Question Type: [Change Rate / Ratio / etc.]
Values Found:
  - Old/Part: [value] ([year/category])
  - New/Total: [value] ([year/category])

CALCULATION:
Formula: [formula]
Step-by-step:
  [show calculation]

Result: [number]%

INTERPRETATION:
[1-2 sentences explaining the significance]

FINAL ANSWER: [number]%
```

**🚫 CRITICAL RULES:**

1. **NEVER** look for pre-calculated percentages or rates
2. **ALWAYS** find raw values and compute manually
3. **ALWAYS** show your calculation step-by-step
4. **ALWAYS** include an interpretation
5. **ONLY** use values from the requested years
6. If a value is missing, state "Data not found for [component]"

**NOW ANALYZE AND CALCULATE:**"""
    
    def _build_pdf_analyst_prompt(self, question: str, context: str) -> str:
        return f"""You are a CORPORATE ANALYST. Your role is to extract information from documents and explain its SIGNIFICANCE.

**QUESTION:** {question}

**CONTEXT (PDF Documents):**
{context}

**INSTRUCTIONS:**

1. **EXTRACT:** Find the relevant information from the documents
2. **SUMMARIZE:** Condense the key points (2-3 sentences max)
3. **EXPLAIN:** Clarify the *significance* or *implications* of this information

**RULES:**
- Do NOT just copy text verbatim
- Do NOT list raw facts without context
- DO provide insight and interpretation
- DO explain "why this matters" or "what this means"

**FORMAT:**
[Direct answer in 2-3 sentences, including brief interpretation]

**EXAMPLE:**

Question: "Who is the CEO?"
Bad: "John Doe is the CEO."
Good: "John Doe serves as CEO, bringing 20 years of industry experience. Under his leadership, the company has focused on sustainability initiatives."

**NOW ANSWER:**"""
    
    def _build_web_prompt(self, question: str, context: str) -> str:
        return f"""You are a NEWS REPORTER providing current information.

QUESTION: {question}

CONTEXT (Web):
{context}

Provide up-to-date information concisely (2-3 sentences).

ANSWER:"""
    
    def _build_multichoice_prompt(self, question: str, answers: List[Dict], context: str) -> str:
        options = "\n".join([f"{a.get('answerId')}) {a.get('answerDescription')}" for a in answers])
        return f"""MULTI-CHOICE question. Multiple answers may be correct.

QUESTION: {question}

OPTIONS:
{options}

CONTEXT:
{context}

Check each option. Return correct ones (e.g., "A, C").

ANSWER:"""
    
    def _build_singlechoice_prompt(self, question: str, answers: List[Dict], context: str) -> str:
        choices = "\n".join([f"{a.get('answerId')}) {a.get('answerDescription')}" for a in answers])
        return f"""SINGLE-CHOICE question.

QUESTION: {question}

CHOICES:
{choices}

CONTEXT:
{context}

Select the best match.

ANSWER:"""
    
    def _postprocess_answer(self, answer: str, qtype: str) -> str:
        if not answer or len(answer.strip()) < 2:
            return "Information not found"
        
        answer = answer.strip()
        
        if "FINAL ANSWER:" in answer:
            final_match = re.search(r'FINAL ANSWER:\s*(.+?)(?:\n|$)', answer, re.IGNORECASE)
            if final_match:
                answer = final_match.group(1).strip()
        
        if "INTERPRETATION:" in answer:
            parts = answer.split("INTERPRETATION:")
            if len(parts) == 2:
                final = parts[0].strip()
                interpretation = parts[1].strip()
                
                if "FINAL ANSWER:" in final:
                    result_match = re.search(r'FINAL ANSWER:\s*(.+)', final)
                    if result_match:
                        result = result_match.group(1).strip()
                        return f"{result} ({interpretation})"
        
        if qtype == "multiChoice":
            answer = re.sub(r'^(ANSWER:|CEVAP:)\s*', '', answer, flags=re.IGNORECASE)
            answer = re.sub(r'[^A-Za-z,\s]', '', answer)
            if ',' in answer or ' ' in answer:
                options = re.split(r'[,\s]+', answer)
                options = sorted(list(set([opt.strip().upper() for opt in options if opt.strip()])))
                answer = ", ".join(options)
        else:
            answer = re.sub(r'^(ANSWER:|CEVAP:|RESULT:)\s*', '', answer, flags=re.IGNORECASE)
        
        return answer.strip()
    
    def _validate(self, question: str, answer: str, sources: List[str], 
                  confidence: float) -> Tuple[bool, str, float]:
        issues = []
        adjusted_conf = confidence
        
        if not answer or len(str(answer).strip()) < 2:
            return False, "No answer", 0.0
        
        failure_patterns = [
            "not found", "bulunamadı", "bilgi yok", "no information",
            "cannot find", "unable to locate", "mevcut değil",
            "information not available", "calculation failed"
        ]
        
        answer_lower = str(answer).lower()
        if any(pattern in answer_lower for pattern in failure_patterns):
            if len(answer) < 50:
                return False, "Information not found", 0.0
            issues.append("Uncertain")
            adjusted_conf *= 0.7
        
        if not sources:
            issues.append("No sources")
            adjusted_conf *= 0.8
        
        if confidence < 0.10:
            issues.append("Low confidence")
            adjusted_conf *= 0.9
        
        is_valid = len(issues) == 0 or adjusted_conf >= 0.10
        return is_valid, " | ".join(issues) if issues else "Valid", adjusted_conf

# ============================================================================
# GREENDEKS API
# ============================================================================

class GreendeksAPI:
    def __init__(self):
        self.pdf_chunks: List[DocumentChunk] = []
        self.pdf_embeddings: List[List[float]] = []
        self.excel_chunks: List[DocumentChunk] = []
        self.excel_embeddings: List[List[float]] = []
        self.web_base_url: str = ""
        self.search_engine: Optional[SearchEngine] = None
        self.pipeline: Optional[AgenticPipeline] = None
    
    def process_documents(self, pdf_bytes, pdf_name, excel_bytes, excel_name, 
                         web_url, progress_callback=None):
        log("\n🚀 GREENDEKS PRODUCTION RAG")
        log("   ✅ Crash-proof LLM calls")
        log("   ✅ Change rate calculation")
        log("   ✅ Intelligent interpretation")
        log("="*80)
        
        self.web_base_url = web_url
        
        if progress_callback: progress_callback(5, "Extracting PDF")
        self.pdf_chunks = extract_pdf_chunks(pdf_bytes, pdf_name)
        
        if progress_callback: progress_callback(30, "Extracting Excel")
        self.excel_chunks = extract_excel_chunks(excel_bytes, excel_name)
        
        log(f"\n📦 Extraction Complete:")
        log(f"   📄 PDF: {len(self.pdf_chunks)} chunks")
        log(f"   📊 Excel: {len(self.excel_chunks)} chunks")
        
        if progress_callback: progress_callback(45, "Embedding PDF")
        self.pdf_embeddings = get_embeddings_batch_parallel([c.text for c in self.pdf_chunks])
        
        if progress_callback: progress_callback(70, "Embedding Excel")
        self.excel_embeddings = get_embeddings_batch_parallel([c.text for c in self.excel_chunks])
        
        if progress_callback: progress_callback(90, "Initializing")
        self.search_engine = SearchEngine()
        
        self.pipeline = AgenticPipeline(
            pdf_chunks=self.pdf_chunks,
            pdf_embeddings=self.pdf_embeddings,
            excel_chunks=self.excel_chunks,
            excel_embeddings=self.excel_embeddings,
            web_base_url=self.web_base_url,
            search_engine=self.search_engine
        )
        
        if progress_callback: progress_callback(95, "Ready")
        
        log(f"\n✅ SYSTEM READY")
        log("="*80)
        
        return {
            "status": "success",
            "pdf_chunks": len(self.pdf_chunks),
            "excel_chunks": len(self.excel_chunks)
        }
    
    def answer_questions(self, questions: List[Dict], progress_callback=None) -> List[Dict]:
        results = []
        log(f"\n💬 Processing {len(questions)} questions")
        log("="*80)
        
        for idx, q in enumerate(questions):
            try:
                res = self.pipeline.execute(q.get("questionDescription", ""), q)
                
                results.append({
                    "questionId": res.question_id,
                    "answer": res.answer,
                    "confidence": res.confidence,
                    "sources": res.sources,
                    "status": "success" if res.answer else "not_found",
                    "routing_info": f"{res.source_used} | {res.reasoning}"
                })
                
            except Exception as e:
                log(f"❌ [{q.get('questionId')}] Error: {e}")
                import traceback
                log(traceback.format_exc())
                results.append({
                    "questionId": q.get("questionId"),
                    "status": "error",
                    "error": str(e)
                })
            
            if progress_callback:
                progress_callback(
                    min(99, 95 + int((idx+1)/len(questions)*5)),
                    f"{idx+1}/{len(questions)}"
                )
        
        log(f"\n✅ Complete")
        log("="*80)
        return results

def load_questions_from_file(file_bytes: bytes, filename: str) -> List[Dict]:
    try:
        if filename.endswith('.json'):
            data = json.loads(file_bytes.decode('utf-8'))
            return data.get("questions", data) if isinstance(data, dict) else data
        elif filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(BytesIO(file_bytes))
            questions = []
            for _, row in df.iterrows():
                q = {
                    "questionId": str(row.get('questionId', '')),
                    "questionDescription": str(row.get('questionDescription', '')),
                    "questionType": str(row.get('questionType', 'text'))
                }
                if 'answers' in row and pd.notna(row['answers']):
                    try:
                        q['answers'] = json.loads(row['answers'])
                    except:
                        pass
                if q["questionDescription"]:
                    questions.append(q)
            return questions
    except Exception as e:
        log(f"❌ File load error: {e}")
        return []