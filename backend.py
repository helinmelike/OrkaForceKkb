import os
import json
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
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
from collections import Counter
import string

try:
    from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
    CRAWL4AI_AVAILABLE = True
except ImportError:
    CRAWL4AI_AVAILABLE = False
    print("⚠ Crawl4AI not available")

from sentence_transformers import CrossEncoder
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
COSINE_TOP_K = 30
RERANK_TOP_K = 8
RERANK_TRUNCATION = 400
RERANKER_MODEL = "BAAI/bge-reranker-base"
WEB_SCRAPE_TIMEOUT = 20
MAX_EMBEDDING_WORKERS = 4

# Fallback thresholds
WEB_CONFIDENCE_THRESHOLD = 0.5
EXCEL_CONFIDENCE_THRESHOLD = 0.3
PDF_CONFIDENCE_THRESHOLD = 0.3
LOW_SCORE_THRESHOLD = 0.15  # If both PDF and Excel below this, try web

def log(msg):
    print(msg, file=sys.stderr, flush=True)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# ============================================================================
# KEYWORD EXTRACTION UTILITY
# ============================================================================

def extract_keywords_from_text(text: str, top_n: int = 10) -> List[str]:
    """Extract important keywords from text using frequency analysis (INCLUDES YEARS AND NUMBERS)"""
    
    turkish_stop_words = {
        'bir', 'bu', 'şu', 've', 'veya', 'ile', 'için', 'gibi', 'kadar', 
        'daha', 'çok', 'az', 'en', 'da', 'de', 'ta', 'te', 'den', 'dan',
        'ne', 'nedir', 'nasıl', 'niçin', 'neden', 'kim', 'kime', 'nerede',
        'var', 'yok', 'olan', 'olarak', 'ise', 'eğer', 'ancak', 'fakat',
        'ama', 'lakin', 'ya', 'hem', 'ki', 'mi', 'mu', 'mü', 'mı',
        'the', 'is', 'at', 'which', 'on', 'and', 'or', 'of', 'to', 'in',
        'a', 'an', 'as', 'by', 'for', 'from', 'has', 'he', 'it', 'its',
        'that', 'this', 'was', 'will', 'with', 'are', 'be', 'been', 'but',
        'can', 'could', 'do', 'does', 'did', 'have', 'had', 'may', 'might',
        'must', 'shall', 'should', 'would', 'not', 'no', 'yes'
    }
    
    text = text.lower()
    text = ''.join(char if char not in string.punctuation else ' ' for char in text)
    words = text.split()
    
    filtered_words = []
    year_pattern = r'^(201[9]|202[0-9]|2030)$'  # Match years 2019-2030
    
    for word in words:
        # Skip if too short
        if len(word) <= 2:
            continue
        
        # Skip stop words
        if word in turkish_stop_words:
            continue
        
        # ✅ KEEP YEARS (2019-2030)
        if re.match(year_pattern, word):
            filtered_words.append(word)
            continue
        
        # ✅ KEEP ALPHANUMERIC words (e.g., "kapsam1", "scope2")
        if word.isalnum() and not word.isdigit():
            filtered_words.append(word)
            continue
        
        # ✅ KEEP PURE ALPHABETIC words
        if word.isalpha():
            filtered_words.append(word)
            continue
    
    if not filtered_words:
        return []
    
    word_freq = Counter(filtered_words)
    top_words = [word for word, count in word_freq.most_common(top_n)]
    
    return top_words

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
    keywords: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        """Extract keywords after initialization"""
        if not self.keywords:
            self.keywords = extract_keywords_from_text(self.text, top_n=15)

@dataclass
class RoutingDecision:
    target_source: str
    confidence: float
    reasoning: str
    keywords: List[str]
    is_numeric: bool
    is_temporal: bool
    suggested_url: Optional[str] = None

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
# PDF EXTRACTION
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

# ============================================================================
# EXCEL EXTRACTION - HELPER FUNCTIONS
# ============================================================================

def _detect_header_row(df_raw: pd.DataFrame, max_rows: int = 20) -> Optional[int]:
    """Header detection with heuristics"""
    log(f"      🔍 Header detection... İlk {min(max_rows, len(df_raw))} satır taranıyor")
    
    best_score = 0
    best_row_idx = None
    
    header_keywords = ['yıl', 'year', 'tarih', 'date', 'ad', 'name', 'kod', 'code', 
                      'kategori', 'category', 'tip', 'type', 'durum', 'status',
                      'metrik', 'metric', 'değer', 'value', 'kapsam', 'scope']
    
    for row_idx in range(min(max_rows, len(df_raw))):
        row = df_raw.iloc[row_idx]
        
        if row.isna().all():
            continue
        
        non_null_cells = row.notna().sum()
        if non_null_cells == 0:
            continue
        
        string_cells = 0
        for val in row:
            if pd.notna(val):
                if isinstance(val, str):
                    string_cells += 1
                elif not isinstance(val, (int, float, bool)):
                    string_cells += 1
        
        string_density = string_cells / non_null_cells if non_null_cells > 0 else 0
        
        keyword_bonus = 0
        for val in row:
            if pd.notna(val) and isinstance(val, str):
                val_lower = str(val).lower()
                if any(keyword in val_lower for keyword in header_keywords):
                    keyword_bonus = 0.1
                    break
        
        score = string_density + keyword_bonus
        
        if score > best_score:
            best_score = score
            best_row_idx = row_idx
    
    if best_score > 0.3:
        log(f"      ✅ Header detected: Row {best_row_idx} (score: {best_score:.2f})")
        return best_row_idx
    
    log(f"      ⚠ Header bulunamadı, row 0 kullanılacak")
    return None

def _clean_column_names(columns) -> List[str]:
    """Clean column names"""
    cleaned = []
    year_pattern = r'\b(201[9]|202[0-9]|2030)\b'
    
    for col in columns:
        col_str = str(col).strip()
        
        if 'unnamed' in col_str.lower() or col_str.lower() == 'nan':
            cleaned.append("")
        else:
            year_match = re.search(year_pattern, col_str)
            if year_match:
                cleaned.append(year_match.group(0))
            else:
                cleaned.append(col_str)
    
    return cleaned

def _is_unnamed_column(col_name: str) -> bool:
    """Check if column is unnamed/invalid"""
    if not col_name or col_name.strip() == "":
        return True
    col_lower = str(col_name).lower()
    return 'unnamed' in col_lower or col_lower == 'nan'

def _extract_metric_name(row: pd.Series, columns: List[str]) -> Optional[str]:
    """Extract metric/label name from first text column"""
    year_pattern = r'\b(201[9]|202[0-9]|2030)\b'
    
    for i in range(min(5, len(columns))):
        try:
            col_name = columns[i]
            val = row.iloc[i] if hasattr(row, 'iloc') else row[col_name]
            
            if pd.isna(val):
                continue
            
            val_str = str(val).strip()
            
            if len(val_str) == 0 or val_str.lower() == 'nan':
                continue
            
            if re.search(year_pattern, val_str):
                continue
            
            try:
                float_val = float(val)
                if abs(float_val) > 100:
                    continue
            except (ValueError, TypeError):
                pass
            
            return val_str
            
        except Exception:
            continue
    
    return None

def _process_dataframe_rows(df: pd.DataFrame, sheet_name: str, filename: str, 
                            header_row_idx: int, df_raw: pd.DataFrame = None) -> List[DocumentChunk]:
    """Process DataFrame rows with year detection"""
    chunks = []
    
    year_pattern = r'\b(201[9]|202[0-9]|2030)\b'
    year_columns = {}
    
    if df_raw is not None and header_row_idx < len(df_raw):
        header_row = df_raw.iloc[header_row_idx]
        
        for col_idx, val in enumerate(header_row):
            if pd.notna(val):
                val_str = str(val).strip()
                year_match = re.search(year_pattern, val_str)
                if year_match:
                    year = year_match.group(0)
                    year_columns[col_idx] = year
    
    if not year_columns and df_raw is not None:
        for check_row_idx in range(min(3, len(df_raw))):
            if check_row_idx == header_row_idx:
                continue
            
            check_row = df_raw.iloc[check_row_idx]
            for col_idx, val in enumerate(check_row):
                if pd.notna(val) and col_idx not in year_columns:
                    val_str = str(val).strip()
                    year_match = re.search(year_pattern, val_str)
                    if year_match:
                        year = year_match.group(0)
                        year_columns[col_idx] = year
    
    if not year_columns:
        numeric_col_indices = []
        for col_idx, col_name in enumerate(df.columns):
            if _is_unnamed_column(col_name) or col_idx > 0:
                if len(df) > 0:
                    val = df.iloc[0, col_idx]
                    if pd.notna(val) and isinstance(val, (int, float)):
                        numeric_col_indices.append(col_idx)
        
        if len(numeric_col_indices) >= 2:
            current_year = 2023
            for i, col_idx in enumerate(reversed(numeric_col_indices)):
                year = current_year - i
                if 2019 <= year <= 2030:
                    year_columns[col_idx] = str(year)
    
    current_chunk = f"[SHEET: {sheet_name}]\n"
    has_numeric = False
    processed_rows = 0
    skipped_rows = 0
    
    for idx, row in df.iterrows():
        if row.isna().all():
            skipped_rows += 1
            continue
        
        metric_name = _extract_metric_name(row, df.columns)
        if not metric_name:
            skipped_rows += 1
            continue
        
        row_parts = [f"Metrik: {metric_name}"]
        numeric_count = 0
        
        for col_idx, col_name in enumerate(df.columns):
            try:
                val = row.iloc[col_idx] if hasattr(row, 'iloc') else row[col_name]
                
                if pd.notna(val) and isinstance(val, (int, float)) and not isinstance(val, bool):
                    has_numeric = True
                    numeric_count += 1
                    
                    if isinstance(val, float):
                        if abs(val) < 0.01 and val != 0:
                            formatted = f"{val:.6f}"
                        elif abs(val) < 1 and val != 0:
                            formatted = f"{val:.4f}"
                        elif abs(val) < 100:
                            formatted = f"{val:.2f}"
                        else:
                            formatted = f"{val:,.2f}"
                    else:
                        formatted = f"{val:,}"
                    
                    if col_idx in year_columns:
                        year = year_columns[col_idx]
                        row_parts.append(f"{year}: {formatted}")
                    elif not _is_unnamed_column(col_name):
                        row_parts.append(f"[{col_name}: {formatted}]")
                    else:
                        row_parts.append(f"[Değer: {formatted}]")
            except:
                continue
        
        if len(row_parts) == 1:
            skipped_rows += 1
            continue
        
        row_text = " | ".join(row_parts) + "\n"
        processed_rows += 1
        
        if len(current_chunk) + len(row_text) > CHUNK_SIZE:
            if len(current_chunk) > len(f"[SHEET: {sheet_name}]\n"):
                chunks.append(DocumentChunk(
                    text=current_chunk.strip(),
                    source=filename,
                    source_type="excel",
                    metadata={
                        "sheet": sheet_name,
                        "header_row": header_row_idx,
                        "rows_processed": processed_rows
                    },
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
            metadata={
                "sheet": sheet_name,
                "header_row": header_row_idx,
                "rows_processed": processed_rows
            },
            is_numeric=has_numeric
        ))
    
    log(f"      ✅ Processed {processed_rows} rows")
    return chunks

def _process_raw_dataframe(df_raw: pd.DataFrame, sheet_name: str, filename: str) -> List[DocumentChunk]:
    """Fallback - Process raw DataFrame"""
    chunks = []
    current_chunk = f"[SHEET: {sheet_name}]\n"
    has_numeric = False
    processed_rows = 0
    
    for row_idx in range(len(df_raw)):
        row = df_raw.iloc[row_idx]
        
        if row.isna().all():
            continue
        
        metric_name = None
        numeric_values = []
        
        for col_idx in range(len(row)):
            val = row.iloc[col_idx]
            
            if pd.isna(val):
                continue
            
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                numeric_values.append((col_idx, val))
            elif metric_name is None:
                val_str = str(val).strip()
                if len(val_str) > 0 and val_str.lower() != 'nan':
                    metric_name = val_str
        
        if not metric_name or len(numeric_values) == 0:
            continue
        
        row_parts = [f"Metrik: {metric_name}"]
        for col_idx, val in numeric_values:
            if isinstance(val, float):
                if abs(val) < 0.01 and val != 0:
                    formatted = f"{val:.6f}"
                elif abs(val) < 1:
                    formatted = f"{val:.4f}"
                else:
                    formatted = f"{val:.2f}"
            else:
                formatted = str(val)
            
            row_parts.append(f"[Col{col_idx}: {formatted}]")
            has_numeric = True
        
        row_text = " | ".join(row_parts) + "\n"
        processed_rows += 1
        
        if len(current_chunk) + len(row_text) > CHUNK_SIZE:
            if len(current_chunk) > len(f"[SHEET: {sheet_name}]\n"):
                chunks.append(DocumentChunk(
                    text=current_chunk.strip(),
                    source=filename,
                    source_type="excel",
                    metadata={
                        "sheet": sheet_name,
                        "processing_mode": "raw_fallback"
                    },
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
            metadata={
                "sheet": sheet_name,
                "processing_mode": "raw_fallback"
            },
            is_numeric=has_numeric
        ))
    
    log(f"      ✅ RAW mode: {processed_rows} rows")
    return chunks

def extract_excel_chunks(excel_bytes: bytes, filename: str) -> List[DocumentChunk]:
    """Two-stage Excel extraction"""
    chunks = []
    log(f"\n📊 Extracting Excel: {filename}")
    
    try:
        xl_file = pd.ExcelFile(BytesIO(excel_bytes))
        total_sheets = len(xl_file.sheet_names)
        log(f"   📄 Found {total_sheets} sheets: {xl_file.sheet_names}")
        
        for sheet_idx, sheet_name in enumerate(xl_file.sheet_names):
            log(f"\n   📑 Sheet {sheet_idx+1}/{total_sheets}: '{sheet_name}'")
            
            sheet_chunks = []
            
            try:
                df_raw = pd.read_excel(BytesIO(excel_bytes), sheet_name=sheet_name, header=None)
                
                header_row_idx = _detect_header_row(df_raw)
                
                if header_row_idx is not None:
                    df = pd.read_excel(BytesIO(excel_bytes), sheet_name=sheet_name, header=header_row_idx)
                else:
                    df = pd.read_excel(BytesIO(excel_bytes), sheet_name=sheet_name, header=0)
                    header_row_idx = 0
                
                df.columns = _clean_column_names(df.columns)
                
                sheet_chunks = _process_dataframe_rows(df, sheet_name, filename, header_row_idx, df_raw)
                
            except Exception as e:
                log(f"      ⚠ Method 1 failed: {e}")
                sheet_chunks = []
            
            if len(sheet_chunks) == 0:
                log(f"      🔄 Fallback: Raw processing...")
                try:
                    df_raw = pd.read_excel(BytesIO(excel_bytes), sheet_name=sheet_name, header=None)
                    sheet_chunks = _process_raw_dataframe(df_raw, sheet_name, filename)
                except Exception as e:
                    log(f"      ❌ Fallback failed: {e}")
            
            chunks.extend(sheet_chunks)
            log(f"      📦 Generated {len(sheet_chunks)} chunks")
        
    except Exception as e:
        log(f"   ❌ Excel error: {e}")
    
    log(f"\n✅ Excel extraction complete: {len(chunks)} total chunks\n")
    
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
            return "Calculation failed - API error"
        
        try:
            result = response.json()
        except json.JSONDecodeError:
            return "Calculation failed - Invalid response"
        
        content = None
        
        if "choices" in result and len(result["choices"]) > 0:
            choice = result["choices"][0]
            
            if isinstance(choice, dict):
                message = choice.get("message", {})
                if isinstance(message, dict):
                    content = message.get("content")
                
                if content is None:
                    content = choice.get("text")
                
                if content is None:
                    delta = choice.get("delta", {})
                    if isinstance(delta, dict):
                        content = delta.get("content")
        
        if content is None:
            content = result.get("content") or result.get("text") or result.get("response")
        
        if not content or not isinstance(content, str):
            return "Calculation failed - Empty response"
        
        return content.strip()
    
    except Exception:
        return "Calculation failed - Error"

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
        
        log(f"   ✅ Cosine: {len(top_candidates)} candidates")
        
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
        
        log(f"   🎯 Results: {len(reranked)} chunks, confidence: {confidence:.2f}")
        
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
# MULTI-URL WEB AGENT
# ============================================================================

class MultiURLWebAgent:
    def __init__(self, url_list: List[str], search_engine: SearchEngine):
        self.url_list = url_list
        self.search_engine = search_engine
        self.url_chunks_cache = {}
        log(f"\n🌐 Multi-URL Web Agent: {len(url_list)} URLs")
        for i, url in enumerate(url_list, 1):
            log(f"   {i}. {url}")
    
    def search(self, query: str, keywords: List[str], suggested_url: Optional[str] = None) -> SearchResult:
        log(f"\n🌐 WEB AGENT activated")
        log(f"   Keywords: {keywords}")
        
        if suggested_url and suggested_url in self.url_list:
            chunks = self._scrape_url_with_cache(suggested_url, keywords)
        else:
            selected_urls = self._select_relevant_urls(query, keywords)
            log(f"   📍 Selected {len(selected_urls)} URLs")
            
            all_chunks = []
            for url in selected_urls:
                url_chunks = self._scrape_url_with_cache(url, keywords)
                all_chunks.extend(url_chunks)
            
            chunks = all_chunks
        
        if not chunks:
            log(f"   ❌ No web content")
            return SearchResult(chunks=[], confidence=0.0, sources=[])
        
        log(f"   ✅ Scraped {len(chunks)} chunks")
        
        chunk_texts = [c.text for c in chunks]
        embeddings = get_embeddings_batch_parallel(chunk_texts)
        
        return self.search_engine.search(query, chunks, embeddings)
    
    def _select_relevant_urls(self, query: str, keywords: List[str]) -> List[str]:
        for keyword in keywords:
            kw_lower = keyword.lower()
            for url in self.url_list:
                if kw_lower in url.lower():
                    return [url]
        
        return self.url_list[:3]
    
    def _scrape_url_with_cache(self, url: str, keywords: List[str]) -> List[DocumentChunk]:
        if url in self.url_chunks_cache:
            log(f"   💾 Cache: {url}")
            return self.url_chunks_cache[url]
        
        target_url = self._discover_subpage(url, keywords)
        chunks = self._scrape_live(target_url)
        self.url_chunks_cache[url] = chunks
        
        return chunks
    
    def _discover_subpage(self, base_url: str, keywords: List[str]) -> str:
        if not keywords:
            return base_url
        
        try:
            response = requests.get(base_url, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
            soup = BeautifulSoup(response.content, 'html.parser')
            
            nav_links = []
            for nav in soup.find_all(['nav', 'header', 'menu']):
                for link in nav.find_all('a', href=True):
                    href = link.get('href', '')
                    text = link.get_text(strip=True).lower()
                    if href and text:
                        full_url = urljoin(base_url, href)
                        if urlparse(full_url).netloc == urlparse(base_url).netloc:
                            nav_links.append((full_url, text, href))
            
            best_url = base_url
            best_score = 0
            
            for url, text, href in nav_links:
                score = sum(3 if kw.lower() in text else (2 if kw.lower() in href else 0) for kw in keywords)
                if score > best_score:
                    best_score = score
                    best_url = url
            
            return best_url
        
        except:
            return base_url
    
    def _scrape_live(self, url: str) -> List[DocumentChunk]:
        if CRAWL4AI_AVAILABLE:
            try:
                return asyncio.run(self._crawl4ai_scrape(url))
            except:
                pass
        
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
# SEMANTIC ROUTER - PURE CONTENT-BASED (DÜZELTME: Tüm metodlar sınıf içinde)
# ============================================================================

class SemanticRouter:
    def __init__(self, url_list: List[str], 
                 pdf_chunks: List[DocumentChunk] = None,
                 excel_chunks: List[DocumentChunk] = None):
        self.url_list = url_list
        
        self.pdf_keywords = self._build_keyword_index(pdf_chunks) if pdf_chunks else set()
        self.excel_keywords = self._build_keyword_index(excel_chunks) if excel_chunks else set()
        
        self.pdf_keyword_freq = self._build_keyword_frequency(pdf_chunks) if pdf_chunks else {}
        self.excel_keyword_freq = self._build_keyword_frequency(excel_chunks) if excel_chunks else {}
        
        log(f"\n🔑 Content Index:")
        log(f"   📄 PDF: {len(self.pdf_keywords)} keywords")
        log(f"   📊 Excel: {len(self.excel_keywords)} keywords")
        
        if self.pdf_keywords:
            top_pdf = self._get_top_keywords(self.pdf_keyword_freq, 15)
            log(f"   📄 Top: {', '.join(top_pdf)}")
        
        if self.excel_keywords:
            top_excel = self._get_top_keywords(self.excel_keyword_freq, 15)
            log(f"   📊 Top: {', '.join(top_excel)}")
    
    def _build_keyword_index(self, chunks: List[DocumentChunk]) -> set:
        all_keywords = set()
        for chunk in chunks:
            if chunk.keywords:
                all_keywords.update(chunk.keywords)
        return all_keywords
    
    def _build_keyword_frequency(self, chunks: List[DocumentChunk]) -> Dict[str, int]:
        freq = {}
        for chunk in chunks:
            if chunk.keywords:
                for kw in chunk.keywords:
                    freq[kw] = freq.get(kw, 0) + 1
        return freq
    
    def _get_top_keywords(self, freq_dict: Dict[str, int], n: int = 15) -> List[str]:
        sorted_kw = sorted(freq_dict.items(), key=lambda x: x[1], reverse=True)
        return [kw for kw, _ in sorted_kw[:n]]
    
    def route(self, question: str, question_metadata: Dict) -> RoutingDecision:
        log(f"\n🧭 ROUTER: Content-based matching...")
        
        question_lower = question.lower()
        question_keywords = extract_keywords_from_text(question, top_n=10)
        log(f"   🔍 Keywords: {question_keywords}")
        
        # EXPLICIT WEB REFERENCE CHECK
        explicit_web = any(phrase in question_lower for phrase in 
                          ['internet sitesi', 'internet sitesinde', 'web sitesi', 'web sitesinde'])
        
        if explicit_web:
            log(f"   🌐 EXPLICIT WEB → Web")
            return RoutingDecision(
                target_source="web",
                confidence=0.95,
                reasoning="Explicit web reference",
                keywords=question_keywords,
                is_numeric=False,
                is_temporal=False,
                suggested_url=self._suggest_url(question_keywords)
            )
        
        # DATA INTENT DETECTION
        data_intent_indicators = [
            'kaç', 'toplam', 'yüzde', '%', 'oran', 'yılında', 'yılı',
            'ne kadar', 'miktar', 'değer', 'sayı', 'adet',
            'amount', 'total', 'percentage', 'rate', 'value', 'number'
        ]
        
        has_data_intent = any(indicator in question_lower for indicator in data_intent_indicators)
        years_in_question = re.findall(r'\b(201[9]|202[0-9]|2030)\b', question)
        has_year_reference = len(years_in_question) > 0
        is_data_question = has_data_intent or has_year_reference
        
        if is_data_question:
            log(f"   📊 DATA INTENT DETECTED:")
            log(f"      - Data keywords: {has_data_intent}")
            log(f"      - Years found: {years_in_question if years_in_question else 'None'}")
        
        # PURE KEYWORD MATCHING
        pdf_score = self._calculate_match_score(question_keywords, self.pdf_keyword_freq)
        excel_score = self._calculate_match_score(question_keywords, self.excel_keyword_freq)
        
        log(f"   📊 Raw Scores: PDF={pdf_score:.3f}, Excel={excel_score:.3f}")
        
        # APPLY DATA INTENT BOOST
        if is_data_question:
            excel_boost_factor = 2.5
            pdf_penalty_factor = 0.8
            
            excel_score = excel_score * excel_boost_factor
            pdf_score = pdf_score * pdf_penalty_factor
            
            log(f"   🚀 DATA BOOST APPLIED:")
            log(f"      - Excel: {excel_score / excel_boost_factor:.3f} → {excel_score:.3f} (×{excel_boost_factor})")
            log(f"      - PDF: {pdf_score / pdf_penalty_factor:.3f} → {pdf_score:.3f} (×{pdf_penalty_factor})")
        
        log(f"   📊 Final Scores: PDF={pdf_score:.3f}, Excel={excel_score:.3f}, Diff={abs(excel_score - pdf_score):.3f}")
        
        score_diff = abs(excel_score - pdf_score)
        
        # DECISION LOGIC
        if score_diff > 0.2 or max(pdf_score, excel_score) > 0.4:
            if excel_score > pdf_score:
                log(f"   ✅ EXCEL (clear winner)")
                return RoutingDecision(
                    target_source="excel",
                    confidence=min(0.95, excel_score),
                    reasoning=f"Excel {excel_score:.2f} > PDF {pdf_score:.2f}" + 
                             (" [DATA BOOST]" if is_data_question else ""),
                    keywords=question_keywords,
                    is_numeric=has_data_intent,
                    is_temporal=has_year_reference,
                    suggested_url=None
                )
            else:
                log(f"   ✅ PDF (clear winner)")
                return RoutingDecision(
                    target_source="pdf",
                    confidence=min(0.95, pdf_score),
                    reasoning=f"PDF {pdf_score:.2f} > Excel {excel_score:.2f}",
                    keywords=question_keywords,
                    is_numeric=False,
                    is_temporal=False,
                    suggested_url=None
                )
        
        # Both low → try web
        if pdf_score < LOW_SCORE_THRESHOLD and excel_score < LOW_SCORE_THRESHOLD:
            log(f"   ⚠️ Both low → Try Web")
            return RoutingDecision(
                target_source="web",
                confidence=0.5,
                reasoning="Low PDF/Excel match",
                keywords=question_keywords,
                is_numeric=False,
                is_temporal=False,
                suggested_url=self._suggest_url(question_keywords)
            )
        
        # Tie → higher score
        if excel_score >= pdf_score:
            log(f"   📊 Tie → Excel")
            return RoutingDecision(
                target_source="excel",
                confidence=max(0.5, excel_score),
                reasoning=f"Tie: Excel {excel_score:.2f}" + 
                         (" [DATA BOOST]" if is_data_question else ""),
                keywords=question_keywords,
                is_numeric=has_data_intent,
                is_temporal=has_year_reference,
                suggested_url=None
            )
        else:
            log(f"   📄 Tie → PDF")
            return RoutingDecision(
                target_source="pdf",
                confidence=max(0.5, pdf_score),
                reasoning=f"Tie: PDF {pdf_score:.2f}",
                keywords=question_keywords,
                is_numeric=False,
                is_temporal=False,
                suggested_url=None
            )
    
    def _calculate_match_score(self, question_keywords: List[str], 
                               source_freq: Dict[str, int]) -> float:
        if not question_keywords or not source_freq:
            return 0.0
        
        total_score = 0.0
        max_freq = max(source_freq.values()) if source_freq else 1
        
        for kw in question_keywords:
            if kw in source_freq:
                match_score = 0.5
                importance_score = 0.5 * (source_freq[kw] / max_freq)
                total_score += (match_score + importance_score)
        
        return total_score / len(question_keywords)
    
    def _suggest_url(self, keywords: List[str]) -> Optional[str]:
        if not keywords or not self.url_list:
            return self.url_list[0] if self.url_list else None
        
        for keyword in keywords:
            for url in self.url_list:
                if keyword.lower() in url.lower():
                    return url
        
        return self.url_list[0]

# ============================================================================
# AGENTIC PIPELINE - WITH WEB FALLBACK
# ============================================================================

class AgenticPipeline:
    def __init__(self, pdf_chunks: List[DocumentChunk], pdf_embeddings: List[List[float]],
                 excel_chunks: List[DocumentChunk], excel_embeddings: List[List[float]],
                 web_urls: List[str], search_engine: SearchEngine):
        
        self.pdf_chunks = pdf_chunks
        self.pdf_embeddings = pdf_embeddings
        self.excel_chunks = excel_chunks
        self.excel_embeddings = excel_embeddings
        
        self.search_engine = search_engine
        self.router = SemanticRouter(web_urls, pdf_chunks=pdf_chunks, excel_chunks=excel_chunks)
        self.multi_web_agent = MultiURLWebAgent(web_urls, search_engine)
    
    def execute(self, question: str, question_data: Dict) -> AnswerResult:
        qid = question_data.get("questionId", "unknown")
        
        log(f"\n{'='*80}")
        log(f"❓ QUESTION [{qid}]: {question}")
        log(f"{'='*80}")
        
        routing_decision = self.router.route(question, question_data)
        primary_source = routing_decision.target_source
        
        # Try primary source
        search_result, source_used = self._execute_search(
            question, routing_decision, primary_source
        )
        
        # FALLBACK CHAIN: If primary fails, try others
        if not search_result.chunks or search_result.confidence < 0.3:
            log(f"\n⚠️ PRIMARY FAILED: {primary_source} (conf: {search_result.confidence:.2f})")
            
            # Try other sources in order
            fallback_sources = []
            if primary_source != "pdf":
                fallback_sources.append("pdf")
            if primary_source != "excel":
                fallback_sources.append("excel")
            if primary_source != "web":
                fallback_sources.append("web")
            
            for fallback_source in fallback_sources:
                log(f"\n🔄 FALLBACK: Trying {fallback_source.upper()}...")
                
                fallback_result, fallback_used = self._execute_search(
                    question, routing_decision, fallback_source
                )
                
                if fallback_result.chunks and fallback_result.confidence > search_result.confidence:
                    log(f"   ✅ {fallback_source.upper()} better (conf: {fallback_result.confidence:.2f})")
                    search_result = fallback_result
                    source_used = f"{fallback_used} (fallback from {primary_source})"
                    
                    if search_result.confidence > 0.5:
                        break
        
        if not search_result.chunks:
            return AnswerResult(qid, None, 0.0, [], "No data found", source_used)
        
        context = self._build_context(search_result.chunks)
        qtype = question_data.get("questionType", "text")
        
        log(f"\n🤖 Generating answer...")
        final_answer = self._generate_answer(question, question_data, context, qtype)
        
        is_valid, msg, adj_conf = self._validate(question, final_answer, search_result.sources, search_result.confidence)
        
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
    
    def _execute_search(self, question: str, routing_decision: RoutingDecision, 
                       source: str) -> Tuple[SearchResult, str]:
        
        if source == "excel":
            search_result = self.search_engine.search(
                question, self.excel_chunks, self.excel_embeddings
            )
            return search_result, "EXCEL"
        
        elif source == "web":
            search_result = self.multi_web_agent.search(
                question, routing_decision.keywords, routing_decision.suggested_url
            )
            return search_result, "WEB"
        
        else:  # pdf
            search_result = self.search_engine.search(
                question, self.pdf_chunks, self.pdf_embeddings
            )
            return search_result, "PDF"
    
    def _build_context(self, chunks: List[Dict]) -> str:
        context_parts = []
        for c in chunks[:8]:
            text = clean_text(c["text"])
            source_type = c.get("source_type", "DOC").upper()
            context_parts.append(f"[{source_type}] {text}")
        
        return "\n---\n".join(context_parts)
    
    def _generate_answer(self, question: str, question_data: Dict, 
                        context: str, qtype: str) -> str:
        
        # Source-agnostic prompts
        if qtype == "multiChoice":
            prompt = self._build_multichoice_prompt(question, question_data.get("answers", []), context)
        elif qtype == "singleChoice":
            prompt = self._build_singlechoice_prompt(question, question_data.get("answers", []), context)
        else:
            prompt = self._build_universal_prompt(question, context)
        
        answer = call_llm(prompt, max_tokens=2000)
        
        if "Calculation failed" in answer:
            return "Information not available"
        
        return self._postprocess_answer(answer, qtype)
    
    def _build_universal_prompt(self, question: str, context: str) -> str:
        """Universal prompt for ANY question type from ANY source"""
        return f"""You are an EXPERT ANALYST answering questions based on provided context.

**QUESTION:** {question}

**CONTEXT:**
{context}

**INSTRUCTIONS:**

1. **READ** the question carefully
2. **FIND** relevant information in the context
3. **ANSWER** directly and concisely (2-3 sentences max)

**IMPORTANT RULES:**

- If question asks for a NUMBER or CALCULATION:
  * Extract exact values from context
  * Show your calculation if needed
  * Give precise numeric answer

- If question asks "var mı?" (exists?):
  * Answer "EVET" or "HAYIR"
  * Briefly explain what you found/didn't find

- If question asks for DESCRIPTION:
  * Summarize key points from context
  * Be concise but complete

- If context doesn't have the answer:
  * Say "Information not available"

**NOW ANSWER:**"""
    
    def _build_multichoice_prompt(self, question: str, answers: List[Dict], context: str) -> str:
        options = "\n".join([f"{a.get('answerId')}) {a.get('answerDescription')}" for a in answers])
        return f"""Multi-choice question. Multiple answers may be correct.

QUESTION: {question}

OPTIONS:
{options}

CONTEXT:
{context}

Return correct options (e.g., "A, C").

ANSWER:"""
    
    def _build_singlechoice_prompt(self, question: str, answers: List[Dict], context: str) -> str:
        choices = "\n".join([f"{a.get('answerId')}) {a.get('answerDescription')}" for a in answers])
        return f"""Single-choice question.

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
            "not found", "bulunamadı", "not available", "calculation failed"
        ]
        
        answer_lower = str(answer).lower()
        if any(pattern in answer_lower for pattern in failure_patterns):
            if len(answer) < 50:
                return False, "Info not found", 0.0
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
        self.web_urls: List[str] = []
        self.search_engine: Optional[SearchEngine] = None
        self.pipeline: Optional[AgenticPipeline] = None
    
    def process_documents(self, pdf_bytes, pdf_name, excel_bytes, excel_name, 
                         web_urls: List[str], progress_callback=None):
        log("\n🚀 GREENDEKS - FULLY ADAPTIVE RAG")
        log("   ✅ Zero assumptions")
        log("   ✅ Content-based routing")
        log("   ✅ Web fallback enabled")
        log("="*80)
        
        self.web_urls = web_urls if isinstance(web_urls, list) else [web_urls]
        
        if progress_callback: progress_callback(5, "Extracting PDF")
        self.pdf_chunks = extract_pdf_chunks(pdf_bytes, pdf_name)
        
        if progress_callback: progress_callback(30, "Extracting Excel")
        self.excel_chunks = extract_excel_chunks(excel_bytes, excel_name)
        
        log(f"\n📦 Extraction: PDF={len(self.pdf_chunks)}, Excel={len(self.excel_chunks)}")
        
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
            web_urls=self.web_urls,
            search_engine=self.search_engine
        )
        
        if progress_callback: progress_callback(95, "Ready")
        
        log(f"\n✅ SYSTEM READY")
        log("="*80)
        
        return {
            "status": "success",
            "pdf_chunks": len(self.pdf_chunks),
            "excel_chunks": len(self.excel_chunks),
            "web_urls": len(self.web_urls)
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