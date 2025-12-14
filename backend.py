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
COSINE_TOP_K = 30
RERANK_TOP_K = 8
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
            log(f"         Row {row_idx}: Tamamen boş (skip)")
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
        
        log(f"         Row {row_idx}: strings={string_cells}/{non_null_cells}, "
            f"density={string_density:.2f}, bonus={keyword_bonus:.2f}, SCORE={score:.2f}")
        
        if score > best_score:
            best_score = score
            best_row_idx = row_idx
    
    if best_score > 0.3:
        log(f"      ✅ Header detected: Row {best_row_idx} (score: {best_score:.2f})")
        return best_row_idx
    
    log(f"      ⚠ Header bulunamadı (best: {best_score:.2f}), row 0 kullanılacak")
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

# ============================================================================
# EXCEL EXTRACTION - MAIN PROCESSING
# ============================================================================

def _process_dataframe_rows(df: pd.DataFrame, sheet_name: str, filename: str, 
                            header_row_idx: int, df_raw: pd.DataFrame = None) -> List[DocumentChunk]:
    """
    ✅ GÜNCEL: Yıl bilgisiyle chunk oluşturma
    """
    chunks = []
    
    # 🆕 YIL SÜTUNLARINI TESPIT ET
    year_pattern = r'\b(201[9]|202[0-9]|2030)\b'
    year_columns = {}  # {col_idx: year_string}
    
    log(f"      🔍 Detecting year columns from raw header row {header_row_idx}...")
    
    if df_raw is not None and header_row_idx < len(df_raw):
        header_row = df_raw.iloc[header_row_idx]
        
        for col_idx, val in enumerate(header_row):
            if pd.notna(val):
                val_str = str(val).strip()
                year_match = re.search(year_pattern, val_str)
                if year_match:
                    year = year_match.group(0)
                    year_columns[col_idx] = year
                    log(f"         → Col {col_idx}: {year}")
    
    # 🆕 Merged header kontrolü
    if not year_columns and df_raw is not None:
        log(f"      🔍 Checking for merged headers (multi-row)...")
        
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
                        log(f"         → Col {col_idx}: {year} (from row {check_row_idx})")
    
    # 🆕 FALLBACK: Column index'e göre yıl tahmin et
    if not year_columns:
        log(f"      ⚠️ No year columns found, using fallback estimation...")
        
        # Numeric sütunları say
        numeric_col_indices = []
        for col_idx, col_name in enumerate(df.columns):
            if _is_unnamed_column(col_name) or col_idx > 0:
                # İlk data satırına bak
                if len(df) > 0:
                    val = df.iloc[0, col_idx]
                    if pd.notna(val) and isinstance(val, (int, float)):
                        numeric_col_indices.append(col_idx)
        
        if len(numeric_col_indices) >= 2:
            # Son yıldan başlayarak geriye say
            current_year = 2023
            for i, col_idx in enumerate(reversed(numeric_col_indices)):
                year = current_year - i
                if 2019 <= year <= 2030:
                    year_columns[col_idx] = str(year)
                    log(f"         → Col {col_idx}: {year} (estimated)")
    
    if year_columns:
        log(f"      ✅ Final year columns: {sorted(year_columns.items())}")
    else:
        log(f"      ❌ Could not detect year columns")
    
    # CHUNK OLUŞTURMA
    current_chunk = f"[SHEET: {sheet_name}]\n"
    has_numeric = False
    processed_rows = 0
    skipped_rows = 0
    
    log(f"      🔄 Processing data rows...")
    
    for idx, row in df.iterrows():
        if row.isna().all():
            skipped_rows += 1
            continue
        
        # Metric adı
        metric_name = _extract_metric_name(row, df.columns)
        if not metric_name:
            skipped_rows += 1
            if skipped_rows <= 3:
                log(f"         Row {idx}: Metric adı yok, skip")
            continue
        
        # 🆕 YIL BİLGİSİYLE satır oluştur
        row_parts = [f"Metrik: {metric_name}"]
        numeric_count = 0
        
        for col_idx, col_name in enumerate(df.columns):
            try:
                val = row.iloc[col_idx] if hasattr(row, 'iloc') else row[col_name]
                
                if pd.notna(val) and isinstance(val, (int, float)) and not isinstance(val, bool):
                    has_numeric = True
                    numeric_count += 1
                    
                    # Format number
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
                    
                    # 🆕 YIL BİLGİSİ EKLE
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
            if skipped_rows <= 3:
                log(f"         Row {idx}: Numeric data yok, skip")
            continue
        
        row_text = " | ".join(row_parts) + "\n"
        processed_rows += 1
        
        # Debug: İlk 3 satır
        if processed_rows <= 3:
            log(f"         Row {idx}: ✅ {metric_name} ({numeric_count} values)")
            log(f"            → {row_text.strip()[:150]}...")
        
        # Chunk creation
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
    
    # Final chunk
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
    
    log(f"      ✅ Standard method: {processed_rows} rows processed, {skipped_rows} rows skipped")
    return chunks

def _process_raw_dataframe(df_raw: pd.DataFrame, sheet_name: str, filename: str) -> List[DocumentChunk]:
    """Fallback - Process raw DataFrame without header detection"""
    chunks = []
    current_chunk = f"[SHEET: {sheet_name}]\n"
    has_numeric = False
    processed_rows = 0
    
    log(f"      🔄 RAW mode: Processing each row independently...")
    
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
        
        if processed_rows <= 3:
            log(f"         Row {row_idx}: ✅ {metric_name} ({len(numeric_values)} values)")
        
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
    
    log(f"      ✅ RAW mode: {processed_rows} rows processed")
    return chunks

def extract_excel_chunks(excel_bytes: bytes, filename: str) -> List[DocumentChunk]:
    """
    ✅ GÜNCEL: TWO-STAGE EXCEL EXTRACTION with year detection
    """
    chunks = []
    log(f"\n📊 Extracting Excel: {filename}")
    log("="*60)
    
    try:
        xl_file = pd.ExcelFile(BytesIO(excel_bytes))
        total_sheets = len(xl_file.sheet_names)
        log(f"   📄 Found {total_sheets} sheets: {xl_file.sheet_names}")
        
        for sheet_idx, sheet_name in enumerate(xl_file.sheet_names):
            log(f"\n   📑 Sheet {sheet_idx+1}/{total_sheets}: '{sheet_name}'")
            log("   " + "-"*56)
            
            sheet_chunks = []
            
            # ====================================================================
            # METHOD 1: SMART HEADER DETECTION
            # ====================================================================
            try:
                df_raw = pd.read_excel(BytesIO(excel_bytes), sheet_name=sheet_name, header=None)
                log(f"      Raw shape: {df_raw.shape} ({df_raw.shape[0]} rows, {df_raw.shape[1]} cols)")
                
                header_row_idx = _detect_header_row(df_raw)
                
                if header_row_idx is not None:
                    log(f"      📍 Header row: {header_row_idx}")
                    df = pd.read_excel(
                        BytesIO(excel_bytes), 
                        sheet_name=sheet_name, 
                        header=header_row_idx
                    )
                else:
                    log(f"      ⚠ Header bulunamadı, row 0 varsayıldı")
                    df = pd.read_excel(BytesIO(excel_bytes), sheet_name=sheet_name, header=0)
                    header_row_idx = 0
                
                log(f"      DataFrame after header: {df.shape}")
                log(f"      Columns (first 10): {list(df.columns)[:10]}")
                
                # Clean column names
                df.columns = _clean_column_names(df.columns)
                log(f"      Cleaned columns (first 10): {list(df.columns)[:10]}")
                
                # 🆕 df_raw'ı da geç
                sheet_chunks = _process_dataframe_rows(
                    df=df, 
                    sheet_name=sheet_name, 
                    filename=filename, 
                    header_row_idx=header_row_idx,
                    df_raw=df_raw  # 🆕 YIL TESPİTİ İÇİN
                )
                
            except Exception as e:
                log(f"      ⚠ Method 1 failed: {e}")
                import traceback
                log(f"      {traceback.format_exc()}")
                sheet_chunks = []
            
            # ====================================================================
            # METHOD 2: RAW FALLBACK (if Method 1 produced 0 chunks)
            # ====================================================================
            if len(sheet_chunks) == 0:
                log(f"      🔄 Fallback: Raw data processing...")
                try:
                    df_raw = pd.read_excel(BytesIO(excel_bytes), sheet_name=sheet_name, header=None)
                    sheet_chunks = _process_raw_dataframe(df_raw, sheet_name, filename)
                except Exception as e:
                    log(f"      ❌ Fallback failed: {e}")
            
            chunks.extend(sheet_chunks)
            log(f"      📦 Generated {len(sheet_chunks)} chunks from this sheet")
        
    except Exception as e:
        log(f"   ❌ Excel error: {e}")
        import traceback
        log(traceback.format_exc())
    
    log(f"\n{'='*60}")
    log(f"✅ Excel extraction complete: {len(chunks)} total chunks")
    
    # Chunk preview
    if chunks:
        log(f"\n📋 Sample chunk (first chunk):")
        preview = chunks[0].text[:800]
        for line in preview.split('\n')[:15]:
            log(f"   {line}")
        if len(chunks[0].text) > 800:
            log(f"   ... ({len(chunks[0].text)} total chars)")
    
    log(f"{'='*60}\n")
    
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
        except json.JSONDecodeError:
            return "Calculation failed - Invalid response format"
        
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
            content = result.get("content")
        
        if content is None:
            content = result.get("text")
        
        if content is None:
            content = result.get("response")
        
        if content is None:
            log(f"⚠ LLM returned null content")
            return "Calculation failed - Empty response"
        
        if not isinstance(content, str):
            return "Calculation failed - Invalid content type"
        
        content = content.strip()
        
        if not content:
            return "Calculation failed - Empty result"
        
        return content
    
    except requests.exceptions.Timeout:
        return "Calculation failed - Request timeout"
    
    except requests.exceptions.RequestException:
        return "Calculation failed - Network error"
    
    except Exception as e:
        log(f"❌ LLM unexpected error: {e}")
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
# MULTI-URL WEB AGENT
# ============================================================================

class MultiURLWebAgent:
    def __init__(self, url_list: List[str], search_engine: SearchEngine):
        self.url_list = url_list
        self.search_engine = search_engine
        self.url_chunks_cache = {}
        log(f"\n🌐 Multi-URL Web Agent initialized with {len(url_list)} URLs")
        for i, url in enumerate(url_list, 1):
            log(f"   {i}. {url}")
    
    def search(self, query: str, keywords: List[str], suggested_url: Optional[str] = None) -> SearchResult:
        log(f"\n🌐 MULTI-URL WEB AGENT activated")
        log(f"   Keywords: {keywords}")
        log(f"   Suggested URL: {suggested_url if suggested_url else 'None'}")
        
        if suggested_url and suggested_url in self.url_list:
            log(f"   🎯 Using router-suggested URL only")
            chunks = self._scrape_url_with_cache(suggested_url, keywords)
        else:
            selected_urls = self._select_relevant_urls(query, keywords)
            log(f"   📍 Selected {len(selected_urls)} URLs for scraping")
            
            all_chunks = []
            for url in selected_urls:
                url_chunks = self._scrape_url_with_cache(url, keywords)
                all_chunks.extend(url_chunks)
            
            chunks = all_chunks
        
        if not chunks:
            log(f"   ❌ No web content found")
            return SearchResult(chunks=[], confidence=0.0, sources=[])
        
        log(f"   ✅ Total scraped chunks: {len(chunks)}")
        
        log(f"   ⚡ Embedding chunks...")
        chunk_texts = [c.text for c in chunks]
        embeddings = get_embeddings_batch_parallel(chunk_texts)
        
        return self.search_engine.search(query, chunks, embeddings)
    
    def _select_relevant_urls(self, query: str, keywords: List[str]) -> List[str]:
        for keyword in keywords:
            kw_lower = keyword.lower()
            for url in self.url_list:
                if kw_lower in url.lower():
                    log(f"   🔍 Keyword match: {url}")
                    return [url]
        
        topic_mapping = {
            'kampanya': ['kampanya', 'indirim', 'promosyon'],
            'ürün': ['urun', 'product'],
            'haber': ['haber', 'news', 'blog'],
            'sürdürülebilirlik': ['surdurulebilirlik', 'sustainability', 'csr'],
            'kurumsal': ['kurumsal', 'hakkimizda', 'about']
        }
        
        keyword_lower = ' '.join(keywords).lower()
        query_lower = query.lower()
        
        matched_urls = []
        for topic, patterns in topic_mapping.items():
            for pattern in patterns:
                if pattern in keyword_lower or pattern in query_lower:
                    for url in self.url_list:
                        if pattern in url.lower() and url not in matched_urls:
                            matched_urls.append(url)
                            log(f"   🎯 Topic match ({topic}): {url}")
        
        if matched_urls:
            return matched_urls[:2]
        
        log(f"   📋 Using all URLs (max 3)")
        return self.url_list[:3]
    
    def _scrape_url_with_cache(self, url: str, keywords: List[str]) -> List[DocumentChunk]:
        if url in self.url_chunks_cache:
            log(f"   💾 Using cached chunks for: {url}")
            return self.url_chunks_cache[url]
        
        target_url = self._discover_subpage(url, keywords)
        
        log(f"   🕷️ Scraping: {target_url}")
        chunks = self._scrape_live(target_url)
        
        self.url_chunks_cache[url] = chunks
        
        log(f"   ✅ Scraped {len(chunks)} chunks from {url}")
        return chunks
    
    def _discover_subpage(self, base_url: str, keywords: List[str]) -> str:
        if not keywords:
            return base_url
        
        try:
            response = requests.get(base_url, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
            soup = BeautifulSoup(response.content, 'html.parser')
            
            nav_links = []
            for nav in soup.find_all(['nav', 'header', 'menu', 'footer']):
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
            
            if best_url != base_url:
                log(f"   🔗 Subpage found: {best_url} (score: {best_score})")
            
            return best_url
        
        except Exception as e:
            log(f"   ⚠ Subpage discovery failed: {e}")
            return base_url
    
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
                            metadata={"method": "crawl4ai", "base_url": base_url}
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
                            metadata={"method": "requests", "base_url": url}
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
    def __init__(self, url_list: List[str]):
        self.url_list = url_list
    
    def route(self, question: str, question_metadata: Dict) -> RoutingDecision:
        log(f"\n🧭 ROUTER: Analyzing question...")
        
        qtype = question_metadata.get("questionType", "text")
        question_lower = question.lower()
        
        # Keyword-based pre-routing
        web_keywords = ['internet', 'sitesi', 'website', 'web', 'online', 'dijital', 
                       'kampanya', 'ürün', 'product', 'haber', 'news', 'güncel']
        
        has_web_keyword = any(kw in question_lower for kw in web_keywords)
        is_existence_question = any(phrase in question_lower for phrase in 
                                   ['var mı', 'var mi', 'mevcut mu', 'bulunuyor mu', 
                                    'sunuluyor mu', 'yapılabiliyor mu'])
        
        if has_web_keyword and is_existence_question:
            log(f"   🎯 KEYWORD MATCH: Web existence question detected")
            keywords = self._extract_keywords(question)
            return RoutingDecision(
                target_source="web",
                confidence=0.9,
                reasoning="Keyword match: website existence question",
                keywords=keywords,
                is_numeric=False,
                is_temporal=False,
                suggested_url=self._suggest_url(keywords)
            )
        
        numeric_keywords = ['kaç', 'ne kadar', 'yüzde', '%', 'oran', 'değişim', 
                           'artış', 'azalış', 'toplam', 'total']
        has_numeric = any(kw in question_lower for kw in numeric_keywords)
        has_year = any(year in question for year in ['2019', '2020', '2021', '2022', '2023', '2024'])
        
        if has_numeric and has_year:
            log(f"   🎯 KEYWORD MATCH: Numeric question with year")
            keywords = self._extract_keywords(question)
            return RoutingDecision(
                target_source="excel",
                confidence=0.85,
                reasoning="Keyword match: numeric + year",
                keywords=keywords,
                is_numeric=True,
                is_temporal=True,
                suggested_url=None
            )
        
        # LLM routing
        url_info = "\n".join([f"  - {url}" for url in self.url_list])
        
        prompt = f"""You are a RAG routing expert. Analyze the question and select the best data source.

**DATA SOURCES:**
- **EXCEL**: Numerical metrics, KPIs, rates, totals, statistics (emissions, energy, water, employee data, yearly numbers)
- **PDF**: Strategic documents (vision, mission, policies, CEO message, board members, textual information)
- **WEB**: Current information (campaigns, news, products, services, latest updates, website features)

**AVAILABLE WEB URLs:**
{url_info}

**QUESTION:** {question}
**QUESTION TYPE:** {qtype}

**ROUTING RULES:**
1. If question asks "how much", "how many", "rate", "total", "percentage", "change", or contains numbers → **EXCEL**
2. If question asks "current", "latest", "campaign", "news", "today", "ürün", "kampanya", "internet sitesinde" → **WEB**
3. If question asks "vision", "policy", "strategy", "who is", "board" → **PDF**
4. If question type is "numeric" → **EXCEL**
5. If question asks "var mı?" (exists?) about website features → **WEB**

**URL SELECTION (if WEB is chosen):**
- If question mentions specific topic (campaign/ürün/haber), select the most relevant URL
- Keywords like "kampanya" → look for URL containing "kampanya"
- Keywords like "ürün" → look for URL containing "urun" or "product"
- If no specific match, suggest the main/homepage URL

**RETURN ONLY JSON (no explanation, no markdown):**
{{
  "target_source": "excel" | "pdf" | "web",
  "confidence": 0.85,
  "reasoning": "Brief reason",
  "keywords": ["keyword1", "keyword2"],
  "is_numeric": true/false,
  "is_temporal": true/false,
  "suggested_url": "https://..." (only if target_source is "web", otherwise null)
}}"""
        
        try:
            response = call_llm(prompt, max_tokens=400)
            
            if "Calculation failed" in response or not response or len(response.strip()) < 10:
                log(f"   ⚠ Router LLM failed, using KEYWORD FALLBACK")
                return self._keyword_fallback_routing(question, qtype)
            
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
                is_temporal=parsed.get("is_temporal", False),
                suggested_url=parsed.get("suggested_url")
            )
            
            log(f"   ✅ Route: {decision.target_source.upper()} (conf: {decision.confidence:.2f})")
            log(f"   📌 Keywords: {decision.keywords}")
            if decision.suggested_url:
                log(f"   🎯 Suggested URL: {decision.suggested_url}")
            
            return decision
        
        except Exception as e:
            log(f"   ⚠ Router parsing failed: {e}, using KEYWORD FALLBACK")
            return self._keyword_fallback_routing(question, qtype)
    
    def _keyword_fallback_routing(self, question: str, qtype: str) -> RoutingDecision:
        question_lower = question.lower()
        keywords = self._extract_keywords(question)
        
        web_keywords = ['internet', 'sitesi', 'website', 'kampanya', 'ürün', 'dijital', 
                       'online', 'güncel', 'var mı', 'mevcut']
        
        excel_keywords = ['kaç', 'yüzde', 'oran', 'değişim', 'toplam', 'total', 
                         '2019', '2020', '2021', '2022', '2023', '2024']
        
        web_score = sum(1 for kw in web_keywords if kw in question_lower)
        excel_score = sum(1 for kw in excel_keywords if kw in question_lower)
        
        if web_score > excel_score:
            return RoutingDecision(
                target_source="web",
                confidence=0.7,
                reasoning="Keyword fallback: web indicators",
                keywords=keywords,
                is_numeric=False,
                is_temporal=False,
                suggested_url=self._suggest_url(keywords)
            )
        elif excel_score > 0 or qtype == "numeric":
            return RoutingDecision(
                target_source="excel",
                confidence=0.7,
                reasoning="Keyword fallback: numeric indicators",
                keywords=keywords,
                is_numeric=True,
                is_temporal=True,
                suggested_url=None
            )
        else:
            return RoutingDecision(
                target_source="pdf",
                confidence=0.6,
                reasoning="Keyword fallback: default PDF",
                keywords=keywords,
                is_numeric=False,
                is_temporal=False,
                suggested_url=None
            )
    
    def _extract_keywords(self, question: str) -> List[str]:
        stop_words = ['nedir', 'ne', 'kaç', 'yüzde', 'olan', 'var', 'mı', 'mi', 'mu', 'mü',
                     'için', 'ile', 've', 'veya', 'da', 'de', 'ta', 'te']
        
        words = question.lower().split()
        keywords = []
        
        for word in words:
            word = word.strip('.,?!:;')
            if len(word) > 2 and word not in stop_words:
                keywords.append(word)
        
        return keywords[:5]
    
    def _suggest_url(self, keywords: List[str]) -> Optional[str]:
        if not keywords or not self.url_list:
            return self.url_list[0] if self.url_list else None
        
        patterns = {
            'kampanya': 'kampanya',
            'campaign': 'kampanya',
            'ürün': 'urun',
            'product': 'product',
            'haber': 'haber',
            'news': 'news',
            'blog': 'blog',
            'dijital': 'dijital',
            'internet': 'internet'
        }
        
        for keyword in keywords:
            for key_pattern, url_pattern in patterns.items():
                if key_pattern in keyword.lower():
                    for url in self.url_list:
                        if url_pattern in url.lower():
                            return url
        
        return self.url_list[0] if self.url_list else None

# ============================================================================
# AGENTIC PIPELINE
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
        self.router = SemanticRouter(web_urls)
        self.multi_web_agent = MultiURLWebAgent(web_urls, search_engine)
    
    def execute(self, question: str, question_data: Dict) -> AnswerResult:
        qid = question_data.get("questionId", "unknown")
        
        log(f"\n{'='*80}")
        log(f"❓ QUESTION [{qid}]: {question}")
        log(f"{'='*80}")
        
        routing_decision = self.router.route(question, question_data)
        primary_source = routing_decision.target_source
        
        question_lower = question.lower()
        is_existence_question = any(phrase in question_lower for phrase in 
                                   ['var mı', 'var mi', 'mevcut mu', 'bulunuyor mu', 
                                    'sunuluyor mu', 'yapılabiliyor mu'])
        
        search_result, source_used = self._execute_primary_search(
            question, routing_decision, primary_source
        )
        
        should_fallback = False
        fallback_reason = ""
        
        if primary_source == "web":
            if is_existence_question and search_result.confidence < WEB_CONFIDENCE_THRESHOLD:
                log(f"\n🚫 WEB EXISTENCE QUESTION: Not found (conf: {search_result.confidence:.2f})")
                return AnswerResult(
                    question_id=qid,
                    answer="HAYIR. Bu özellik/bilgi web sitesinde bulunamadı.",
                    confidence=0.8,
                    sources=["Web sitesi"],
                    reasoning="Existence question - not found in web content",
                    source_used="WEB (not found)"
                )
            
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
        
        context = self._build_context(search_result.chunks, question)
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
            log(f"\n🌐 Activating MULTI-URL WEB AGENT...")
            search_result = self.multi_web_agent.search(
                question, 
                routing_decision.keywords,
                routing_decision.suggested_url
            )
            source_used = "WEB (Multi-URL)"
        
        else:
            log(f"\n📄 Searching PDF...")
            search_result = self.search_engine.search(
                question, self.pdf_chunks, self.pdf_embeddings
            )
            source_used = "PDF"
        
        return search_result, source_used
    
    def _build_context(self, chunks: List[Dict], question: str = "") -> str:
        # Year-based filtering
        if question:
            chunks = self._filter_chunks_by_years(chunks, question)
        
        context_parts = []
        for c in chunks[:8]:
            text = clean_text(c["text"])
            source_type = c.get("source_type", "DOC").upper()
            
            year_matches = c.get("year_matches", 0)
            if year_matches > 0:
                context_parts.append(f"[{source_type} - {year_matches} relevant years] {text}")
            else:
                context_parts.append(f"[{source_type}] {text}")
        
        return "\n---\n".join(context_parts)
    
    def _filter_chunks_by_years(self, chunks: List[Dict], question: str) -> List[Dict]:
        """Filter chunks by years mentioned in question"""
        years_in_question = re.findall(r'\b(201[9]|202[0-9]|2030)\b', question)
        
        if not years_in_question or len(years_in_question) < 2:
            return chunks
        
        log(f"   🔍 Filtering chunks for years: {years_in_question}")
        
        scored_chunks = []
        for chunk in chunks:
            text = chunk.get("text", "")
            
            year_matches = sum(1 for year in years_in_question if year in text)
            
            boost_score = chunk.get("rerank_score", chunk.get("cosine_score", 0))
            
            if year_matches == len(years_in_question):
                boost_score *= 1.5
            elif year_matches > 0:
                boost_score *= 1.2
            
            scored_chunks.append({
                **chunk,
                "year_boost_score": boost_score,
                "year_matches": year_matches
            })
        
        scored_chunks.sort(key=lambda x: x["year_boost_score"], reverse=True)
        
        log(f"   ✅ Top chunk after year filtering: {scored_chunks[0].get('year_matches')} year matches")
        
        return scored_chunks
    
    def _generate_answer(self, question: str, question_data: Dict, context: str, 
                        qtype: str, source_type: str, use_calculation_engine: bool) -> str:
        
        question_lower = question.lower()
        is_existence_question = any(phrase in question_lower for phrase in 
                                   ['var mı', 'var mi', 'mevcut mu', 'bulunuyor mu', 
                                    'sunuluyor mu', 'yapılabiliyor mu', 'mümkün mü'])
        
        if is_existence_question and source_type == "web":
            prompt = self._build_existence_prompt(question, context)
        elif use_calculation_engine:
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
    
    def _build_existence_prompt(self, question: str, context: str) -> str:
        return f"""You are analyzing website information to answer an existence question.

**QUESTION:** {question}

**WEBSITE CONTENT:**
{context}

**YOUR TASK:**

1. **Search the content** for information related to the question
2. **Determine if the feature/service EXISTS**
3. **Provide a clear YES/NO answer** with brief explanation

**RESPONSE FORMAT:**

If the feature EXISTS in the content:
→ "EVET. [Brief description of what was found]"

If the feature DOES NOT EXIST or is NOT MENTIONED:
→ "HAYIR. [Brief explanation that it's not available/mentioned]"

**EXAMPLES:**

Question: "İnternet sitesinde başka banka kredi kartı ödeme var mı?"
Content: "...Akbank internet şubesinden kredi kartı ödemesi yapabilirsiniz..."
Answer: "HAYIR. Sadece Akbank kredi kartı ödemesi mümkün, başka banka kredi kartı ödemesi hakkında bilgi bulunmuyor."

Question: "Mobil uygulama var mı?"
Content: "...Akbank Mobil uygulamasını indirerek işlem yapabilirsiniz..."
Answer: "EVET. Akbank'ın mobil uygulaması mevcut."

**IMPORTANT:**
- Be DEFINITIVE (Evet or Hayır)
- Base answer ONLY on the provided content
- If not mentioned, assume it doesn't exist
- Keep answer concise (1-2 sentences)

**NOW ANSWER:**"""
    
    def _build_excel_calculation_prompt(self, question: str, context: str) -> str:
        # Extract years from question
        years_in_question = re.findall(r'\b(201[9]|202[0-9]|2030)\b', question)
        
        year_instruction = ""
        if len(years_in_question) >= 2:
            year_instruction = f"""
⚠️ **CRITICAL: The question asks specifically about years {years_in_question[0]} and {years_in_question[1]}**
- You MUST use ONLY these two years: {years_in_question[0]} and {years_in_question[1]}
- IGNORE all other years in the data
- Double-check you're using the correct years before calculating
"""
        
        return f"""You are an EXPERT DATA ANALYST performing PRECISE CALCULATIONS on Excel data.

**QUESTION:** {question}

{year_instruction}

**EXCEL DATA:**
{context}

**📊 DATA FORMAT EXPLANATION:**
The data is in this format:
```
[EXCEL: filename.xlsx - SheetName]
Metric: Metric Name | 2021: value | 2022: value | 2023: value | 2024: value
```

**🎯 YOUR TASK - FOLLOW THESE STEPS EXACTLY:**

**STEP 1: IDENTIFY THE EXACT YEARS ASKED**
Read the question carefully. Which TWO years is it asking about?
→ Write them down: Year 1 = ____, Year 2 = ____

**STEP 2: FIND THE METRIC**
Locate the exact metric mentioned in the question (e.g., "Kapsam 1", "Scope 1").

**STEP 3: EXTRACT VALUES FOR THOSE SPECIFIC YEARS ONLY**
From the data, find the values for:
- The FIRST year mentioned in the question
- The SECOND year mentioned in the question

⚠️ **DO NOT use values from other years, even if they appear in the data**

**STEP 4: VERIFY YOUR EXTRACTION**
Before calculating, write:
"VERIFICATION:
- Question asks about: [Year1] and [Year2]
- [Metric] in [Year1]: [value1]
- [Metric] in [Year2]: [value2]"

**STEP 5: CALCULATE**

For CHANGE RATE:
```
Formula: ((New Value - Old Value) / Old Value) × 100

Where:
- Old Value = value from the EARLIER year
- New Value = value from the LATER year
```

**STEP 6: FORMAT YOUR ANSWER**
```
VERIFICATION:
Question asks about: [year1] and [year2]
[Metric] in [year1]: [value1]
[Metric] in [year2]: [value2]

CALCULATION:
Old ([earlier year]): [value]
New ([later year]): [value]
Formula: (([new] - [old]) / [old]) × 100 = X%

RESULT: X%
```

**🚫 CRITICAL RULES:**
1. **USE ONLY THE YEARS MENTIONED IN THE QUESTION** - this is the most important rule
2. Read the question 3 times to make sure you have the right years
3. Verify your year selection before calculating
4. Never make up numbers
5. If you can't find data for the specific years asked, say "Data not available for [year]"

**EXAMPLE:**

Question: "What is the change rate between 2022 and 2023?"

Data:
```
Metric: Scope 1 | 2021: 10,000 | 2022: 15,249.00 | 2023: 11,932.00 | 2024: 9,000
```

✅ CORRECT Answer:
```
VERIFICATION:
Question asks about: 2022 and 2023
Scope 1 in 2022: 15,249.00
Scope 1 in 2023: 11,932.00

CALCULATION:
Old (2022): 15,249.00
New (2023): 11,932.00
Formula: ((11,932 - 15,249) / 15,249) × 100 = -21.76%

RESULT: -21.76%
```

❌ WRONG (using wrong years):
Using 2021 and 2022 values instead of 2022 and 2023

**NOW ANSWER THE QUESTION - REMEMBER TO USE THE CORRECT YEARS:**"""
    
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
        self.web_urls: List[str] = []
        self.search_engine: Optional[SearchEngine] = None
        self.pipeline: Optional[AgenticPipeline] = None
    
    def process_documents(self, pdf_bytes, pdf_name, excel_bytes, excel_name, 
                         web_urls: List[str], progress_callback=None):
        log("\n🚀 GREENDEKS MULTI-URL RAG")
        log("   ✅ Multi-URL web scraping")
        log("   ✅ Intelligent URL routing")
        log("   ✅ Advanced calculation engine")
        log("="*80)
        
        self.web_urls = web_urls if isinstance(web_urls, list) else [web_urls]
        log(f"\n🌐 Registered {len(self.web_urls)} web URLs:")
        for i, url in enumerate(self.web_urls, 1):
            log(f"   {i}. {url}")
        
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