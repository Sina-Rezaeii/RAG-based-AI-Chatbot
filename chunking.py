import re
from pathlib import Path
import tiktoken
from config import CHUNK_MIN_TOKENS, CHUNK_MAX_TOKENS, CHUNK_OVERLAP_TOKENS

enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text):
    return len(enc.encode(text))


def _split_sentences(text):
    if not text or not text.strip():
        return []
    parts = re.split(r'(?<=[.!?])\s+|\n+', text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text, min_tokens=CHUNK_MIN_TOKENS, max_tokens=CHUNK_MAX_TOKENS, overlap_tokens=CHUNK_OVERLAP_TOKENS):
    sentences = _split_sentences(text)
    if not sentences:
        return []
    chunks = []
    current = []
    current_tokens = 0
    overlap_buf = []
    overlap_tok = 0

    for sent in sentences:
        stok = count_tokens(sent) + 1
        if current_tokens + stok <= max_tokens:
            current.append(sent)
            current_tokens += stok
            overlap_buf.append(sent)
            overlap_tok += stok
            while overlap_tok > overlap_tokens and len(overlap_buf) > 1:
                r = overlap_buf.pop(0)
                overlap_tok -= count_tokens(r) + 1
        else:
            if current and current_tokens >= min_tokens:
                chunks.append(' '.join(current))
            current = list(overlap_buf)
            current_tokens = overlap_tok
            overlap_buf = []
            overlap_tok = 0
            if current_tokens + stok <= max_tokens:
                current.append(sent)
                current_tokens += stok
                overlap_buf.append(sent)
                overlap_tok = stok
            else:
                current = [sent]
                current_tokens = stok
                overlap_buf = [sent]
                overlap_tok = stok

    if current:
        chunks.append(' '.join(current))
    return chunks


def load_documents_from_dir(dir_path):
    docs = []
    if not dir_path.exists():
        return docs
    for p in sorted(dir_path.glob('*.txt')):
        try:
            c = p.read_text(encoding='utf-8', errors='replace')
            if c.strip():
                docs.append((c.strip(), p.name))
        except Exception:
            pass
    return docs
