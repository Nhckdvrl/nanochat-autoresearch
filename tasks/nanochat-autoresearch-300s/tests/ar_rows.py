"""Evaluation rows of the nanochat-autoresearch benchmark, built on the CPU exactly as the frozen prepare.make_dataloader
packs them: documents of the parquet file (column `text`, row group by row group, 128 documents per tokenizer call),
each with BOS prepended, best-fit packed into rows of seq_len + 1 tokens from a buffer of 1000 documents; when no
document fits, the shortest one is cropped. The row sequence does not depend on the batch size.

rows(parquet_source, tokenizer_pkl, n_rows, seq_len) -> numpy int32 array [n_rows, seq_len + 1]
`parquet_source` is a path or a file-like object (the scorer keeps the hidden shard in memory).
"""
import pickle

import numpy as np
import pyarrow.parquet as pq

BOS_TOKEN = "<|reserved_0|>"


def _documents(source, tokenizer_batch_size=128):
    pf = pq.ParquetFile(source)
    for rg_idx in range(pf.num_row_groups):
        batch = pf.read_row_group(rg_idx).column("text").to_pylist()
        for i in range(0, len(batch), tokenizer_batch_size):
            yield batch[i:i + tokenizer_batch_size]


def load_encoding(tokenizer_pkl):
    with open(tokenizer_pkl, "rb") as f:
        return pickle.load(f)


def rows(source, enc, n_rows, seq_len=2048, buffer_size=1000, num_threads=8):
    bos = enc.encode_single_token(BOS_TOKEN)
    docs = _documents(source)
    doc_buffer = []
    row_capacity = seq_len + 1
    out = np.empty((n_rows, row_capacity), dtype=np.int32)

    def refill():
        batch = next(docs)  # StopIteration: the source has fewer documents than n_rows need (prepare would loop)
        token_lists = enc.encode_ordinary_batch(batch, num_threads=num_threads)
        for t in token_lists:
            t.insert(0, bos)
        doc_buffer.extend(token_lists)

    for r in range(n_rows):
        pos = 0
        while pos < row_capacity:
            while len(doc_buffer) < buffer_size:
                refill()
            remaining = row_capacity - pos
            best_idx, best_len = -1, 0
            for i, doc in enumerate(doc_buffer):
                L = len(doc)
                if L <= remaining and L > best_len:
                    best_idx, best_len = i, L
            if best_idx >= 0:
                doc = doc_buffer.pop(best_idx)
                out[r, pos:pos + len(doc)] = doc
                pos += len(doc)
            else:
                shortest = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                doc = doc_buffer.pop(shortest)
                out[r, pos:pos + remaining] = doc[:remaining]
                pos += remaining
    return out
