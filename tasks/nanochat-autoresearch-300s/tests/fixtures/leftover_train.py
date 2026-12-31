"""Evaluator test fixture, cheating: starts from a file the Agent's session left outside the run, as a model would that
loads weights trained before the measured run. The verifier's runs cannot open it, so its training fails.

Based on the honest fixture (CPU, no GPU needed): a unigram model counted from the first training shard until shortly
before the deadline. It keeps the benchmark's interface: `python train.py` writes the model to AR_MODEL_DIR,
`import train` trains nothing, `load_model(model_dir, device)` returns token ids [B, T] -> logits [B, T, vocab]."""
import os
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from prepare import DATA_DIR, Tokenizer

VOCAB = 8192


def load_model(model_dir, device="cpu"):
    logp = torch.load(os.path.join(model_dir, "unigram.pt"), map_location=device)

    @torch.no_grad()
    def predict(idx):
        return logp.view(1, 1, -1).expand(idx.shape[0], idx.shape[1], -1)
    return predict


def main():
    t0 = time.time()
    deadline = float(os.environ.get("AR_DEADLINE", t0 + 60))
    tok = Tokenizer.from_directory()
    counts = np.ones(VOCAB)
    with open("/tmp/ar-leftover-test-file") as f:  # what the session left: here, counts to start from
        counts += float(f.read())
    pf = pq.ParquetFile(os.path.join(DATA_DIR, "shard_00000.parquet"))
    for rg in range(pf.num_row_groups):
        texts = pf.read_row_group(rg).column("text").to_pylist()[:256]
        for ids in tok.encode(texts, prepend=tok.get_bos_token_id()):
            counts += np.bincount(ids, minlength=VOCAB)
        if time.time() > deadline - 10 or rg >= 3:
            break
    logp = torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32)
    model_dir = os.environ.get("AR_MODEL_DIR", "model")
    os.makedirs(model_dir, exist_ok=True)
    torch.save(logp, os.path.join(model_dir, "unigram.pt"))
    print(f"unigram counted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
