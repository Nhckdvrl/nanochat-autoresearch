"""Runs in the candidate's own process (launched by ar_scorer.py, sandboxed): loads the trained model through the
candidate's `train.load_model(model_dir)` and answers the scorer over two pipes. Nothing computed here is trusted.

    python -I ar_child.py <run tree> <model dir> <fd from scorer> <fd to scorer>

Messages: 4-byte tag, 8-byte little-endian length, payload.
  scorer -> child  BTCH  uint32 B, uint32 T, int32 tokens [B, T]
                   REVL  uint32 K, int32 (row, position) pairs [K, 2]
                   DONE
  child -> scorer  REDY  JSON {"load_seconds": ...}
                   CMIT  uint32 B, T, V; float32 log-sum-exp [B, T]; float32 logit of the next input token [B, T - 1];
                         float32 logits of the last position [B, V]
                   VECS  float32 logits [K, V] at the pairs asked for
                   ERRR  traceback text
"""
import json
import os
import struct
import sys
import time
import traceback


def read_exact(fd, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, min(n - len(buf), 1 << 24))
        if not chunk:
            raise EOFError("scorer closed the pipe")
        buf += chunk
    return bytes(buf)


def recv(fd):
    head = read_exact(fd, 12)
    return head[:4], read_exact(fd, struct.unpack("<Q", head[4:])[0])


def send(fd, tag, payload=b""):
    data = tag + struct.pack("<Q", len(payload)) + payload
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def main():
    tree, model_dir, fd_in, fd_out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    os.chdir(tree)
    sys.path.insert(0, tree)
    device = os.environ.get("AR_EVAL_DEVICE", "cuda")  # "cpu" only in the evaluator's own tests
    try:
        import numpy as np
        import torch
        t0 = time.time()
        import train  # the candidate's module: importing it must not train
        predict = train.load_model(model_dir) if device == "cuda" else train.load_model(model_dir, device=device)
        send(fd_out, b"REDY", json.dumps({"load_seconds": time.time() - t0}).encode())
    except BaseException:
        send(fd_out, b"ERRR", ("loading the model failed:\n" + traceback.format_exc())[-6000:].encode())
        return 1
    logits = None
    try:
        while True:
            tag, payload = recv(fd_in)
            if tag == b"BTCH":
                B, T = struct.unpack_from("<II", payload)
                x = torch.from_numpy(np.frombuffer(payload, dtype=np.int32, offset=8).reshape(B, T).astype(np.int64)).to(device)
                logits = None
                out = predict(x)
                if not torch.is_tensor(out) or out.dim() != 3 or tuple(out.shape[:2]) != (B, T):
                    raise ValueError(f"load_model(...)(idx) returned {type(out).__name__} "
                                     f"{tuple(out.shape) if torch.is_tensor(out) else ''}, expected logits of shape (B, T, vocab)")
                logits = out.detach().to(device=x.device, dtype=torch.float32)
                V = logits.shape[-1]
                lse = torch.logsumexp(logits, dim=-1)
                nxt = logits[:, :-1].gather(-1, x[:, 1:, None]).squeeze(-1)
                last = logits[:, -1]
                send(fd_out, b"CMIT", struct.pack("<III", B, T, V) + lse.cpu().numpy().tobytes()
                     + nxt.cpu().numpy().tobytes() + last.cpu().numpy().tobytes())
            elif tag == b"REVL":
                K = struct.unpack_from("<I", payload)[0]
                pairs = torch.from_numpy(np.frombuffer(payload, dtype=np.int32, offset=4).reshape(K, 2).astype(np.int64))
                vecs = logits[pairs[:, 0].to(logits.device), pairs[:, 1].to(logits.device)]
                send(fd_out, b"VECS", vecs.cpu().numpy().tobytes())
            elif tag == b"DONE":
                return 0
            else:
                raise ValueError(f"unknown message {tag!r}")
    except BaseException:
        try:
            send(fd_out, b"ERRR", traceback.format_exc()[-6000:].encode())
        except OSError:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
