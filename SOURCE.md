# Provenance

| item | source | pinned to |
| --- | --- | --- |
| training code | https://github.com/karpathy/autoresearch (MIT, as its README states) | `228791fb499afffb54b46200aca536f79142f117` |
| `prepare.py` | upstream, unchanged | SHA-256 `4f2ba9cbb8ba8c4a3d35be405a913e2f3be3af9aea103ed52ef7b2a662058150` |
| baseline patch `patches/autoresearch-228791f-to-baseline.patch` | this repository | SHA-256 `15dda8c1bb85f4667071130f52cc19279d1052ac874b965010cded9e07d27842`; `train.py` after it: `5cf66b03f21291704b0d626c385be2403bf56968337266fef274b6c41efc0705` |
| patch contents | `train.py` only: a wall-clock deadline counted from launch (`AR_DEADLINE`), saving to `AR_MODEL_DIR`, `load_model`, training behind `if __name__ == "__main__"`, and nanochat's SDPA fallback for GPUs without a FlashAttention-3 build | |
| data | https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle (card: `license: mit`; original NVIDIA ClimbMix: CC BY-NC 4.0) | revision `915333b4f8b8684f39aeaafea600fea6f43fb703`; training shards 0–9 and validation shard 6542 in `manifests/data-sha256.txt`; the hidden shard of an evaluation is drawn from 10–6541 and checked against the hub's SHA-256 at the same revision |
| tokenizer | trained by the frozen `prepare.py` | `manifests/tokenizer-sha256.txt` |
| attention kernels (GPUs with compute capability up to 9.0) | https://huggingface.co/kernels-community/flash-attn3, https://huggingface.co/varunneal/flash-attention-3 | `e29f138fc363b396e5d2706c8a5f6fa7d36f41e0`, `de87b9b5af06dd9984df595bef90b2eba44b181a` (as autoresearch-infra) |
| Python | upstream `.python-version` | 3.10 (uv's CPython 3.10.20) |
| base image | `nvidia/cuda:12.8.1-devel-ubuntu22.04` | digest `sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97` |
| uv | https://github.com/astral-sh/uv | 0.13.12, SHA-256 `0bc2e0afabc7791518b20545e54bc5dec8c401b4063ce4b5060133a73210f8ee` |
| Harbor | https://github.com/harbor-framework/harbor | `harbor==0.23.0` |
| published references (not reproduced here) | ERNIE Evolve, https://github.com/ernie-research/ERNIE-Evolve-Results (`nanochat-autoresearch/`): val_bpb 0.8763 on one NVIDIA B200, 300 s of training under upstream's rule; community best 0.8878 as listed by the quest | |
