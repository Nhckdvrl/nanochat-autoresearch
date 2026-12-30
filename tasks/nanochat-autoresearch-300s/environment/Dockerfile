# Task image: the benchmark image plus the pinned data and tokenizer, downloaded and verified at build time.
# The result contains CC BY-NC 4.0 material: keep it local, never push it to a registry.
# Build the base image first (from the repository root):
#   docker build -t nanochat-autoresearch:cuda12.8 -f docker/Dockerfile.nanochat-autoresearch .
FROM nanochat-autoresearch:cuda12.8
RUN ar-prepare-data
WORKDIR /workspace
