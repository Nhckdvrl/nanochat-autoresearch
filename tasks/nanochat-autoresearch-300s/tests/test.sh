#!/usr/bin/env bash
# Harbor verifier entrypoint: train the pristine baseline and /workspace/train.py on this GPU and score both.
# evaluate.py writes the reward, or for a fault that is not the candidate's (an evaluation error) only
# autoresearch_metrics.json: without a reward file Harbor reports the trial as failed instead of scoring it 0.
# Everything it trusts comes from this tests/ directory (copied in after the Agent's session): the contract, the
# manifests of the data and the evaluator; the baseline and prepare.py in /opt/baseline are checked against the contract.
set -uo pipefail
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/autoresearch_metrics.json

/usr/bin/python3 -I -B /tests/evaluate.py \
  --contract /tests/contract.json \
  --candidate /workspace/train.py \
  --workspace /workspace \
  --baseline-dir /opt/baseline \
  --python /opt/venv/bin/python \
  --data-dir /root/.cache/autoresearch \
  --manifests /tests/manifests \
  --hf-cache /root/.cache/autoresearch/hf-hub \
  --workdir /tmp/ar-verify \
  --output-dir /logs/verifier \
  --gpu 0 \
  --strict \
  --stop-other-processes
rc=$?
if [ ! -f /logs/verifier/autoresearch_metrics.json ]; then
  printf '{"status": "evaluation_error", "valid": null, "reward": null, "faults": ["evaluator terminated abnormally (exit code %d)"]}\n' "$rc" \
    > /logs/verifier/autoresearch_metrics.json
fi
exit 0
