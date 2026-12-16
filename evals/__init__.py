"""Evaluation and red-team harness for the RefundGuard agent.

- schema.py:    the case format (one JSON object per line in evals/datasets/<version>/*.jsonl)
- world.py:     builds a fresh, isolated in-memory database for one case
- truth.py:     ground truth, computed by running the policy engine on the correct interpretation
- simulator.py: the rule-based customer (no LLM, deterministic)
- generate.py:  writes the versioned datasets: python -m evals.generate
"""
