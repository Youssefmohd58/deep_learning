"""Caption decoder training on cached features. Owner: Member 3 (task 3.4); run by Member 2.

Contract (the CLI, task 3.8, calls this exactly like src.training.trainer.train_model):
    summary = train_captioning(cfg, tracker=tracker, run_name=run_name)
`cfg` comes from configs/caption.yaml; `summary` is a dict of final metrics plus the
checkpoint path. Every run is logged through the tracker (MLflow) like Milestone 1.
"""
from __future__ import annotations


def train_captioning(cfg: dict, tracker=None, run_name: str | None = None) -> dict:
    raise NotImplementedError('Task 3.4 (Member 3): train_captioning')
