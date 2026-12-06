"""Colourisation training. Owner: Member 2 (tasks 2.2-2.4).

Contract (the CLI, task 3.8, calls this exactly like src.training.trainer.train_model):
    summary = train_colorization(cfg, tracker=tracker, run_name=run_name)
`cfg` comes from configs/colorization.yaml; `summary` is a dict of final metrics plus the
checkpoint path. Every run is logged through the tracker (MLflow) like Milestone 1.
"""
from __future__ import annotations


def train_colorization(cfg: dict, tracker=None, run_name: str | None = None) -> dict:
    raise NotImplementedError('Tasks 2.2-2.4 (Member 2): train_colorization')
