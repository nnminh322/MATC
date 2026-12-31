"""Trainer callback: append every log dict (rank 0) to <output_dir>/metrics.jsonl for live monitoring/analysis."""
import json
import os
import time

from transformers import TrainerCallback


class JsonlMetricsCallback(TrainerCallback):
    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or not state.is_world_process_zero:
            return
        rec = {"step": state.global_step, "max_steps": state.max_steps, "time": time.time()}
        for k, v in logs.items():
            if isinstance(v, (int, float, str, bool)):
                rec[k] = v
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
