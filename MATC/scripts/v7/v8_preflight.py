"""Check both physical GPUs before torchrun starts. Never evict other jobs."""

import os
import subprocess


def inspect_cards(devices, query):
    cards = devices.split(",")
    if len(cards) != 2 or not all(c.isdigit() or c.startswith("GPU-") for c in cards):
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to two GPU indices or UUIDs")
    seen = set()
    for card in cards:
        raw = query(card, "--query-gpu=index,uuid,memory.used,memory.total")
        index, uuid, used, total = map(str.strip, raw.split(","))
        if uuid in seen:
            raise SystemExit("Select two distinct cards")
        seen.add(uuid)
        pids = query(card, "--query-compute-apps=pid").strip()
        print(
            f"GPU {index}: {used}/{total} MiB used, compute PIDs {pids.splitlines()}",
            flush=True,
        )
        if pids or int(used) > 1024 or int(total) < 94000:
            raise SystemExit(
                "V8-A needs two idle 96 GB cards. No job started. Retry when available."
            )


def smi(card, query):
    return subprocess.check_output(
        ["nvidia-smi", "-i", card, query, "--format=csv,noheader,nounits"], text=True
    ).strip()


if __name__ == "__main__":
    inspect_cards(os.environ["CUDA_VISIBLE_DEVICES"], smi)
