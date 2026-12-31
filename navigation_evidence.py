"""Audit the Navigation training annotations and derive local visual targets.

Run on a local MRCL train JSON or pass --public-train to read the pinned
public split. No model, test examples, image pixels, or generated CoT needed.
The derivation assumes a four-connected rectangular grid, unit moves,
holes as the only obstacles, and a unique shortest path. Offsets are
(row, column) relative to the starting cell. No label is assigned to
unobserved cells. Pairing does not imply the images differ at only two cells.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen

REVISION = "2ad8a8d75e53193bb4b3ea159344b3d2aadefcf4"
URL = f"https://huggingface.co/datasets/MaolinLuo/MRCL/resolve/{REVISION}/Navigation/jsons/train/data.json"
DELTAS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


def step(cell, move):
    dr, dc = DELTAS[move]
    return cell[0] + dr, cell[1] + dc


def local_targets(moves):
    pos = (0, 0)
    route = {pos}
    turns = []
    for i, a in enumerate(moves):
        nxt = step(pos, a)
        if nxt in route:
            raise ValueError("A shortest path cannot repeat a cell")
        if i + 1 < len(moves):
            b = moves[i + 1]
            if a != b:
                if step(nxt, b) == pos:
                    raise ValueError("Backtracking is not shortest")
                turns.append((i, nxt, step(pos, b)))
        pos = nxt
        route.add(pos)
    if any(hole in route for _, _, hole in turns):
        raise ValueError("Inferred obstacle lies on the path")
    return turns


def audit(rows):
    buckets = defaultdict(lambda: defaultdict(list))
    images, prompts = set(), set()
    stats = Counter()
    for row in rows:
        image = row["image"]
        if image in images:
            raise ValueError("Expected unique image paths")
        images.add(image)
        prompt, answer = row["conversations"][0], row["conversations"][-1]
        prompts.add(prompt["value"])
        moves = tuple(a.strip() for a in answer["value"].split(","))
        turns = local_targets(moves)
        stats["maps_with_turns"] += bool(turns)
        stats["turns"] += len(turns)
        stats["distinct_map_hole_offsets"] += len({h for _, _, h in turns})
        if not turns or turns[0][0] != 0:
            continue
        stats["first_two_moves_turn"] += 1
        _, free, hole = turns[0]
        size = re.search(r"frozenlake_s(\d+)_", image)
        if not size:
            raise ValueError(f"No size marker in {image}")
        options = tuple(sorted(moves[:2]))
        key = (prompt["value"], int(size[1]), options, moves[2:])
        buckets[key][moves[0]].append(
            {"image": image, "free_offset": free, "blocked_offset": hole}
        )
    pairs = []
    for (_, size, options, _), groups in sorted(buckets.items()):
        a, b = (sorted(groups[o], key=lambda x: x["image"]) for o in options)
        for x, y in zip(a, b):
            if x["free_offset"] != y["blocked_offset"] or y["free_offset"] != x["blocked_offset"]:
                raise ValueError("Mismatched corner targets")
            # The pair order and all target fields are metadata, never model input.
            pairs.append({"size_marker": size, "maps": [x, y]})
    stats.update(image_paths=len(images), prompts=len(prompts), matched_pairs=len(pairs))
    return dict(stats), pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--train-json", type=Path)
    source.add_argument("--public-train", action="store_true")
    parser.add_argument("--pairs-out", type=Path, help="Optional new JSONL file for the current task only")
    args = parser.parse_args()
    if args.public_train:
        with urlopen(URL, timeout=30) as resp:
            raw = resp.read()
    else:
        raw = args.train_json.read_bytes()
    stats, pairs = audit(json.loads(raw))
    print(json.dumps({"sha256": sha256(raw).hexdigest(), **stats}, indent=2))
    if args.pairs_out:
        with args.pairs_out.open("x", encoding="utf-8") as out:
            for pair in pairs:
                out.write(json.dumps(pair) + "\n")


if __name__ == "__main__":
    main()
