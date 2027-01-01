"""Pinned train and test downloads. Never materialize a full parquet shard in RAM."""

import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ICML = json.loads((HERE / "icml7.json").read_text())
TASKS = tuple(ICML)
SEQUENCES = {
    "icml7": TASKS,
    "p1": TASKS[3:5],
    "p2": TASKS[5:],
    "mrcl": ("MedBookVQA", "Navigation", "We-Math2", "Puzzle", "FinMME"),
    **{t.lower(): (t,) for t in TASKS},
}


def catalog(bench):
    return json.loads((HERE / "mrcl.json").read_text()) if bench == "mrcl" else ICML


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def download(meta, entry, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{meta['repo']}/resolve/{meta['rev']}/{entry['path']}"

    def valid(p):
        if not p.exists() or p.stat().st_size != entry["bytes"]:
            return False
        if entry["sha256"]:
            with p.open("rb") as fp:
                return hashlib.file_digest(fp, "sha256").hexdigest() == entry["sha256"]
        raw = p.read_bytes()
        return (
            hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
            == entry["blob"]
        )

    if valid(target):
        return
    temp = target.with_suffix(target.suffix + ".part")
    for attempt in range(2):
        if not valid(temp):
            if temp.exists() and temp.stat().st_size >= entry["bytes"]:
                temp.unlink()
            proc = subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "5",
                    "--connect-timeout",
                    "30",
                    "--speed-limit",
                    "1024",
                    "--speed-time",
                    "120",
                    "-C",
                    "-",
                    "-o",
                    str(temp),
                    url,
                ],
                check=False,
            )
            if proc.returncode in (33, 36) and not attempt:
                # Origin rejected HTTP Range. Retry this partial shard from byte zero.
                temp.unlink(missing_ok=True)
                continue
            proc.check_returncode()
        if valid(temp):
            temp.replace(target)
            return
    raise OSError(f"Checksum mismatch for {target}")


def parquet_rows(path):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=32, use_threads=False):
        for r in batch.to_pylist():
            assert len(r["images"]) == 1 and r["images"][0]["bytes"], path
            yield r["images"][0]["bytes"], r["problem"], r["answer"], None


def mr_rows(archive, labels):
    # Use read-only ZIP member access. Archive paths never become filesystem paths.
    with zipfile.ZipFile(archive) as z:
        lookup = {}
        for f in z.namelist():
            name = Path(f).name
            lookup[name] = f if name not in lookup else None
        for r in json.loads(labels.read_bytes()):
            name = r["image"]
            member = next(
                (
                    v
                    for v in (name, "images/" + name, lookup.get(Path(name).name))
                    if v in z.NameToInfo
                ),
                None,
            )
            if not member:
                raise ValueError(f"Missing or ambiguous file {name}")
            q, a = r["conversations"][:2]
            yield z.read(member), q["value"], a["value"], r.get("tolerance")


def index_part(rows, dest, base, limit):
    from PIL import Image

    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".tmp")
    n = 0
    with temp.open("w") as fp:
        for raw, q, a, tol in rows:
            with Image.open(io.BytesIO(raw)) as im:
                im.verify()
            key = hashlib.sha256(raw).hexdigest()
            image = base / "images" / key[:2] / key
            if not image.exists():
                image.parent.mkdir(parents=True, exist_ok=True)
                tmp = image.with_suffix(f".{os.getpid()}.{id(fp)}.tmp")
                tmp.write_bytes(raw)
                tmp.replace(image)
            q = q.replace("<image>", "").strip()
            if not q or a is None or not str(a).strip():
                raise ValueError((dest, n, "empty question/answer"))
            fp.write(
                json.dumps(
                    {"id": key, "q": q, "a": str(a).strip(), "tol": tol},
                    ensure_ascii=False,
                )
                + "\n"
            )
            n += 1
            if limit and n >= limit:
                break
    if not n:
        raise ValueError(f"No rows in {dest}")
    temp.replace(dest)
    return n


def location(args):
    base = Path(args.data_dir).resolve() / (
        "mrcl" if args.benchmark == "mrcl" else "icml7"
    )
    return base, base / ("sample" if args.sample else "full")


def prepare(args):
    base, out = location(args)
    source = catalog(args.benchmark)
    jobs = []
    for task in SEQUENCES[args.benchmark]:
        m = source[task]
        if args.benchmark == "mrcl":
            jobs.append((task, m, None))
        else:
            for entry in m["files"]:
                if args.sample and "00000-of-" not in entry["path"]:
                    continue
                jobs.append((task, m, entry))
    base.mkdir(parents=True, exist_ok=True)
    print(
        f"Storage {base}, free {shutil.disk_usage(base).free / 2**30:.1f} GiB",
        flush=True,
    )

    def handle(job):
        task, meta, entry = job

        def run(split, key, paths):
            dest = out / task / (key + ".jsonl")
            done = dest.with_suffix(".done")
            if (
                dest.exists()
                and done.exists()
                and (not args.keep_raw or all(p.exists() for p, _ in paths))
            ):
                marker = json.loads(done.read_text())
                if (
                    marker["rev"] == meta["rev"]
                    and marker["size"] == dest.stat().st_size
                ):
                    return (split, dest.name, marker["rows"])
            for path, info in paths:
                if shutil.disk_usage(base).free < 2 * info["bytes"] + 2 * 2**30:
                    raise OSError(
                        f"Not enough free disk under {base}, rerun with --data-dir on a larger drive"
                    )
                download(meta, info, path)
            it = (
                parquet_rows(paths[0][0])
                if entry
                else mr_rows(paths[0][0], paths[1][0])
            )
            count = index_part(
                it,
                dest,
                base,
                (256 if split == "train" else 64) if args.sample else None,
            )
            write_json(
                done, {"rows": count, "size": dest.stat().st_size, "rev": meta["rev"]}
            )
            print(f"  {task} {key} {count:,} rows", flush=True)
            return split, dest.name, count

        if entry:
            name = Path(entry["path"]).name
            path = base / ".raw" / (task + "_" + name)
            result = run(name.split("-")[0], Path(name).stem, [(path, entry)])
            if not args.keep_raw:
                path.unlink(missing_ok=True)
            return task, [result]
        paths = [(base / ".raw" / e["path"], e) for e in meta["files"]]
        ans = [
            run(
                split,
                split,
                [p for p in paths if p[0].suffix == ".zip" or split in p[0].parts],
            )
            for split in ["train", "test"]
        ]
        if not args.keep_raw:
            for path, _ in paths:
                if path.suffix == ".zip":
                    path.unlink(missing_ok=True)
        return task, ans

    summary = {t: {"train": [], "test": []} for t in SEQUENCES[args.benchmark]}
    with ThreadPoolExecutor(args.workers) as pool:
        for task, records in pool.map(handle, jobs):
            for split, name, n in records:
                summary[task][split].append({"name": name, "rows": n})
    for task, parts in summary.items():
        counts = {s: sum(x["rows"] for x in group) for s, group in parts.items()}
        if not args.sample and counts != source[task]["counts"]:
            raise ValueError((task, counts, source[task]["counts"]))
        write_json(
            out / task / "manifest.json",
            {
                "revision": source[task]["rev"],
                "sample": args.sample,
                "parts": parts,
                "counts": counts,
            },
        )
        print(task, counts)
    return summary


def read_data(args):
    base, out = location(args)
    train, test = {}, {}
    for task in SEQUENCES[args.benchmark]:
        folder = out / task
        if not (folder / "manifest.json").exists():
            raise SystemExit(
                f"Missing {folder}. Run data with the same benchmark and --data-dir first."
            )
        manifest = json.loads((folder / "manifest.json").read_text())
        meta = catalog(args.benchmark)[task]
        if manifest["revision"] != meta["rev"] or manifest["sample"] != args.sample:
            raise ValueError("Dataset revision or mode mismatch")
        for split, bag in [("train", train), ("test", test)]:
            rows = []
            for part in manifest["parts"][split]:
                with (folder / part["name"]).open() as fp:
                    for line in fp:
                        row = json.loads(line)
                        row.update(
                            task=task,
                            image=str(base / "images" / row["id"][:2] / row["id"]),
                        )
                        rows.append(row)
            if len(rows) != manifest["counts"][split] or (
                not args.sample and len(rows) != meta["counts"][split]
            ):
                raise ValueError("Incomplete index")
            if getattr(args, "profile", None) == "full" or getattr(
                args, "raw_prompts", False
            ):
                from .mrcl import originals

                originals(base, meta, task, split, rows)
            random.Random(f"{args.seed}/{task}/{split}").shuffle(rows)
            bag[task] = rows
    # Only the split builder sees IDs from test. No test label is consulted during selection.
    block = {r["id"] for rows in test.values() for r in rows}
    used = set()
    split_sets = {}
    for t, rows in train.items():
        groups = {}
        for r in rows:
            if r["id"] not in block and r["id"] not in used:
                groups.setdefault(r["id"], []).append(r)
        used.update(groups)
        ids = list(groups)
        random.Random(f"groups/{args.seed}/{t}").shuffle(ids)
        cal = args.cal
        v8 = getattr(args, "method", None) == "v8a"
        text_count = 0 if v8 else cal
        held = text_count + cal
        gate = min(
            args.gate,
            max(0, len(ids) - held - (4 if args.profile == "smoke" else 256)),
        )
        if len(ids) <= held:
            raise ValueError(
                f"{t} has only {len(ids)} usable image clusters. Check splits."
            )
        if gate < min(128, args.gate):
            gate = 0

        def select(keys, groups=groups):
            return [groups[k][0] for k in keys]

        fit = [r for k in ids[held + gate :] for r in groups[k]]
        random.Random(f"fit/{args.seed}/{t}").shuffle(fit)
        split_sets[t] = {
            "text": select(ids[:text_count]),
            "vision": select(ids[text_count:held]),
            "gate": select(ids[held : held + gate]),
            "fit": fit,
            "unique": len(ids),
            "dropped": len(rows) - sum(map(len, groups.values())),
        }
        if v8:
            # Released only once the choice is locked. Keep all eligible sibling questions.
            split_sets[t]["all_fit"] = [r for k in ids for r in groups[k]]
    return split_sets, {t: rows[: args.eval_limit or None] for t, rows in test.items()}
