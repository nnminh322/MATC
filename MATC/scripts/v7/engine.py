"""Synchronous Qwen3-VL rollouts. One isolated, single-GPU vLLM per trainer.

The trainer owns all parameters and always computes the complete visual features.
The child reads live weights over CUDA IPC only while the trainer is blocked.
"""

import os
import socket
import subprocess
import sys
import time
from importlib.metadata import version
from multiprocessing.connection import Connection
from pathlib import Path

import torch

VERSION = "0.17.1"


def image_placeholder(ids, token, size):
    start = ids.index(token)
    if ids.count(token) != size or ids[start : start + size] != [token] * size:
        raise ValueError("Expected one contiguous Qwen3-VL image matching its grid")
    return ids[:start] + [token] + ids[start + size :]


def requests(rows, temp, limit=32):
    # Coalesce consecutive copies only. Never conflate two questions about one image.
    block = []
    for row in rows:
        if temp and block and row is block[-1][0]:
            block[-1][1] += 1
        else:
            if len(block) == limit:
                yield block
                block = []
            block.append([row, 1])
    if block:
        yield block


def share(tensor):
    # torch 2.10 CUDA reducer. The worker sees only this rank's GPU, as cuda:0.
    from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor

    rebuild, args = reduce_tensor(tensor.detach())
    if rebuild is not rebuild_cuda_tensor or len(args) != 15:
        raise RuntimeError("Unexpected CUDA IPC layout. Use torch 2.10.0")
    return (*args[:6], 0, *args[7:])


def child_env(index):
    env = os.environ.copy()
    devices = env.get("CUDA_VISIBLE_DEVICES")
    device = devices.split(",")[index].strip() if devices else str(index)
    for key in list(env):
        if key.startswith(("TORCHELASTIC_", "VLLM_DP_")) or key in {
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "LOCAL_WORLD_SIZE",
            "GROUP_RANK",
            "ROLE_RANK",
            "ROLE_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
        }:
            del env[key]
    env.update(
        CUDA_VISIBLE_DEVICES=device,
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        TOKENIZERS_PARALLELISM="false",
    )
    return env


class Rollouts:
    def __init__(self, policy):
        if version("vllm") != VERSION:
            raise RuntimeError(f"Install requirements-vllm.txt for vLLM {VERSION}")
        a = policy.a
        config = policy.model.config
        width = config.text_config.hidden_size * (
            1 + len(config.vision_config.deepstack_visual_indexes)
        )
        self.block_size = min(128, a.gen_batch) if a.rtx96 else 32
        if a.method == "v8a":
            # One fit block has 64 distinct local prompts. Keep the IPC buffer
            # independent of the decoder concurrency and queue at most two buffers.
            self.block_size = 64
        self.buffer = torch.empty(
            (self.block_size * a.image_tokens, width),
            device=policy.device,
            dtype=torch.bfloat16,
        )
        self.params = {
            k: v
            for k, v in policy.model.named_parameters()
            if not k.startswith("model.visual.")
        }
        self.pointers = {k: v.data_ptr() for k, v in self.params.items()}
        parent, child = socket.socketpair()
        self.conn = Connection(parent.detach())
        with child:
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "scripts.v7.engine", str(child.fileno())],
                cwd=Path(__file__).resolve().parents[2],
                pass_fds=(child.fileno(),),
                env=child_env(torch.cuda.current_device()),
            )
        try:
            options = {
                "model": str(Path(a.model).resolve())
                if Path(a.model).exists()
                else a.model,
                "revision": config._commit_hash,
                "dtype": "bfloat16",
                "tensor_parallel_size": 1,
                "distributed_executor_backend": "uni",
                "generation_config": "vllm",
                "max_model_len": 4096 + a.max_new_tokens,
                "max_num_seqs": a.gen_batch,
                "max_num_batched_tokens": 8192,
                "enable_prefix_caching": True,
                "enable_mm_embeds": True,
                "limit_mm_per_prompt": {"image": 1, "video": 0},
                "mm_processor_cache_gb": 0,
                "skip_mm_profiling": True,
                "gpu_memory_utilization": 0.35,
                "kv_cache_memory_bytes": a.kv_gib * 2**30,
                "enforce_eager": a.eager,
                "seed": a.seed,
                "disable_log_stats": not (a.method == "v8a" and a.command == "speed"),
            }
            torch.cuda.synchronize()
            self.call(
                (
                    options,
                    {k: share(v) for k, v in self.params.items()},
                    share(self.buffer),
                )
            )
        except BaseException:
            self.close()
            raise

    def call(self, item):
        try:
            self.conn.send(item)
            return self.conn.recv()
        except (BrokenPipeError, EOFError, ConnectionResetError) as e:
            raise RuntimeError(
                "vLLM stopped. Check worker traceback, CUDA IPC and memory."
            ) from e

    def close(self):
        self.conn.close()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

    @torch.no_grad()
    def generate(self, p, rows, temp):
        model = p.model
        cfg = model.config
        if any(
            v.data_ptr() != self.pointers[k]
            for k, v in model.named_parameters()
            if not k.startswith("model.visual.")
        ):
            raise RuntimeError(
                "Training parameter storage changed. Cannot reuse CUDA handles"
            )
        eos = p.eos.tolist()
        forbidden = [cfg.image_token_id, cfg.video_token_id, cfg.vision_start_token_id]
        result = []
        v8 = getattr(p.a, "method", None) == "v8a"
        fast = v8 or getattr(p.a, "fast_rollout", False)
        queue_limit = 128 if v8 else 256
        batch_rng = not v8 and fast and getattr(p, "batch_rng", False) and temp == 0.8
        timing = {
            "visual_prepare_s": 0.0,
            "worker_s": 0.0,
            "sync_cache_s": 0.0,
            "vllm_s": 0.0,
        }
        # manual_seed in learn/calibrate/gate controls requests, also after resume.
        seed = int(torch.randint(2**60, (), dtype=torch.int64))
        size = getattr(self, "block_size", 32)
        blocks = list(requests(rows, temp, size))
        # Queue multiple IPC buffers together for gate/test/history. One blocking
        # generate per queue instead of waiting for the longest sample
        # at every buffer boundary. Do not enlarge the on-device image buffer.
        pending = 0
        refresh = True
        for index, block in enumerate(blocks):
            started = time.perf_counter()
            records = []
            offset = 0
            for pos in range(0, len(block), 4):
                subset = block[pos : pos + 4]
                inp = p.encode([r for r, _ in subset])
                base, deep = p.visual(
                    inp["pixel_values"].to(p.visual.dtype),
                    grid_thw=inp["image_grid_thw"],
                )
                merged = torch.cat([base, *deep], dim=1)
                self.buffer[offset : offset + len(merged)].copy_(merged)
                offset += len(merged)
                for (r, n), grid in zip(
                    subset, inp["image_grid_thw"].tolist(), strict=True
                ):
                    ids = p.encoded(r)["input_ids"][0].tolist()
                    records.append((ids, grid, n, seed))
                    seed += n
            if offset != sum(ids.count(cfg.image_token_id) for ids, *_ in records):
                raise RuntimeError("Mismatched visual features")
            torch.cuda.synchronize()
            prepared = time.perf_counter()
            timing["visual_prepare_s"] += prepared - started
            request = (
                records,
                offset,
                cfg.image_token_id,
                forbidden,
                eos,
                temp,
                p.a.max_new_tokens,
                p.penalty(temp),
                refresh,
            )
            if fast:
                pending += len(block)
                more = (
                    index + 1 < len(blocks)
                    and pending + len(blocks[index + 1]) <= queue_limit
                )
                data, stats = self.call((*request, batch_rng, more))
                for k, v in stats.items():
                    timing[k] = timing.get(k, 0) + v
                if not more:
                    timing["submissions"] = timing.get("submissions", 0) + 1
                    pending = 0
                    refresh = False
            else:
                data = self.call(request)
                refresh = False
            timing["worker_s"] += time.perf_counter() - prepared
            for tokens in data:
                if (
                    not tokens
                    or len(tokens) > p.a.max_new_tokens
                    or (len(tokens) < p.a.max_new_tokens and tokens[-1] not in eos)
                    or any(t in forbidden for t in tokens)
                ):
                    raise RuntimeError("Unexpected vLLM stop or visual token")
            result.extend(data)
        if len(result) != len(rows):
            raise RuntimeError("vLLM failed to return the full group")
        if fast:
            p.rollout_profile = {k: round(v, 4) for k, v in timing.items()}
            p.rollout_profile["batched_rng"] = batch_rng
        return result


def sync(model, params):
    # TP=1. Native Qwen3 loader packs q/k/v and gate/up. Vision and merger outputs
    # are supplied by the trainer, including all DeepStack levels.
    loaded = model.load_weights(iter(params.items()))
    expected = {
        k for k, _ in model.named_parameters() if k.startswith("language_model.")
    }
    if not expected or expected - loaded:
        raise RuntimeError(
            f"vLLM did not load the complete decoder: {sorted(expected - loaded)[:5]}"
        )


def preemptions(llm):
    # vLLM 0.17.1 exposes counters only when statistics are enabled.
    try:
        metrics = llm.get_metrics()
    except (AttributeError, AssertionError, RuntimeError, NotImplementedError):
        return None
    return next((m.value for m in metrics if m.name == "vllm:num_preemptions"), None)


def decode(
    llm, params, buf, request, sampling, *, batch_rng=False, staged=(), timing=None
):
    begin = time.perf_counter()
    records, end, token, forbidden, eos, temp, cap, penalty, refresh = request
    # The parent is blocked for this entire generate() call. A new call (including
    # a different trial or a restore) always reloads weights and invalidates caches.
    if refresh:
        llm.apply_model(lambda model: sync(model, params))
        if not llm.reset_prefix_cache():
            raise RuntimeError("Failed to flush KV after synchronizing policy")
        llm.llm_engine.reset_encoder_cache()
    if timing is not None:
        torch.cuda.synchronize()
        timing["sync_cache_s"] = time.perf_counter() - begin
    # vLLM's offline multimodal input parser expects CPU feature tensors.
    last_features = buf[:end].cpu()
    prompts, settings = [], []
    all_records = []
    for group, features in [*staged, (records, last_features)]:
        all_records.extend(group)
        start = 0
        for ids, grid, n, seed in group:
            count = grid[0] * grid[1] * grid[2] // 4
            prompts.append(
                {
                    "prompt_token_ids": image_placeholder(ids, token, count),
                    "multi_modal_data": {
                        "image": {
                            "image_embeds": features[start : start + count],
                            "image_grid_thw": torch.tensor([grid], dtype=torch.long),
                        }
                    },
                }
            )
            start += count
            settings.append(
                sampling(
                    n=n,
                    temperature=temp,
                    top_p=1.0,
                    top_k=-1,
                    repetition_penalty=penalty,
                    seed=None if batch_rng else seed,
                    max_tokens=cap,
                    stop_token_ids=eos,
                    detokenize=False,
                    logit_bias={k: -float("inf") for k in forbidden},
                )
            )
        if start != len(features):
            raise RuntimeError("Image grid sizes do not match DeepStack")
    if batch_rng:
        # One worker and one GPU. vLLM's unseeded-request sampler draws an
        # independent exponential for each (sequence, vocab item) in one op.
        # Reset only this worker's CUDA stream of random numbers per submission.
        if temp != 0.8:
            raise ValueError("Batch sampling is for unpaired fit only")
        torch.cuda.manual_seed(all_records[0][3])
    before = preemptions(llm) if getattr(llm, "matc_measure_cache", False) else None
    started = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params=settings, use_tqdm=False)
    if timing is not None:
        timing["vllm_s"] = time.perf_counter() - started
        if before is not None:
            after = preemptions(llm)
            if after is not None:
                timing["preemptions"] = int(after - before)
    answers = []
    for (ids, _, n, _), output in zip(all_records, outputs, strict=True):
        if list(output.prompt_token_ids) != ids:
            raise RuntimeError("vLLM and training prompt tokens differ")
        ordered = sorted(output.outputs, key=lambda x: x.index)
        if [o.index for o in ordered] != list(range(n)):
            raise RuntimeError("Incomplete rollout group")
        answers.extend(list(o.token_ids) for o in ordered)
    return answers


def process_request(llm, params, buf, request, sampling, staged):
    if len(request) == 9:
        return decode(llm, params, buf, request, sampling)
    *item, batched, more = request
    timing = {}
    if more:
        # IPC buffer is reused by the trainer as soon as the reply is sent.
        staged.append((item[0], buf[: item[1]].to("cpu", copy=True)))
        return [], timing
    answers = decode(
        llm,
        params,
        buf,
        item,
        sampling,
        batch_rng=batched,
        staged=staged,
        timing=timing,
    )
    staged.clear()
    return answers, timing


def worker(conn):
    from torch.multiprocessing.reductions import rebuild_cuda_tensor
    from vllm import LLM, SamplingParams

    options, weights, buffer = conn.recv()
    llm = LLM(**options)
    llm.matc_measure_cache = not options["disable_log_stats"]
    params = {k: rebuild_cuda_tensor(*args) for k, args in weights.items()}
    buf = rebuild_cuda_tensor(*buffer)
    try:
        conn.send(True)
        staged = []
        while True:
            try:
                request = conn.recv()
            except EOFError:
                break
            with torch.inference_mode():
                replies = process_request(
                    llm, params, buf, request, SamplingParams, staged
                )
                torch.cuda.synchronize()
            conn.send(replies)
    finally:
        del params, buf
        conn.close()


if __name__ == "__main__":
    worker(Connection(int(sys.argv[1])))
