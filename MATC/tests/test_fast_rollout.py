from types import SimpleNamespace as NS

import pytest
import torch

from run import arguments
from scripts.v7 import engine, parallel
from scripts.v7.data import SEQUENCES
from scripts.v7.speed import choose_budget


def test_fast_options_keep_training_protocol():
    turbo = arguments(
        [
            "speed",
            "--engine",
            "vllm",
            "--short-mrcl",
            "--fast-rollout",
            "--batch-sampling",
        ]
    )
    assert (turbo.gen_batch, turbo.kv_gib) == (128, 18)
    old = arguments(["speed", "--engine", "vllm", "--short-mrcl"])
    assert old.gen_batch == 96 and not old.batch_sampling
    for key in [
        "batch",
        "group",
        "max_new_tokens",
        "eval_limit",
        "cal",
        "draws",
        "reward",
        "gate",
        "lr",
        "h",
        "history",
        "image_tokens",
    ]:
        assert getattr(turbo, key) == getattr(old, key)
    with pytest.raises(SystemExit):
        arguments(["speed", "--batch-sampling"])


def test_batch_rng_is_scoped_to_unpaired_updates(monkeypatch):
    p = NS()
    monkeypatch.setattr(
        parallel, "fit_batch", lambda p, rows: getattr(p, "batch_rng", False)
    )
    assert parallel.learn_batch(p, [], batched=True)
    assert not p.batch_rng and not parallel.learn_batch(p, [], batched=False)

    def broken(p, rows):
        assert p.batch_rng
        raise RuntimeError

    monkeypatch.setattr(parallel, "fit_batch", broken)
    with pytest.raises(RuntimeError):
        parallel.learn_batch(p, [], batched=True)
    assert not p.batch_rng


def test_worker_queue_preserves_features_prompt_order_and_rng(monkeypatch):
    seeds = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "manual_seed", seeds.append)
    buf = torch.ones((4, 12))
    ids = [12, 10, 10, 10, 10, 13]
    calls = []

    def gen(prompts, sampling_params, use_tqdm):
        calls.append("generate")
        assert [
            int(r["multi_modal_data"]["image"]["image_embeds"][0, 0]) for r in prompts
        ] == [1, 2]
        assert all(
            x.max_tokens == 2048 and x.top_p == 1 and x.top_k == -1
            for x in sampling_params
        )
        assert [x.seed for x in sampling_params] == (
            [101, 105] if sampling_params[0].temperature == 0.5 else [None, None]
        )
        return [
            NS(
                prompt_token_ids=ids,
                outputs=[
                    NS(index=i, token_ids=[20 + j, i, 2]) for i in reversed(range(x.n))
                ],
            )
            for j, x in enumerate(sampling_params)
        ]

    llm = NS(
        apply_model=lambda fn: calls.append("load"),
        reset_prefix_cache=lambda: True,
        llm_engine=NS(reset_encoder_cache=lambda: None),
        generate=gen,
    )
    for temp, batched, n in [(0.5, False, 4), (0.8, True, 8)]:
        calls.clear()
        staged = []
        for i in [0, 1]:
            buf.fill_(i + 1)
            req = (
                [(ids, [1, 4, 4], n, 101 + i * n)],
                4,
                10,
                [10, 11, 12],
                [2],
                temp,
                2048,
                1.0,
                True,
                batched,
                i == 0,
            )
            out, stats = engine.process_request(llm, {}, buf, req, NS, staged)
            if i == 0:
                assert not out and not calls
        assert not staged and calls == ["load", "generate"]
        assert out == [[20 + j, i, 2] for j in range(2) for i in range(n)]
        assert stats["sync_cache_s"] >= 0 and stats["vllm_s"] >= 0
    assert seeds == [101]


def test_sampler_selection_and_budget():
    pairs = {
        name: {
            "fast_s": 48,
            "standard_s": 70,
            "batched_s": 20,
            "seeded_s": 27,
            "batched_tokens": 160000,
            "seeded_tokens": 170000,
            "gradients": {
                s: {"cosine": 1, "relative_l2": 0} for s in ["text", "vision"]
            },
        }
        for name in SEQUENCES["mrcl"]
    }
    cfg = choose_budget(pairs, 52200)
    assert cfg["batch_sampling"] and cfg["fast_fit"]
    assert 504 <= cfg["short_steps"] < 602
    assert cfg["target_margin_minutes"]["504"] > 0 > cfg["target_margin_minutes"]["602"]
    # Short outputs alone do not imply a faster sampler.
    for r in pairs.values():
        r["batched_tokens"] = 90000
    cfg = choose_budget(pairs, 52200)
    assert not cfg["batch_sampling"] and cfg["weighted_fit_s"] == 55
