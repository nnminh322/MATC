"""Qwen2.5-VL, single on-policy GRPO step per rollout batch."""

import re
import time
from fractions import Fraction
from functools import lru_cache

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence

from src.matc_visual import (
    SpatialMeanVisualHook,
    compute_visual_token_weights,
)

from .diagnostics import concentration, contrast
from .fit_plan import plan

INSTRUCTION = (
    "\nReason inside <think>...</think>. Then put the final answer alone in "
    r"\boxed{...}. Follow the requested answer type inside the box."
)


def boxed(text):
    start = text.rfind("\\boxed{")
    if start < 0:
        return ""
    start += 7
    level = 1
    for k in range(start, len(text)):
        level += int(text[k] == "{") - int(text[k] == "}")
        if level == 0:
            return text[start:k].strip()
    return ""


def clean(s):
    s = " ".join(s.casefold().strip().strip("$").split())
    return re.sub(r"^\\(?:text|mathrm|mathbf)\{(.*)\}$", r"\1", s).strip()


def number(s):
    s = re.sub(r"^\\d?frac\{(-?\d+)\}\{(\d+)\}$", r"\1/\2", s)
    if len(s) < 80 and re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+|\d+/\d+)", s):
        try:
            return Fraction(s)
        except (ZeroDivisionError, ValueError):
            pass
    return None


def equivalent(x, y, tol=None):
    if x == y:
        return bool(x)
    a, b = number(x), number(y)
    return a is not None and b is not None and abs(a - b) <= float(tol or 0)


def score(text, row):
    # No eval / expression parser on generated strings.
    pred = clean(boxed(text))
    target = clean(row["a"])
    fmt = bool(
        pred
        and re.fullmatch(
            r"<think>.*?</think>.*?\\boxed\{.*\}.*", text.strip(), re.DOTALL
        )
    )
    acc = 0.0
    if pred:
        if row["task"] == "We-Math2":
            a, b = pred.split(";"), target.split(";")
            if len(a) == len(b):
                acc = sum(equivalent(x.strip(), y.strip()) for x, y in zip(a, b)) / len(
                    b
                )
        elif row["task"] == "FinMME" and "," in target:
            x, y = (
                {p.strip() for p in v.split(",") if p.strip()} for v in [pred, target]
            )
            acc = 1.0 if x == y else 0.5 if x and x < y else 0.0
        elif row["task"] == "Navigation":
            acc = float(pred.replace(" ", "") == target.replace(" ", ""))
        else:
            acc = float(equivalent(pred, target, row.get("tol")))
    return acc, float(fmt), float(bool(pred))


def advantage(r):
    return (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)


def objective(lp, ref, adv, weight, total):
    # At the sole on-policy step the old-policy ratio is exactly one, inside both clips.
    ratio = (lp - lp.detach()).exp()
    b = ref - lp
    return ((-adv[:, None] * ratio + 0.01 * (b.expm1() - b)) * weight).sum() / total


def load_image(path, budget):
    with Image.open(path) as im:
        im.thumbnail((max(128, int(budget**0.5) * 56),) * 2)
        return im.convert("RGB")


class Policy:
    def __init__(self, model, processor, a):
        self.model = model.requires_grad_(False).eval()
        self.processor = processor
        self.device = next(model.parameters()).device
        self.processor.tokenizer.padding_side = "left"
        self.a = a
        self.visual = model.model.visual
        self.patch = 32 if a.backbone.startswith("q3") else 28
        self.mode = "train" if a.profile == "full" else "v7"
        self.capture = None
        self.engine = None
        self.answer_adv = None
        self.ref = None
        self.tokens = self.completions = 0
        self.truncated = 0
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.pad = processor.tokenizer.pad_token_id
        eos = model.generation_config.eos_token_id
        self.eos = torch.tensor(
            eos if isinstance(eos, list) else [eos], device=self.device
        )

        self.encode_one = lru_cache(
            maxsize=16 if getattr(a, "method", None) == "v8a" else 32
        )(self._encode_one)

    def _encode_one(self, path, question, task=None, mode="v7"):
        full = mode in ("train", "eval")
        instruction = (
            INSTRUCTION
            if mode != "short"
            else r" Give only the final answer in \boxed{...}."
        )
        # Reuse CPU patch tensors across all G rollouts, teacher forcing and visual probes.
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question + instruction},
                ],
            }
        ]
        if full:
            from .mrcl import content

            messages[0]["content"] = content(task, question, mode == "train")
            with Image.open(path) as im:
                image = im.convert("RGB")
        else:
            image = load_image(path, self.a.image_tokens)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=[image],
            **(
                {
                    "min_pixels": (128 if mode == "train" else 8) * self.patch**2,
                    "max_pixels": self.a.image_tokens * self.patch**2,
                }
                if full
                else {}
            ),
            return_tensors="pt",
        )
        if inputs.input_ids.shape[1] > 4096:
            raise ValueError(
                f"Prompt longer than 4096 tokens for {path}. Inspect before raising the cap."
            )
        return inputs

    def encoded(self, r):
        question = r["raw"] if self.mode in ("train", "eval") else r["q"]
        return self.encode_one(r["image"], question, r["task"], self.mode)

    def encode(self, rows):
        records = [self.encoded(r) for r in rows]
        # Each source contains a single image. Preserve image order and left-pad text.
        result = {
            key: pad_sequence(
                [r[key][0] for r in records],
                batch_first=True,
                padding_value=fill,
                padding_side="left",
            )
            for key, fill in (("input_ids", self.pad), ("attention_mask", 0))
        }
        for key in ("pixel_values", "image_grid_thw"):
            result[key] = torch.cat([r[key] for r in records])
        return {k: v.to(self.device) for k, v in result.items()}

    @torch.no_grad()
    def sample(self, rows, temp):
        old = self.mode
        if self.a.profile == "full" and temp in (0, 0.5) and self.mode != "short":
            self.mode = "eval"
        try:
            return self._sample(rows, temp)
        finally:
            self.mode = old

    def penalty(self, temp):
        if self.mode == "eval" and temp == 0.0:
            return getattr(self.a, "eval_repetition_penalty", 1.0)
        return 1.0

    def _sample(self, rows, temp):
        self.model.eval()
        if self.engine is not None:
            return self._continuous_sample(rows, temp)
        answers = []
        metrics = []
        cfg = self.model.config
        for start in range(0, len(rows), self.a.gen_batch):
            group = rows[start : start + self.a.gen_batch]
            inputs = self.encode(group)
            ids = self.model.generate(
                **inputs,
                max_new_tokens=self.a.max_new_tokens,
                do_sample=bool(temp),
                **(
                    {"temperature": temp, "top_p": 1.0, "top_k": 0}
                    if temp
                    else {"temperature": None, "top_p": None, "top_k": None}
                ),
                repetition_penalty=self.penalty(temp),
                use_cache=True,
                pad_token_id=self.pad,
                logits_to_keep=1,
                suppress_tokens=[
                    cfg.image_token_id,
                    cfg.video_token_id,
                    cfg.vision_start_token_id,
                ],
            )
            out = ids[:, inputs["input_ids"].shape[1] :]
            stop = torch.isin(out, self.eos)
            lengths = torch.where(
                stop.any(1), stop.int().argmax(1) + 1, out.size(1)
            ).tolist()
            self.tokens += sum(lengths)
            self.completions += len(group)
            self.truncated += int((~stop.any(1)).sum())
            answers.extend(x[:n].clone() for x, n in zip(out, lengths))
            decoded = self.processor.batch_decode(
                out, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            metrics.extend(self._scores(decoded, group, lengths, stop.any(1).tolist()))
        return answers, torch.tensor(metrics, dtype=torch.float32, device=self.device)

    def _scores(self, decoded, group, lengths, stopped):
        base = [score(t, r) for t, r in zip(decoded, group)]
        if self.mode == "eval":
            from .mrcl import evaluate

            base = [
                (v, fmt, ex) for v, (_, fmt, ex) in zip(evaluate(decoded, group), base)
            ]
        elif self.mode == "train" and self.a.reward == "mrcl":
            from .mrcl import train_rewards

            acc, penalty = train_rewards(decoded, group)
            base = [(v, b, z[2]) for v, b, z in zip(acc, penalty, base)]
        if self.capture is not None:
            self.capture.extend(
                {"text": t, "tokens": int(n), "truncated": not eos}
                for t, n, eos in zip(decoded, lengths, stopped)
            )
        return base

    def _continuous_sample(self, rows, temp):
        self.rollout_profile = {}
        seqs = self.engine.generate(self, rows, temp)
        generated = time.perf_counter()
        eos = set(self.eos.tolist())
        lengths = list(map(len, seqs))
        stopped = [y[-1] in eos for y in seqs]
        self.tokens += sum(lengths)
        self.completions += len(rows)
        self.truncated += len(rows) - sum(stopped)
        decoded = self.processor.batch_decode(
            seqs, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        decoded_at = time.perf_counter()
        metrics = self._scores(decoded, rows, lengths, stopped)
        self.rollout_profile.update(
            detokenize_s=round(decoded_at - generated, 4),
            score_s=round(time.perf_counter() - decoded_at, 4),
            local_tokens=sum(lengths),
            longest=max(lengths),
            truncated=len(rows) - sum(stopped),
        )
        flat = torch.tensor([t for seq in seqs for t in seq], device=self.device)
        answers = list(flat.split(lengths))
        return answers, torch.tensor(metrics, dtype=torch.float32, device=self.device)

    def logp(self, model, inputs, y, mask):
        prompt = {**inputs}
        for key, more in [("input_ids", y), ("attention_mask", mask)]:
            prompt[key] = torch.cat([inputs[key], more.long()], 1)
        logits = model(**prompt, use_cache=False, logits_to_keep=y.size(1) + 1).logits[
            :, :-1
        ]
        if getattr(self.a, "method", None) == "v8a":
            logits = logits / 0.8
        if getattr(self.a, "bucket", False):
            return TokenLogP.apply(logits, y)
        logits = logits.float()
        return logits.gather(-1, y[..., None]).squeeze(-1) - logits.logsumexp(-1)

    def chunks(self, rows, answers, tight=False):
        # Left-pad prompts and right-pad completions. Keep original indices
        # for the advantages, visual weights and global loss normalization.
        cap = getattr(self.a, "micro_tokens", None)
        q = (
            [self.encoded(r)["input_ids"].shape[1] for r in rows]
            if cap or tight
            else [0] * len(rows)
        )
        lengths_a = list(map(len, answers))
        for idx in plan(
            q,
            lengths_a,
            self.a.micro_batch,
            cap,
            getattr(self.a, "bucket", False),
            tight,
        ):
            local = [answers[j] for j in idx]
            y = pad_sequence(local, batch_first=True, padding_value=self.pad)
            lengths = torch.tensor([len(x) for x in local], device=y.device)
            mask = torch.arange(y.size(1), device=y.device)[None, :] < lengths[:, None]
            yield idx, self.encode([rows[j] for j in idx]), y, mask

    def rollout(self, prompts, vis=False):
        g = self.a.group
        rows = [r for r in prompts for _ in range(g)]
        answers, scores = self.sample(rows, 0.8 if self.a.profile == "full" else 1.0)
        acc, fmt, _ = scores.view(-1, g, 3).unbind(-1)
        rewards = acc + fmt if self.a.reward == "mrcl" else 0.9 * acc + 0.1 * fmt
        self.answer_adv = (
            advantage(acc).flatten() if vis and self.a.method == "answer" else None
        )
        if getattr(self.a, "method", None) == "v8a":
            adv = (
                (rewards - rewards.mean(1, keepdim=True))
                / (rewards.std(1, keepdim=True) + 1e-4)
            ).flatten()
        else:
            adv = advantage(rewards).flatten()
        changed = acc.amax(1) != acc.amin(1)
        stats = {
            "contrast": int(changed.sum()),
            "format_only": int((~changed & (fmt.amax(1) != fmt.amin(1))).sum()),
            "reward": float(rewards.mean()),
        }
        if self.a.diagnostics:
            stats.update(contrast(acc, fmt))
        weights = None
        total = sum(map(len, answers))
        if vis:
            with torch.no_grad():
                delta = torch.zeros(
                    len(rows), max(map(len, answers)), device=self.device
                )
                valid = torch.zeros_like(delta)
                for idx, inp, y, mask in self.chunks(rows, answers):
                    lp = self.logp(self.model, inp, y, mask)
                    with SpatialMeanVisualHook(self.visual) as hook:
                        flat = self.logp(self.model, inp, y, mask)
                    if not hook.invoked_count:
                        raise RuntimeError("Visual intervention did not run")
                    delta[idx, : y.size(1)] = (lp - flat).abs()
                    valid[idx, : y.size(1)] = mask.float()
                if self.a.diagnostics:
                    stats.update(concentration(delta, valid))
                weights = compute_visual_token_weights(delta, valid, group_size=g)
                stats["zero_visual"] = int(
                    (weights.reshape(len(prompts), -1).sum(1) == 0).sum()
                )
        return (rows, answers, adv, total, weights), stats

    def gspo_backward(self, batch, old=None, weighted=False):
        from src.matc_visual import compute_weighted_rlvr_loss

        from . import parallel as dp

        rows, answers, adv, _, weights = batch
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        for idx, inp, y, mask in self.chunks(rows, answers):
            lp = self.logp(self.model, inp, y, mask)
            loss = compute_weighted_rlvr_loss(
                lp,
                None if old is None else old[idx, : y.size(1)],
                mask,
                adv[idx],
                token_weights=weights[idx, : y.size(1)] if weighted else None,
                importance_sampling_level="sequence",
                loss_type="grpo",
                epsilon_low=3e-4,
                epsilon_high=4e-4,
                beta=0.0,
            )
            (loss * (len(idx) / (len(rows) * dp.world()))).backward()

    def backward(self, batch, weighted=False):
        if getattr(self.a, "method", None) == "v8a":
            return self.gspo_backward(batch, weighted=weighted)
        rows, answers, adv, total, weights = batch
        if weighted and self.answer_adv is not None:
            adv = self.answer_adv
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        for idx, inp, y, mask in self.chunks(rows, answers):
            with torch.no_grad():
                ref = self.logp(self.ref, inp, y, mask)
            lp = self.logp(self.model, inp, y, mask)
            w = weights[idx, : y.size(1)] if weighted else mask
            objective(lp, ref, adv[idx], w, total).backward()

    def fisher(self, row, answer):
        self.model.zero_grad(set_to_none=True)
        self.model.train()
        y = answer[None, :]
        self.logp(
            self.model, self.encode([row]), y, torch.ones_like(y)
        ).sum().backward()

    def visual_probe(self, row):
        self.model.zero_grad(set_to_none=True)
        self.model.train()
        inputs = self.encode([row])
        z = self.visual(
            inputs["pixel_values"].to(self.visual.dtype),
            grid_thw=inputs["image_grid_thw"],
        )
        from .diagnostics import visual_outputs

        total = 0
        for normalized in visual_outputs(z):
            signs = torch.empty_like(normalized).bernoulli_().mul_(2).sub_(1)
            total = total + (normalized * signs).sum()
        total.backward()


class TokenLogP(torch.autograd.Function):
    """Keep BF16 logits, computing exactly the same FP32 reduction in short strips."""

    @staticmethod
    def forward(ctx, logits, y):
        out = logits.new_empty(y.shape, dtype=torch.float32)
        normalizer = torch.empty_like(out)
        for j in range(0, y.shape[1], 256):
            sl = slice(j, j + 256)
            x = logits[:, sl].float()
            normalizer[:, sl] = x.logsumexp(-1)
            out[:, sl] = x.gather(-1, y[:, sl, None]).squeeze(-1) - normalizer[:, sl]
        ctx.save_for_backward(logits, y, normalizer)
        return out

    @staticmethod
    def backward(ctx, grad):
        logits, y, normalizer = ctx.saved_tensors
        result = torch.empty_like(logits)
        for j in range(0, y.shape[1], 256):
            sl = slice(j, j + 256)
            g = grad[:, sl, None]
            prob = (logits[:, sl].float() - normalizer[:, sl, None]).exp_()
            prob.mul_(-g).scatter_add_(-1, y[:, sl, None], g)
            result[:, sl] = prob
        return result, None
