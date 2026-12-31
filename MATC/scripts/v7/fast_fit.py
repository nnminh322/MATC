"""Optional Qwen3-VL fit kernels. Calibration and Fisher still use dense gradients."""

from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from .fit_plan import KERNELS, saved_layers
from .policy import TokenLogP, objective


class TicketLinear(torch.autograd.Function):
    """Keep the full map and input Jacobian. Only materialize selected entries of dW."""

    @staticmethod
    def forward(ctx, x, weight, idx, axis, proxy):
        ctx.axis = axis
        ctx.save_for_backward(x, weight, idx)
        return F.linear(x, weight)

    @staticmethod
    def backward(ctx, dy):
        x, weight, idx = ctx.saved_tensors
        dx = dy @ weight if ctx.needs_input_grad[0] else None
        a, b = dy.flatten(0, -2), x.flatten(0, -2)
        if ctx.axis == 0:
            a = a.index_select(1, idx)
        else:
            b = b.index_select(1, idx)
        return dx, None, None, None, a.T @ b


def _linear(weight, idx, axis, proxy, x):
    return TicketLinear.apply(x, weight, idx, axis, proxy)


@contextmanager
def sliced_text(opt):
    # Preserve parameter identities and storage for the colocated vLLM engine.
    proxies = {}
    with ExitStack() as stack:
        for spec, param, idx, master in opt.entries:
            if ".language_model." not in spec.name:
                continue
            layer = opt.model.get_submodule(spec.name.removesuffix(".weight"))
            if (
                type(layer) is not torch.nn.Linear
                or layer.bias is not None
                or "forward" in vars(layer)
            ):
                raise ValueError(f"Unsupported text projection: {spec.name}")
            proxy = param.new_empty(master.shape, requires_grad=True)
            proxies[spec.name] = proxy
            layer.forward = partial(_linear, param.detach(), idx, spec.axis, proxy)
            stack.callback(delattr, layer, "forward")
        yield proxies


class Prefix:
    """One unpadded prefill per prompt per model. Never append a sibling's tokens."""

    def __init__(self, model, inputs):
        out = model(**inputs, use_cache=True, logits_to_keep=1)
        self.q = inputs["input_ids"].size(1)
        self.delta = out.rope_deltas
        self.edges = []

        def split(tensor):
            if not tensor.requires_grad:
                return tensor
            leaf = tensor.detach().requires_grad_()
            self.edges.append((tensor, leaf))
            return leaf

        self.first = split(out.logits)
        self.kv = [
            (split(layer.keys), split(layer.values))
            for layer in out.past_key_values.layers
        ]

    def update(self, k, v, layer_idx, cache_kwargs):
        pk, pv = self.kv[layer_idx]
        return tuple(
            torch.cat([a.expand(b.size(0), -1, -1, -1), b], dim=2)
            for a, b in ((pk, k), (pv, v))
        )

    def propagate(self):
        # dL/dprefix = sum over all answer chunks. Backprop through ViT, DeepStack
        # and the prompt decoder exactly once, even when a group spans many chunks.
        active = [
            (orig, leaf.grad) for orig, leaf in self.edges if leaf.grad is not None
        ]
        if not active:
            raise RuntimeError("Missing differentiable prompt path")
        torch.autograd.backward(*zip(*active))

    def logp(self, model, y):
        b, n = y.shape
        first = TokenLogP.apply(self.first.expand(b, -1, -1), y[:, :1])
        if n == 1:
            return first
        decoder = model.model.language_model
        hidden = decoder.embed_tokens(y[:, :-1])
        pos = torch.arange(self.q, self.q + n - 1, device=y.device)
        text_pos = (pos + self.delta).expand(b, -1)
        rope = decoder.rotary_emb(hidden, text_pos[None].expand(3, -1, -1))
        # Right padding cannot affect any valid answer. Suffix query i sees
        # exactly q+i+1 keys, including the image tokens and its own token.
        mask = hidden.new_full(
            (1, 1, n - 1, self.q + n - 1), torch.finfo(hidden.dtype).min
        )
        mask.triu_(diagonal=self.q + 1)
        kwargs = {
            "attention_mask": mask,
            "position_ids": text_pos,
            "past_key_values": self,
            "cache_position": pos,
            "position_embeddings": rope,
        }
        for layer in decoder.layers:
            if torch.is_grad_enabled():
                hidden = checkpoint(
                    layer,
                    hidden,
                    use_reentrant=False,
                    preserve_rng_state=False,
                    **kwargs,
                )
            else:
                hidden = layer(hidden, **kwargs)
        tail = TokenLogP.apply(model.lm_head(decoder.norm(hidden)), y[:, 1:])
        return torch.cat([first, tail], dim=1)


def chunks(policy, answers, start, q):
    a = policy.a
    order = sorted(range(start, start + a.group), key=lambda i: len(answers[i]))
    idx, tokens = [], 0
    for i in order:
        n = len(answers[i])
        size = len(idx) + 1
        if idx and (
            size > a.micro_batch
            or size * (n + q) > a.micro_tokens
            or size * n > 1.35 * (tokens + n)
        ):
            yield idx
            idx, tokens = [], 0
        idx.append(i)
        tokens += n
    yield idx


def group_backward(p, batch, start):
    rows, answers, adv, total, _ = batch
    inputs = p.encode([rows[start]])
    q = inputs["input_ids"].size(1)
    # Bound the differentiable prefill graph for atypically long prompts.
    if q > 1024:
        sl = slice(start, start + p.a.group)
        p.model.train()
        for idx, inp, y, mask in p.chunks(rows[sl], answers[sl]):
            with torch.no_grad():
                ref = p.logp(p.ref, inp, y, mask)
            lp = p.logp(p.model, inp, y, mask)
            objective(lp, ref, adv[sl][idx], mask, total).backward()
        p.model.eval()
        return
    with torch.no_grad():
        reference = Prefix(p.ref, inputs)
    policy = Prefix(p.model, inputs)
    for idx in chunks(p, answers, start, q):
        y = pad_sequence(
            [answers[i] for i in idx], batch_first=True, padding_value=p.pad
        )
        lengths = torch.tensor([len(answers[i]) for i in idx], device=y.device)
        mask = torch.arange(y.size(1), device=y.device)[None, :] < lengths[:, None]
        with torch.no_grad():
            ref = reference.logp(p.ref, y)
        lp = policy.logp(p.model, y)
        objective(lp, ref, adv[idx], mask, total).backward()
    policy.propagate()


@contextmanager
def retain_activations(model, count):
    """Keep the final decoder blocks' activations. Leave ViT checkpointed."""
    layers = model.model.language_model.layers
    changed = []
    try:
        for layer in reversed(layers):
            if len(changed) >= count:
                break
            if layer.gradient_checkpointing:
                changed.append(layer)
                layer.gradient_checkpointing = False
        yield
    finally:
        for layer in changed:
            layer.gradient_checkpointing = True


def full_sequences(p, batch, opt, features):
    rows, answers, adv, total, _ = batch
    p.model.train()
    p.model.zero_grad(set_to_none=True)
    stats = {"chunks": 0, "positions": 0, "retained_layer_tokens": 0}
    with sliced_text(opt) if "sparse" in features else nullcontext({}) as proxies:
        wide_ticket = len(proxies) >= 2 * len(p.model.model.language_model.layers)
        for idx, inp, y, mask in p.chunks(rows, answers, tight="padding" in features):
            positions = inp["input_ids"].numel() + y.numel()
            keep = (
                saved_layers(
                    positions, len(p.model.model.language_model.layers), wide_ticket
                )
                if "checkpoint" in features
                else 0
            )
            stats["chunks"] += 1
            stats["positions"] += positions
            stats["retained_layer_tokens"] += positions * keep
            with torch.no_grad():
                ref = p.logp(p.ref, inp, y, mask)
            with retain_activations(p.model, keep) if keep else nullcontext():
                lp = p.logp(p.model, inp, y, mask)
                objective(lp, ref, adv[idx], mask, total).backward()
        opt.sliced = proxies
    return stats


def backward(p, batch, opt, *, kernel=None):
    if kernel is None:
        kernel = (
            "legacy"
            if getattr(p.a, "fast_fit", False)
            else getattr(p.a, "fit_kernel", "standard")
        )
    if kernel == "standard":
        p.backward(batch)
        return
    if kernel in KERNELS:
        return full_sequences(p, batch, opt, KERNELS[kernel])
    if kernel not in ("legacy", "prefix"):
        raise ValueError(f"Unknown fit kernel {kernel}")
    if p.model.config.text_config.attention_dropout or p.ref.training:
        raise ValueError(
            "Shared prefill requires dropout-free Qwen3-VL and an eval reference"
        )
    rows = batch[0]
    g = p.a.group
    if len(rows) % g or any(r is not rows[i - i % g] for i, r in enumerate(rows)):
        raise ValueError("Each group must share one prompt")
    p.model.zero_grad(set_to_none=True)
    # Eval prevents HF from dropping the differentiable cache. Autograd stays
    # enabled and checkpoints each suffix block with a read-only prefix.
    p.model.eval()
    try:
        with sliced_text(opt) if kernel == "legacy" else nullcontext({}) as proxies:
            for start in range(0, len(rows), g):
                group_backward(p, batch, start)
            opt.sliced = proxies
    finally:
        p.model.train()
