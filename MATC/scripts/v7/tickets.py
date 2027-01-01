"""V7 equations 7–14. Dense sensitivities, sparse optimizer and trial snapshots."""

import math

import torch

from src.matc_utils import discover_text_unit_groups, discover_vision_unit_groups

from . import parallel as dp
from .parallel import sum_tensor

LR = 1e-6
EPS = 1e-8


def first_step(g, lr=LR):
    return -lr * g / (g.abs() + EPS)


def reduce_channel(x, axis):
    return x if x.ndim == 1 else x.sum(1 - axis)


def groups(model):
    shapes = {k: tuple(p.shape) for k, p in model.named_parameters()}
    text = [g for g in discover_text_unit_groups(shapes) if g.module_kind == "mlp"]
    vision = discover_vision_unit_groups(shapes)
    if not text or not vision:
        raise ValueError("Backbone lacks supported Qwen-VL MLP structure")
    return text, vision


def capacity(gs):
    return sum(g.num_channels * g.elems_per_channel for g in gs)


def activate(model, names):
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    return {
        k: p.requires_grad_(True) for k, p in model.named_parameters() if k in names
    }


def parameters(gs):
    return {s.name for g in gs for s in g.tensors}


def grad(p):
    if p.grad is None:
        raise RuntimeError("Missing MLP gradient")
    return p.grad.detach().float()


def new_history():
    return {"pi": {}, "z": {}}


def normalize_add(old, raw, count, factor=1.0):
    mean = sum(x.sum() for x in raw.values()).item() / count
    if not math.isfinite(mean):
        raise FloatingPointError("Nonfinite sensitivity")
    if not mean:
        return
    for k, v in raw.items():
        v.mul_(factor / mean)
        if k in old:
            old[k].add_(v.cpu())
        else:
            old[k] = v.cpu()


def update_history(policy, branches, history, fit, anchor=False):
    """Compute diagonal policy Fisher per sampled sequence, not squared batch gradients."""
    text, vision = branches
    unique = {}
    for r in fit:
        unique.setdefault(r["id"], r)
        if len(unique) >= policy.a.history:
            break
    rows = list(unique.values())
    split = (
        getattr(policy.a, "short_mrcl", False)
        and dp.world() > 1
        and len(rows) >= dp.world()
    )
    if split:
        rows = rows[dp.rank() :: dp.world()]
        torch.manual_seed(torch.initial_seed() + dp.rank() * 10000000)
    if policy.a.method != "text":
        params = activate(policy.model, parameters(vision))
        z = {
            g.group_id: torch.zeros(g.num_channels, device=policy.device)
            for g in vision
        }
        for r in rows:
            for _ in range(2 if policy.a.profile in ("main", "full") else 1):
                policy.visual_probe(r)
                for g in vision:
                    for s in g.tensors:
                        z[g.group_id] += reduce_channel(
                            grad(params[s.name]).square(), s.axis
                        )
        if split:
            for v in z.values():
                sum_tensor(v)
        # z currently stores sums per channel. Normalize by the coordinate-weighted mean.
        total = sum(x.sum() for x in z.values()).item()
        if not math.isfinite(total):
            raise FloatingPointError("Nonfinite visual sensitivity")
        if total:
            for g in vision:
                key = g.group_id
                x = (
                    z[key]
                    .mul_(
                        (0.5 if anchor else 1.0)
                        * capacity(vision)
                        / (total * g.elems_per_channel)
                    )
                    .cpu()
                )
                history["z"][key] = history["z"].get(key, 0) + x
    if not anchor:
        history_groups = {"text": [text], "v8a": [vision]}.get(
            policy.a.method, branches
        )
        active = [g for branch in history_groups for g in branch]
        params = activate(policy.model, parameters(active))
        before = policy.tokens, policy.completions, policy.truncated
        answers, _ = policy.sample(rows, 1.0)
        if split:
            dp.sum_counts(policy, before)
        # The reference has been released by now. Keep one FP32 accumulator on device.
        pi = {k: torch.zeros_like(p, dtype=torch.float32) for k, p in params.items()}
        for r, y in zip(rows, answers):
            policy.fisher(r, y)
            for k, p in params.items():
                pi[k].addcmul_(p.grad, p.grad)
        if split:
            # Sum the per-sequence squares, never square a reduced batch gradient.
            for k in sorted(pi):
                sum_tensor(pi[k])
        for gs in history_groups:
            normalize_add(
                history["pi"], {k: pi[k] for k in sorted(parameters(gs))}, capacity(gs)
            )
    activate(policy.model, set())
    return len(unique)


def rank(gs, scores, cost, budget):
    """Stable, within-branch positive medians. Round layer quotas, enforcing the total cap."""
    vals = torch.cat([scores[g.group_id] for g in gs]).cpu()
    penalties = torch.cat([cost[g.group_id] for g in gs]).cpu()
    if not torch.isfinite(vals).all() or not torch.isfinite(penalties).all():
        raise FloatingPointError("Nonfinite ticket statistics")
    if not (vals > 0).any():
        return {}, 0.0
    r = vals / torch.quantile(vals[vals > 0], 0.5)
    if (penalties > 0).any():
        r -= penalties / torch.quantile(penalties[penalties > 0], 0.5)
    mask = {}
    offset = spent = 0
    risk = 0.0
    cap = capacity(gs)
    for g in gs:
        c = g.elems_per_channel
        n = min(round(budget * g.num_channels / cap), max(0, (budget - spent) // c))
        sl = slice(offset, offset + g.num_channels)
        order = r[sl].argsort(descending=True, stable=True)
        selected = order[vals[sl][order] > 0][:n].sort().values
        if len(selected):
            mask[g.group_id] = selected.tolist()
            spent += len(selected) * c
            risk += float(penalties[sl][selected].sum()) * c
        offset += g.num_channels
    return mask, risk


def calibrate(policy, gs, rows, history, budget, visual):
    """Stream B against A. Keep A gradients on CPU and bound accelerator memory."""
    a = policy.a
    both = visual and a.method in ("matc", "answer", "v8a")
    names = ["gain", "vis"] if both else ["gain"]
    params = activate(policy.model, parameters(gs))

    def zeros():
        return {
            g.group_id: torch.zeros(g.num_channels, device=policy.device) for g in gs
        }

    scores = {n: zeros() for n in names}
    cost = zeros()
    costs = {k: zeros() for k in ("pi", "z")} if visual and a.diagnostics else {}
    first = {n: {} for n in names}
    step_a = {}
    # Independent halves estimate squared signal without storing more full gradients.
    moments = (
        {n: torch.zeros(2, device=policy.device, dtype=torch.float64) for n in names}
        if a.diagnostics
        else {}
    )
    R = len(rows) // (2 * a.batch)
    if not R or len(rows) != 2 * R * a.batch:
        raise ValueError("Calibration must contain two equal halves of whole batches")
    stats = []
    split = getattr(a, "short_mrcl", False) and dp.world() > 1
    if split:
        torch.manual_seed(torch.initial_seed() + dp.rank() * 10000000)
    for j in range(2 * R):
        prompts = rows[j * a.batch : (j + 1) * a.batch]
        batch, s = (
            dp.fit_batch(policy, prompts, vis=both)
            if split
            else policy.rollout(prompts, both)
        )
        stats.append(s)
        for name in names:
            policy.backward(batch, weighted=name == "vis")
            for g in gs:
                key = g.group_id
                c = g.elems_per_channel
                for spec in g.tensors:
                    k, axis = spec.name, spec.axis
                    v = grad(params[k])
                    if split:
                        # Both ranks used the global token denominator. Reduce before
                        # applying the nonlinear Adam transform or computing risk.
                        v = sum_tensor(v)
                    if moments:
                        moments[name][0] += v.square().sum() / (2 * R)
                        if j >= R:
                            moments[name][1] += (
                                first[name][k].to(v.device) * v
                            ).sum() / R
                    if name == "gain":
                        u = first_step(v, a.lr)
                        if j < R:
                            # The 4B text step alone occupies about 10 GiB in FP32.
                            saved_u = (
                                u.cpu()
                                if getattr(a, "short_mrcl", False) and not visual
                                else u
                            )
                            if j == 0:
                                step_a[k] = saved_u / R
                            else:
                                step_a[k].add_(saved_u, alpha=1 / R)
                        else:
                            # <g_A^q,u_B> for both scoring rules, always with the raw step.
                            for q in names:
                                term = reduce_channel(
                                    first[q][k].to(v.device) * u, axis
                                )
                                scores[q][key].sub_(term, alpha=1 / (2 * R * c))
                        if k in history["pi"] or key in history["z"]:
                            u2 = u.square()
                            if k in history["pi"]:
                                term = reduce_channel(
                                    u2 * history["pi"][k].to(v.device), axis
                                )
                                cost[key].add_(term, alpha=1 / (4 * R * c))
                                if costs:
                                    costs["pi"][key].add_(term, alpha=1 / (4 * R * c))
                            if key in history["z"]:
                                term = reduce_channel(u2, axis) * history["z"][key].to(
                                    v.device
                                )
                                cost[key].add_(term, alpha=1 / (4 * R * c))
                                if costs:
                                    costs["z"][key].add_(term, alpha=1 / (4 * R * c))
                    if j < R:
                        if j == 0:
                            first[name][k] = v.cpu() / R
                        else:
                            first[name][k].add_(v.cpu(), alpha=1 / R)
                    else:
                        term = reduce_channel(v * step_a[k].to(v.device), axis)
                        scores[name][key].sub_(term, alpha=1 / (2 * R * c))
    activate(policy.model, set())
    info = {"batches": stats, "eligible": capacity(gs), "budget": budget}
    if moments:
        info["gradient"] = {}
        for name, m in moments.items():
            energy, signal = m.tolist()
            noise = energy - signal
            info["gradient"][name] = {
                "rms": math.sqrt(energy / capacity(gs)),
                "signal_sq": signal,
                "noise_sq": noise,
                "signed_snr": signal / noise if noise > 0 else None,
            }
    options = {}
    if not any(item["contrast"] for item in stats):
        info["skip"] = "no_answer_contrast"
    else:
        for n in names:
            mask, risk = rank(gs, scores[n], cost, budget)
            if mask and all(m != mask for m, _ in options.values()):
                options[n] = (mask, risk)
        if not options:
            info["skip"] = "no_positive_score"
    info["nominated"] = {
        k: sum(len(m.get(g.group_id, [])) * g.elems_per_channel for g in gs)
        for k, (m, _) in options.items()
    }
    if costs:
        # Replay only the ranking on the same gradients, never add a trial to the gate.
        info["cost_diagnostics"] = {}
        for n, (mask, risk) in options.items():
            details = {"combined": risk}
            for key, component in costs.items():
                alternative, _ = rank(gs, scores[n], component, budget)
                retained = sum(
                    len(set(ids).intersection(alternative.get(layer, [])))
                    for layer, ids in mask.items()
                )
                details[key] = {
                    "risk": sum(
                        float(component[g.group_id][mask[g.group_id]].sum())
                        * g.elems_per_channel
                        for g in gs
                        if g.group_id in mask
                    ),
                    "overlap_fraction": retained / sum(map(len, mask.values())),
                }
            info["cost_diagnostics"][n] = details
    return options, info


class SparseAdam:
    """Only selected rows/columns have FP32 master weights, Adam moments or write access."""

    def __init__(self, model, gs, mask, previous=None, lr=LR):
        self.model = model
        self.entries = []
        self.sliced = {}
        params = activate(model, parameters([g for g in gs if g.group_id in mask]))
        masters = {}
        for g in gs:
            if g.group_id not in mask:
                continue
            for s in g.tensors:
                p = params[s.name]
                idx = torch.tensor(mask[g.group_id], device=p.device)
                init = (
                    p.detach().index_select(s.axis, idx).float()
                    if previous is None or s.name not in previous
                    else previous[s.name].to(p.device, copy=True)
                )
                master = torch.nn.Parameter(init)
                masters[s.name] = master
                self.entries.append((s, p, idx, master))
        self.opt = (
            torch.optim.AdamW(
                list(masters.values()), lr=lr, eps=EPS, weight_decay=0.0, foreach=False
            )
            if masters
            else None
        )

    def selected(self, s, p, idx):
        if s.name in self.sliced:
            return self.sliced[s.name].grad
        return p.grad.index_select(s.axis, idx)

    @torch.no_grad()
    def step(self):
        for s, p, idx, m in self.entries:
            m.grad = sum_tensor(self.selected(s, p, idx).float())
        self.sliced.clear()
        self.model.zero_grad(set_to_none=True)
        if not self.opt:
            return
        norm = torch.nn.utils.clip_grad_norm_(
            self.opt.param_groups[0]["params"], float("inf"), error_if_nonfinite=True
        )
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.apply()
        return float(norm)

    @torch.no_grad()
    def apply(self):
        for s, p, idx, m in self.entries:
            p.index_copy_(s.axis, idx, m.to(p.dtype))

    def master(self):
        return {s.name: m.detach().cpu().clone() for s, p, idx, m in self.entries}


def decide(base, results, risks):
    """Equation 14 in log space, one observation per independent image cluster."""
    report = {}
    for name, acc in results.items():
        d = torch.as_tensor(acc, dtype=torch.float64) - torch.as_tensor(
            base, dtype=torch.float64
        )
        if d.ndim != 1 or not d.numel() or (d.abs() > 1).any():
            raise ValueError("Invalid paired gate scores")
        bets = d.new_tensor([0.25, 0.5, 0.75, 1.0])
        log_e = float(
            torch.logsumexp(torch.log1p(d[:, None] * bets).sum(0), 0) - math.log(4)
        )
        mean = float(d.mean())
        report[name] = {
            "mean": mean,
            "log_e": log_e,
            "risk": risks[name],
            "passed": log_e >= math.log(len(results) / 0.05) and mean > 0.005,
        }
    passed = [n for n in results if report[n]["passed"]]
    if not passed:
        return "text", report
    top = max(report[n]["mean"] for n in passed)
    close = [n for n in passed if report[n]["mean"] >= top - 0.005]
    return min(close, key=lambda n: (risks[n], -report[n]["mean"])), report


def propose(policy, vision, rows, history, budget, seed):
    """Two independent raw rollout draws or one shared raw/weighted calibration."""
    torch.manual_seed(seed)
    options, info = calibrate(policy, vision, rows, history, budget, True)
    if policy.a.method == "raw2":
        torch.manual_seed(seed + 1)
        other, second = calibrate(policy, vision, rows, history, budget, True)
        info["second"] = second
        if "gain" in other and other["gain"][0] != options.get("gain", (None,))[0]:
            options["gain2"] = other["gain"]
            info.pop("skip", None)
            info["nominated"]["gain2"] = second["nominated"]["gain"]
            if policy.a.diagnostics:
                info["cost_diagnostics"]["gain2"] = second["cost_diagnostics"]["gain"]
    return options, info


def restore_patch(model, gs, patch):
    """Patches store absolute selected weights. Apply every task in chronological order."""
    if patch.get("dense", False):
        with torch.no_grad():
            for k, p in model.named_parameters():
                p.copy_(patch["master"][k])
    else:
        mask = patch["mask"]
        expected = {s.name for g in gs if g.group_id in mask for s in g.tensors}
        if set(patch["master"]) != expected or set(mask) - {g.group_id for g in gs}:
            raise ValueError("Incompatible ticket keys or backbone")
        SparseAdam(model, gs, mask, patch["master"]).apply()
