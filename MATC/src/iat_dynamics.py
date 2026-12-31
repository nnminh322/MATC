"""Record the fp32 trajectory of the ticket coordinates during sparse training (for the E2/H2 analysis).

At step 0 and at every step in `steps` (plus the last step) the fp32 master value of every ticket
coordinate is saved to <out_dir>/step_XXXXX.pt as {name: FloatTensor[|m_t ∩ tensor|]} in mask order.
Under DeepSpeed ZeRO-1/2 the fp32 master copy lives in the optimizer; it is gathered with
deepspeed.utils.safe_get_full_fp32_param, which is a collective -> every rank runs the callback,
only rank 0 writes.  Without DeepSpeed the (fp32 or bf16) parameter itself is used.
bf16 checkpoints cannot be used for this: updates smaller than one bf16 ULP are lost.
"""
import os

import torch
from transformers import TrainerCallback


def _full_fp32(param):
    try:
        from deepspeed.utils import safe_get_full_fp32_param
        full = safe_get_full_fp32_param(param)
        if full is not None:
            return full, True
    except Exception:
        pass
    return param.detach().float(), False


class TicketDynamicsCallback(TrainerCallback):
    def __init__(self, ticket: dict, out_dir: str, steps):
        self.names = sorted(ticket.keys())
        self.idx = {n: ticket[n].view(-1).nonzero(as_tuple=True)[0] for n in self.names}
        self.out_dir = out_dir
        self.steps = set(int(s) for s in steps)
        self.done = set()
        self.warned = False
        os.makedirs(out_dir, exist_ok=True)

    def _dump(self, model, state, step, from_param_data=False):
        path = os.path.join(self.out_dir, f"step_{step:05d}.pt")
        if step in self.done or os.path.exists(path):
            self.done.add(step)
            return
        params = dict(model.named_parameters())
        out, exact = {}, True
        for n in self.names:
            p = params.get(n)
            if p is None:
                continue
            if from_param_data:
                full, ok = p.detach().float(), True  # step 0: fp32 master == upcast of the loaded weights
            else:
                full, ok = _full_fp32(p)
            exact &= ok
            if state.is_world_process_zero:
                out[n] = full.reshape(-1)[self.idx[n].to(full.device)].cpu()
            del full
        if state.is_world_process_zero:
            torch.save({"step": step, "values": out, "fp32_master": exact}, path)
            if not exact and not self.warned:
                print("[TicketDynamics] WARNING: fp32 master not reachable, saved parameter values instead")
                self.warned = True
        self.done.add(step)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if state.global_step == 0 and model is not None:
            with torch.no_grad():
                self._dump(model, state, 0, from_param_data=True)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is not None and state.global_step in self.steps:
            with torch.no_grad():
                self._dump(model, state, state.global_step)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if model is not None:
            with torch.no_grad():
                self._dump(model, state, state.global_step)
