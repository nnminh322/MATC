"""IAT-CL sanity check: after training task t, only coordinates of ticket m_t may differ
from theta_{t-1} (bitwise, on the saved bf16 weights).  Exits with code 1 otherwise.

  python src/verify_freeze.py --prev_model DIR --cur_model DIR --ticket tickets/ticket_t.pt
"""
import argparse
import glob
import json
import os
import re
import sys

import torch
from safetensors import safe_open

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from src.matc_utils import is_vision_mlp_param


def canon(k):
    k = re.sub(r"^model\.layers\.", "model.language_model.layers.", k)
    k = re.sub(r"^model\.embed_tokens\.", "model.language_model.embed_tokens.", k)
    k = re.sub(r"^model\.norm\.", "model.language_model.norm.", k)
    k = re.sub(r"^visual\.", "model.visual.", k)
    return k


def index(model_dir):
    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {model_dir}")
    out = {}
    for f in files:
        with safe_open(f, framework="pt") as h:
            for k in h.keys():
                out[canon(k)] = (f, k)
    return out


def get(entry):
    f, k = entry
    with safe_open(f, framework="pt") as h:
        return h.get_tensor(k)


def bits(x):
    if x.dtype in (torch.bfloat16, torch.float16):
        return x.view(torch.int16)
    if x.dtype == torch.float32:
        return x.view(torch.int32)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prev_model", required=True)
    ap.add_argument("--cur_model", required=True)
    ap.add_argument("--ticket", required=True)
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    raw_ticket = torch.load(args.ticket, map_location="cpu", weights_only=True)["ticket"]
    ticket = {canon(k): v for k, v in raw_ticket.items()}
    P, C = index(args.prev_model), index(args.cur_model)
    common = sorted(set(P) & set(C))
    only = sorted(set(P) ^ set(C))

    viol_tensors, viol_coords = [], 0
    n_ticket, n_ticket_changed = 0, 0
    n_vis_ticket, n_vis_changed = 0, 0
    n_txt_ticket, n_txt_changed = 0, 0
    for k in common:
        a, b = get(P[k]), get(C[k])
        if a.shape != b.shape:
            viol_tensors.append((k, "shape"))
            continue
        if a.dtype == b.dtype:
            changed = bits(a) != bits(b)
        else:  # e.g. bf16 base checkpoint vs fp32 save: upcast is exact, compare values
            a32, b32 = a.float(), b.float()
            changed = (a32 != b32) & ~(torch.isnan(a32) & torch.isnan(b32))
        if k in ticket:
            m = ticket[k].view(changed.shape)
            outside = int((changed & ~m).sum())
            k_tot = int(m.sum())
            k_chg = int((changed & m).sum())
            n_ticket += k_tot
            n_ticket_changed += k_chg
            if is_vision_mlp_param(k, tuple(changed.shape)):
                n_vis_ticket += k_tot
                n_vis_changed += k_chg
            else:
                n_txt_ticket += k_tot
                n_txt_changed += k_chg
        else:
            outside = int(changed.sum())
        if outside:
            viol_tensors.append((k, outside))
            viol_coords += outside

    missing_ticket = [k for k, m in ticket.items() if bool(m.any()) and k not in C]
    rep = {
        "prev_model": args.prev_model, "cur_model": args.cur_model,
        "tensors_compared": len(common), "tensors_only_in_one_side": only[:10],
        "ticket_coords": n_ticket, "ticket_coords_changed_bf16": n_ticket_changed,
        "ticket_changed_frac": n_ticket_changed / max(n_ticket, 1),
        "text_ticket_coords": n_txt_ticket, "text_ticket_coords_changed": n_txt_changed,
        "vision_ticket_coords": n_vis_ticket, "vision_ticket_coords_changed": n_vis_changed,
        "violating_coords_outside_ticket": viol_coords,
        "violating_tensors": viol_tensors[:20],
        "ticket_tensors_missing_in_ckpt": missing_ticket[:10],
    }
    print(json.dumps(rep, indent=2))
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(rep, f, indent=2)
    if viol_coords or missing_ticket or any(v == "shape" for _, v in viol_tensors):
        print("[verify_freeze] FAILED: parameters outside the ticket changed", file=sys.stderr)
        sys.exit(1)
    print("[verify_freeze] OK: every coordinate outside m_t is bit-identical to theta_{t-1}")


if __name__ == "__main__":
    main()
