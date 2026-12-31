"""Full 2-task end-to-end MATC Algorithm 1 integration test on real Qwen3-VL + CLI scripts.

Exercises EVERY stage of Algorithm 1 in sequence:
  - Stage 0  : Pretrained visual Jacobian anchor gamma_0 * F_0^Z (omega_z_0.pt)
  - Task 1 (visual-signal task -> Vision opens selectively):
      1a: Text calibration (MATCCalibGRPOTrainer, branch='text')
      1b: CLI `src/matc_select.py --branch text` -> ticket_1_text.pt
      1c: Text-First sparse AdamW training (SparseGRPOTrainer, forces wd=0) + CLI `src/verify_freeze.py`
      2a: Vision token-de-diluted calibration (MATCCalibGRPOTrainer, branch='vision', visual_dedilute=True)
      2b: CLI `src/matc_select.py --branch vision --merge_with_ticket` -> ticket_1_joint.pt + cummask_1.pt
      3 : Joint sparse AdamW training (fresh Adam + non-reentrant grad checkpointing) + CLI `src/verify_freeze.py`
      5 : Update Omega_1^pi (LLM + ViT) & Omega_1^Z (cumulative Rademacher)
  - Task 2 (pure-noise visual signal -> Safe Selective Gate auto-collapses to Frozen-ViT!):
      1a-1c: Disjoint Text-First training + verify_freeze (zero Task-1 overlap, zero ViT drift)
      2a-2b: Vision gate collapses to empty (S_2^V = empty)
      3    : Joint sparse training + verify_freeze confirms 0 ViT coords changed & 0 Task-1 frozen coords changed!
  - Reporting: CLI `src/matc_report.py --stage train` and `--stage final`
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from conftest import DummyAccelerator, DummyGRPOArgs, make_qwen_vl_batch, make_tiny_qwen3_vl
from src.compute_visual_sensitivity import compute_visual_sensitivity_from_batches
from src.matc_utils import is_matc_eligible, is_vision_mlp_param
from src.matc_visual import (
    compute_per_token_logps,
    compute_weighted_rlvr_loss,
    extract_multimodal_kwargs,
)
from src.trainer.matc_calib_trainer import MATCCalibGRPOTrainer
from src.trainer.sparse_grpo_trainer import SparseGRPOTrainer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _save_safetensors_dir(model: torch.nn.Module, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    # Clone tensors to avoid shared-storage safetensors error (e.g. tied lm_head/embed_tokens)
    sd = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    save_file(sd, os.path.join(out_dir, "model.safetensors"))


def _run_cli(cmd: list[str]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{os.path.join(REPO_ROOT, 'src')}:{env.get('PYTHONPATH', '')}"
    res = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"CLI failed: {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    return res


def _run_sparse_steps(model: torch.nn.Module, ticket_path: str, n_steps: int, seed: int) -> None:
    """Run n_steps of masked AdamW RLVR training via SparseGRPOTrainer (fresh Adam state)."""
    args = DummyGRPOArgs(learning_rate=5e-3, weight_decay=0.1)  # intentionally pass wd=0.1 -> must be forced to 0.0!
    trainer = SparseGRPOTrainer(
        ticket_mask_path=ticket_path,
        model=model,
        args=args,
        accelerator=DummyAccelerator(),
    )
    assert args.weight_decay == 0.0, "SparseGRPOTrainer must force weight_decay=0.0!"

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        return
    opt = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)

    for s in range(n_steps):
        opt.zero_grad()
        batch = make_qwen_vl_batch(model, batch_size=2, seed=seed + s)
        inp_ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1)
        att_mask = torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1)
        mm = extract_multimodal_kwargs(batch)
        logps = compute_per_token_logps(model, inp_ids, att_mask, batch["completion_ids"], 1.0, mm)
        loss = compute_weighted_rlvr_loss(
            per_token_logps=logps,
            old_per_token_logps=logps.detach(),
            completion_mask=batch["completion_mask"],
            advantages=batch["advantages"],
            importance_sampling_level="sequence",
        )
        loss.backward()
        opt.step()


def _run_calib_pass(
    model: torch.nn.Module,
    branch: str,
    out_path: str,
    n_batches: int,
    seed: int,
    uniform_image: bool = False,
) -> dict:
    args = DummyGRPOArgs(learning_rate=0.0, weight_decay=0.0, gradient_accumulation_steps=1, max_steps=n_batches)
    trainer = MATCCalibGRPOTrainer(
        calib_stats_out=out_path,
        calib_branch=branch,
        visual_dedilute=(branch == "vision"),
        delta_max=5.0,
        weight_floor=0.0,
        model=model,
        args=args,
        accelerator=DummyAccelerator(),
    )
    for s in range(n_batches):
        batch = make_qwen_vl_batch(model, batch_size=2, uniform_image=uniform_image, seed=seed + s)
        if branch == "vision":
            loss = trainer._compute_loss(model, batch)
        else:
            inp_ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1)
            att_mask = torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1)
            mm = extract_multimodal_kwargs(batch)
            logps = compute_per_token_logps(model, inp_ids, att_mask, batch["completion_ids"], 1.0, mm)
            loss = compute_weighted_rlvr_loss(
                per_token_logps=logps,
                old_per_token_logps=logps.detach(),
                completion_mask=batch["completion_mask"],
                advantages=batch["advantages"],
                importance_sampling_level="sequence",
            )
            trainer._record_contrast(batch)
        trainer._n_micro += 1
        loss.backward()
    payload = trainer.save_calibration_stats()
    trainer.remove_hooks()
    return payload


def _compute_tiny_dual_sensitivity(model: torch.nn.Module, out_fisher: str, out_omega_z: str, prev_omega_z: str | None):
    """Compute both Omega^pi (LLM+ViT) and Omega^Z (ViT Rademacher) on synthetic on-policy data."""
    # 1) Omega^pi
    names = [n for n, p in model.named_parameters() if is_matc_eligible(n, tuple(p.shape), branch="both")]
    params = dict(model.named_parameters())
    for n, p in params.items():
        p.requires_grad_(n in names)

    F_pi = {n: torch.zeros(params[n].shape, dtype=torch.float32) for n in names}
    for s in range(2):
        batch = make_qwen_vl_batch(model, batch_size=1, seed=500 + s)
        inp_ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1)
        att_mask = torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1)
        mm = extract_multimodal_kwargs(batch)
        logps = compute_per_token_logps(model, inp_ids, att_mask, batch["completion_ids"], 1.0, mm)
        logps.sum().backward()
        with torch.no_grad():
            for n in names:
                g = params[n].grad
                if g is not None:
                    F_pi[n].addcmul_(g.detach().float(), g.detach().float())
                    params[n].grad = None
    for n in names:
        F_pi[n].div_(2.0)
    os.makedirs(os.path.dirname(out_fisher), exist_ok=True)
    torch.save({"omega": F_pi, "meta": {"n_tasks": 1, "include_vision_mlp": True}}, out_fisher)

    # 2) Omega^Z (ViT-only Rademacher)
    img_batches = []
    for s in range(2):
        b = make_qwen_vl_batch(model, batch_size=1, seed=600 + s)
        img_batches.append((b["pixel_values"], b["image_grid_thw"]))
    cur_F_z, meta_z = compute_visual_sensitivity_from_batches(
        model=model,
        image_batches=img_batches,
        num_rademacher=4,
        seed=42,
        log_every=0,
    )
    prev = torch.load(prev_omega_z, map_location="cpu", weights_only=True) if prev_omega_z else None
    omega_z = {}
    for gid, f_ch in cur_F_z.items():
        v = f_ch.float() / max(meta_z["mean_F"], 1e-38)
        if prev is not None and gid in prev["omega_z"]:
            v = v + prev["omega_z"][gid].float()
        omega_z[gid] = v
    os.makedirs(os.path.dirname(out_omega_z), exist_ok=True)
    torch.save({"omega_z": omega_z, "meta": meta_z}, out_omega_z)


def test_full_two_task_matc_algorithm1_end_to_end(tmp_path):
    root = tmp_path / "matc_run"
    res_root = tmp_path / "matc_res"
    for sub in ("calib", "tickets", "verify", "fisher", "visual_sens", "training_text_first", "training"):
        os.makedirs(root / sub, exist_ok=True)

    # Initialize real Qwen3-VL model with non-reentrant gradient checkpointing
    model = make_tiny_qwen3_vl(seed=42)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    ckpt_0 = str(root / "base_model")
    _save_safetensors_dir(model, ckpt_0)

    # ---------- Stage 0: Pretrained Visual Anchor gamma_0 * F_0^Z ----------
    b0 = make_qwen_vl_batch(model, batch_size=1, seed=1)
    f0_z, m0_z = compute_visual_sensitivity_from_batches(
        model, [(b0["pixel_values"], b0["image_grid_thw"])], num_rademacher=4, seed=0, log_every=0
    )
    omega_z_0 = str(root / "visual_sens" / "omega_z_0.pt")
    torch.save(
        {
            "omega_z": {k: 0.5 * v / max(m0_z["mean_F"], 1e-38) for k, v in f0_z.items()},
            "meta": m0_z,
        },
        omega_z_0,
    )

    # =========================================================================
    # TASK 1 (MedBookVQA): Rich visual signal -> MATC opens selective ViT ticket
    # =========================================================================
    calib_1_txt = str(root / "calib" / "task_1_text.pt")
    # Use repeated same-seed microbatches so true signal has high SNR (mu^2 > var/n)
    _run_calib_pass(model, "text", calib_1_txt, n_batches=4, seed=10)

    ticket_1_txt = str(root / "tickets" / "ticket_1_text.pt")
    json_1_txt = str(root / "tickets" / "ticket_1_text.json")
    _run_cli([
        sys.executable, "src/matc_select.py",
        "--branch", "text", "--calib", calib_1_txt,
        "--out_ticket", ticket_1_txt, "--out_json", json_1_txt,
        "--task_id", "1", "--total_tasks", "2", "--n_steps", "10",
        "--density", "0.20", "--lam", "1.0",
    ])

    # Stage 1c: Text-First training (T_0 = 2 steps) + exact freeze verify vs ckpt_0
    _run_sparse_steps(model, ticket_1_txt, n_steps=2, seed=10)
    ckpt_1_tf = str(root / "training_text_first" / "MedBookVQA")
    _save_safetensors_dir(model, ckpt_1_tf)
    vf_1_tf = str(root / "verify" / "task_1_text_first.json")
    _run_cli([
        sys.executable, "src/verify_freeze.py",
        "--prev_model", ckpt_0, "--cur_model", ckpt_1_tf,
        "--ticket", ticket_1_txt, "--out_json", vf_1_tf,
    ])
    rep_1_tf = json.load(open(vf_1_tf))
    assert rep_1_tf["violating_coords_outside_ticket"] == 0
    assert rep_1_tf["vision_ticket_coords"] == 0
    assert rep_1_tf["vision_ticket_coords_changed"] == 0
    assert rep_1_tf["text_ticket_coords_changed"] > 0

    # Stage 2a: De-diluted Vision calibration at Text-First checkpoint (v^(0), l^(T_0))
    calib_1_vis = str(root / "calib" / "task_1_vision.pt")
    _run_calib_pass(model, "vision", calib_1_vis, n_batches=4, seed=10)

    # Stage 2b: Vision selection + Safe Selective Gate + Merge S_1^V U S_1^L
    ticket_1_joint = str(root / "tickets" / "ticket_1_joint.pt")
    cummask_1 = str(root / "tickets" / "cummask_1.pt")
    json_1_vis = str(root / "tickets" / "ticket_1_vision.json")
    _run_cli([
        sys.executable, "src/matc_select.py",
        "--branch", "vision", "--calib", calib_1_vis,
        "--prev_omega_z", omega_z_0,
        "--merge_with_ticket", ticket_1_txt,
        "--out_ticket", ticket_1_joint, "--out_cummask", cummask_1, "--out_json", json_1_vis,
        "--task_id", "1", "--total_tasks", "2", "--n_steps", "8",
        "--density", "0.15", "--lam", "0.5", "--gamma_z", "1.0", "--tau_gate", "0.0",
    ])
    sum_1_vis = json.load(open(json_1_vis))
    assert not sum_1_vis["gate_collapsed_to_frozen"], "Expected Vision ticket to open on high-SNR visual Task 1!"
    assert sum_1_vis["selected_units"] > 0

    # Stage 3: Joint sparse training (N_V = 2 steps) + bitwise freeze verify against ckpt_0!
    _run_sparse_steps(model, ticket_1_joint, n_steps=2, seed=20)
    ckpt_1_final = str(root / "training" / "MedBookVQA")
    _save_safetensors_dir(model, ckpt_1_final)
    vf_1_joint = str(root / "verify" / "task_1_joint.json")
    _run_cli([
        sys.executable, "src/verify_freeze.py",
        "--prev_model", ckpt_0, "--cur_model", ckpt_1_final,
        "--ticket", ticket_1_joint, "--out_json", vf_1_joint,
    ])
    rep_1_joint = json.load(open(vf_1_joint))
    assert rep_1_joint["violating_coords_outside_ticket"] == 0
    assert rep_1_joint["text_ticket_coords_changed"] > 0
    assert rep_1_joint["vision_ticket_coords_changed"] > 0

    # Stage 5: Update dual sensitivity memory (Omega_1^pi + Omega_1^Z)
    omega_pi_1 = str(root / "fisher" / "omega_pi_1.pt")
    omega_z_1 = str(root / "visual_sens" / "omega_z_1.pt")
    _compute_tiny_dual_sensitivity(model, omega_pi_1, omega_z_1, prev_omega_z=omega_z_0)

    # =========================================================================
    # TASK 2 (Navigation): Uniform/non-visual image -> Safe Gate MUST auto-collapse to Frozen-ViT!
    # =========================================================================
    calib_2_txt = str(root / "calib" / "task_2_text.pt")
    _run_calib_pass(model, "text", calib_2_txt, n_batches=4, seed=30)

    ticket_2_txt = str(root / "tickets" / "ticket_2_text.pt")
    json_2_txt = str(root / "tickets" / "ticket_2_text.json")
    _run_cli([
        sys.executable, "src/matc_select.py",
        "--branch", "text", "--calib", calib_2_txt,
        "--prev_cummask", cummask_1, "--prev_fisher", omega_pi_1,
        "--out_ticket", ticket_2_txt, "--out_json", json_2_txt,
        "--task_id", "2", "--total_tasks", "2", "--n_steps", "10",
        "--density", "0.20", "--lam", "1.0",
    ])

    _run_sparse_steps(model, ticket_2_txt, n_steps=2, seed=30)
    ckpt_2_tf = str(root / "training_text_first" / "Navigation")
    _save_safetensors_dir(model, ckpt_2_tf)
    vf_2_tf = str(root / "verify" / "task_2_text_first.json")
    _run_cli([
        sys.executable, "src/verify_freeze.py",
        "--prev_model", ckpt_1_final, "--cur_model", ckpt_2_tf,
        "--ticket", ticket_2_txt, "--out_json", vf_2_tf,
    ])
    assert json.load(open(vf_2_tf))["violating_coords_outside_ticket"] == 0

    # Stage 2a: Vision calibration with uniform images (zero spatial information -> w_vis == 0 -> grad == 0!)
    calib_2_vis = str(root / "calib" / "task_2_vision.pt")
    _run_calib_pass(model, "vision", calib_2_vis, n_batches=4, seed=30, uniform_image=True)

    # Stage 2b: Safe Selective Gate auto-collapses S_2^V -> empty (Frozen-ViT!)
    ticket_2_joint = str(root / "tickets" / "ticket_2_joint.pt")
    cummask_2 = str(root / "tickets" / "cummask_2.pt")
    json_2_vis = str(root / "tickets" / "ticket_2_vision.json")
    _run_cli([
        sys.executable, "src/matc_select.py",
        "--branch", "vision", "--calib", calib_2_vis,
        "--prev_cummask", cummask_1, "--prev_fisher", omega_pi_1, "--prev_omega_z", omega_z_1,
        "--merge_with_ticket", ticket_2_txt,
        "--out_ticket", ticket_2_joint, "--out_cummask", cummask_2, "--out_json", json_2_vis,
        "--task_id", "2", "--total_tasks", "2", "--n_steps", "8",
        "--density", "0.15", "--lam", "1.0", "--gamma_z", "1.0", "--tau_gate", "0.0",
    ])
    sum_2_vis = json.load(open(json_2_vis))
    assert sum_2_vis["gate_collapsed_to_frozen"] is True, "Safe Gate must collapse to Frozen-ViT on zero visual signal!"
    assert sum_2_vis["selected_units"] == 0

    # Stage 3: Joint sparse training -> ONLY disjoint Task-2 Text moves; 0 ViT coords & 0 Task-1 coords move!
    _run_sparse_steps(model, ticket_2_joint, n_steps=2, seed=40)
    ckpt_2_final = str(root / "training" / "Navigation")
    _save_safetensors_dir(model, ckpt_2_final)
    vf_2_joint = str(root / "verify" / "task_2_joint.json")
    _run_cli([
        sys.executable, "src/verify_freeze.py",
        "--prev_model", ckpt_1_final, "--cur_model", ckpt_2_final,
        "--ticket", ticket_2_joint, "--out_json", vf_2_joint,
    ])
    rep_2_joint = json.load(open(vf_2_joint))
    assert rep_2_joint["violating_coords_outside_ticket"] == 0
    assert rep_2_joint["vision_ticket_coords"] == 0
    assert rep_2_joint["vision_ticket_coords_changed"] == 0
    assert rep_2_joint["text_ticket_coords_changed"] > 0

    # Verify Task 1 and Task 2 tickets are strictly disjoint
    tk1 = torch.load(ticket_1_joint, map_location="cpu", weights_only=True)["ticket"]
    tk2 = torch.load(ticket_2_joint, map_location="cpu", weights_only=True)["ticket"]
    for k in set(tk1) & set(tk2):
        assert not bool((tk1[k] & tk2[k]).any()), f"Task 1 and Task 2 tickets overlapped in {k}!"

    # Verify MATC report CLI works cleanly
    _run_cli([
        sys.executable, "src/matc_report.py",
        "--root", str(root), "--res_root", str(res_root),
        "--datasets", "MedBookVQA", "Navigation",
        "--stage", "train", "--task_id", "1",
    ])
    _run_cli([
        sys.executable, "src/matc_report.py",
        "--root", str(root), "--res_root", str(res_root),
        "--datasets", "MedBookVQA", "Navigation",
        "--stage", "final",
    ])


@pytest.mark.parametrize("arch", ["qwen2_5_vl", "qwen2_vl"])
def test_matc_calib_select_train_verify_on_qwen2_5_and_qwen2_vl(tmp_path, arch):
    """Ensure MATC works identically across Qwen2.5-VL (SwiGLU ViT) and Qwen2-VL (fc1/fc2 ViT)."""
    from conftest import make_tiny_qwen2_5_vl, make_tiny_qwen2_vl

    model = make_tiny_qwen2_5_vl(seed=5) if arch == "qwen2_5_vl" else make_tiny_qwen2_vl(seed=5)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    base_dir = str(tmp_path / f"{arch}_base")
    _save_safetensors_dir(model, base_dir)

    calib_vis = str(tmp_path / f"{arch}_calib_vis.pt")
    payload = _run_calib_pass(model, "vision", calib_vis, n_batches=3, seed=7)
    assert payload["visual_delta_mean"] > 0.0

    tk_vis = str(tmp_path / f"{arch}_ticket_vis.pt")
    js_vis = str(tmp_path / f"{arch}_ticket_vis.json")
    _run_cli([
        sys.executable, "src/matc_select.py",
        "--branch", "vision", "--calib", calib_vis,
        "--out_ticket", tk_vis, "--out_json", js_vis,
        "--task_id", "1", "--total_tasks", "2", "--n_steps", "10",
        "--density", "0.20", "--lam", "0.0", "--tau_gate", "0.0",
    ])
    assert json.load(open(js_vis))["selected_units"] > 0

    _run_sparse_steps(model, tk_vis, n_steps=2, seed=7)
    after_dir = str(tmp_path / f"{arch}_after")
    _save_safetensors_dir(model, after_dir)
    vf_out = str(tmp_path / f"{arch}_verify.json")
    _run_cli([
        sys.executable, "src/verify_freeze.py",
        "--prev_model", base_dir, "--cur_model", after_dir,
        "--ticket", tk_vis, "--out_json", vf_out,
    ])
    vf = json.load(open(vf_out))
    assert vf["violating_coords_outside_ticket"] == 0
    assert vf["vision_ticket_coords_changed"] > 0
    assert vf["text_ticket_coords_changed"] == 0


def test_scripts_config_and_python_compile_checks():
    """Verify shell scripts source cleanly and all modified/new Python modules compile without syntax errors."""
    # Check config.sh evaluates T0 steps & exports cleanly
    res = subprocess.run(
        [
            "bash",
            "-c",
            "NUM_DEVICES=1 GPU_MEM_GB=80 IS_T4=0 source scripts/MATC/config.sh "
            "&& echo \"T0=$(compute_t0_steps 200) T0_600=$(compute_t0_steps 600) MAX=$(task_max_steps MedBookVQA)\"",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert "T0=30 T0_600=90 MAX=200" in res.stdout

    # Byte-compile every new/modified Python source file
    py_files = [
        "src/matc_utils.py",
        "src/matc_visual.py",
        "src/matc_select.py",
        "src/matc_report.py",
        "src/compute_visual_sensitivity.py",
        "src/compute_fisher.py",
        "src/verify_freeze.py",
        "src/params.py",
        "src/train/train_grpo.py",
        "src/trainer/__init__.py",
        "src/trainer/matc_calib_trainer.py",
        "src/trainer/sparse_grpo_trainer.py",
    ]
    _run_cli([sys.executable, "-m", "py_compile", *py_files])

