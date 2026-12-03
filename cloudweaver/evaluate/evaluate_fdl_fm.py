"""(O): the curtain generated on each scene's real overpass, `--n_ensemble` members, over a split.

Writes a `.pt` cache that `score` reads:

    y_hat_profile_data_list   list[Tensor[A, C, Z]] ([N, A, C, Z] with N > 1 members), fp16
    dardar_profile_data_list  list[Tensor[A, C, Z]]  the CloudSat curtain
    + channel_names / normalization / patch_idx / sample_id / raw_W / dates / sampling / timing

A = valid along-track columns (raw_W), C = generated variables, Z = 80 levels, all in the
[0, 1] stored space. Each member's noise is seeded by (--seed, sample_id, member), so the draws
do not depend on batching, ranks or GPU; `--hardware` sets the batch size, members per call and
compilation per GPU (`configs/hardware/`), `deterministic` makes a run bitwise repeatable.

    cloudweaver oracle --n_ensemble 16 --out eval/oracle.pt          # the paper's (O)
    srun --ntasks=4 ... cloudweaver oracle ... --world_size 4; cloudweaver oracle --merge --out <same>
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", ".env"],
    pythonpath=True,
    dotenv=True,
)

import argparse  # noqa: E402
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from cloudweaver.data.constants import CS_VARS
from cloudweaver.evaluate.common import (SPLIT_KEYS, build_loader, load_hardware, load_model,
                                         local_device, merge_shards, norm_spec, rank_world,
                                         sample_batch, shard_path, to_stored)


@torch.no_grad()
def generate(module, loader, indices, device, n_ensemble, use_autocast,
             member_chunk=1, seed=0, pad_batches=False, temperature=1.0):
    # every prediction stays in host RAM until the one save: fp16 halves it (~50 GB at 16 members)
    yhat_list, dardar_list = [], []
    meta_list, patch_idx, sample_ids, dates, raw_ws = [], [], [], [], []
    channel_names = list(module.gen_channels)

    autocast_ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
                    if use_autocast and device.type == "cuda" else nullcontext())

    # the loader keeps sampler order, so this rank's row indices give each sample's dataset row
    idx_iter = iter(indices)
    desc = f"sampling (N={n_ensemble})"
    batch_s = []                     # wall time per batch; [0] includes compile / warm-up
    t_prev = time.perf_counter()
    for batch in tqdm(loader, desc=desc, mininterval=30):
        img_cpu = batch["image"]
        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}

        # converted on the GPU, one host copy per batch
        target = to_stored(module.target_channels(batch))   # [B, A_full, C, Z]
        pred = to_stored(                                         # [N, B, A_full, C, Z]
            sample_batch(module, batch, n_ensemble, member_chunk, seed,
                         autocast_ctx, pad_to=loader.batch_size if pad_batches else None,
                         temperature=temperature),
            dtype=torch.float16)
        t_now = time.perf_counter()
        batch_s.append((t_now - t_prev, target.shape[0]))
        t_prev = t_now

        raw_w = batch["raw_W"]
        batch_dates = batch.get("date")
        batch_indices = [next(idx_iter) for _ in range(target.shape[0])]

        for i in range(target.shape[0]):
            w = int(raw_w[i])
            if w <= 0:
                continue
            # [N, w, C, Z]; no member axis for one member. clone: a slice would keep the batch alive
            members = pred[:, i, :w].clone(memory_format=torch.contiguous_format)
            yhat_list.append(members[0] if n_ensemble == 1 else members)
            dardar_list.append(target[i, :w].clone(memory_format=torch.contiguous_format))

            # time channels 15/16 appended by AddTimeChannels: [frac_year, frac_day]
            meta_list.append(img_cpu[i, 15:17].mean(dim=(1, 2)))
            patch_idx.append(batch_indices[i])
            sample_ids.append(int(batch["sample_id"][i]))
            raw_ws.append(w)
            if batch_dates is not None:
                dates.append(batch_dates[i])

    # steady state: every batch after the first (compile, warm-up)
    total = sum(t for t, _ in batch_s)
    steady = batch_s[1:] or batch_s
    s_per_scene = sum(t for t, _ in steady) / max(1, sum(n for _, n in steady))
    timing = {"total_s": total, "first_batch_s": batch_s[0][0] if batch_s else 0.0,
              "steady_s_per_scene": s_per_scene,
              "steady_curtains_per_s": n_ensemble / s_per_scene if s_per_scene else 0.0,
              "peak_mem_gib": (torch.cuda.max_memory_allocated(device) / 2 ** 30
                               if device.type == "cuda" else 0.0)}
    print(f"timing: {total:.0f} s total, first batch {timing['first_batch_s']:.1f} s, steady "
          f"{s_per_scene:.3f} s/scene = {timing['steady_curtains_per_s']:.1f} curtains/s, "
          f"peak {timing['peak_mem_gib']:.1f} GiB")

    return {
        "timing": timing,
        "y_hat_profile_data_list": yhat_list,
        "dardar_profile_data_list": dardar_list,
        "channel_names": channel_names,
        "n_ensemble": n_ensemble,
        "meta_data": torch.stack(meta_list) if meta_list else torch.empty(0),
        "patch_idx": torch.tensor(patch_idx),
        "sample_id": torch.tensor(sample_ids),
        "raw_W": torch.tensor(raw_ws),
        "dates": dates,
        "n_overpass": len(yhat_list),
        "normalization": {n: norm_spec(n) for n in channel_names},
        "height_levels": None,
        "variables": [CS_VARS[n]["long_name"] for n in channel_names],
        "units": [CS_VARS[n]["unit"] for n in channel_names],
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", default=None,
                        help="release checkpoint (default: checkpoints/cloudweaver_fdl.pt)")
    parser.add_argument("--out", required=True, help="output .pt")
    parser.add_argument("--split", default="test", choices=list(SPLIT_KEYS))
    parser.add_argument("--n_ensemble", type=int, default=1,
                        help="ensemble members per sample; 1 = single prediction")
    parser.add_argument("--hardware", default="auto",
                        help="configs/hardware/<name>.yaml: backends + the `evaluate` speed "
                             "knobs below; auto = from the GPU name, none = neither, "
                             "deterministic = bitwise repeatable on one GPU")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="scenes per batch (default: the hardware's, else 16)")
    parser.add_argument("--member_chunk", type=int, default=None,
                        help="ensemble members per denoiser call (default: the hardware's, "
                             "else 1)")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                        help="torch.compile denoiser + conditioner backbone (default: the "
                             "hardware's, else off)")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--max_samples", type=int, default=None,
                        help="cap the split (sequential prefix, or see --subset_seed) for a quick run")
    parser.add_argument("--subset_seed", type=int, default=None,
                        help="with --max_samples: a seeded-random subset instead of the prefix "
                             "(the parquet is tile-sorted, so a prefix is one region)")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="multiply the initial noise (on top of the run's noise_scale); same "
                             "unit draws at every temperature")
    parser.add_argument("--steps", type=int, default=10, help="ODE steps (the paper: 10)")
    parser.add_argument("--sampling_method", default="euler", choices=["euler", "heun"],
                        help="ODE stepper (the paper: euler)")
    parser.add_argument("--last_pass_fp32", action="store_true",
                        help="the ODE's last pass (the sample) in fp32 even under bf16 autocast "
                             "(Module.last_pass_fp32); the paper's numbers are bf16 throughout")
    parser.add_argument("--seed", type=int, default=0,
                        help="noise is seeded per (seed, sample_id, member), so the draws do "
                             "not depend on batching, ranks or GPU; -1 = global RNG")
    parser.add_argument("--no_autocast", action="store_true",
                        help="solve the ODE in fp32 instead of the training bf16 regime")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--merge", action="store_true",
                        help="skip generation; merge --world_size shard files into --out "
                             "(run once, after every rank's srun task has finished)")
    parser.add_argument("--world_size", type=int, default=None,
                        help="number of parallel ranks sharding the split; default: "
                             "SLURM_NTASKS/WORLD_SIZE, else 1 (single process)")
    args = parser.parse_args()

    if args.n_ensemble < 1:
        parser.error("--n_ensemble must be >= 1")

    _, env_world_size = rank_world()
    world_size = args.world_size if args.world_size is not None else env_world_size

    if args.merge:
        if not args.out:
            parser.error("--merge requires --out (the shard files' base path)")
        merge_shards(Path(args.out), world_size)
        return

    rank, _ = rank_world()
    device = local_device(args.device, rank)
    hw_name, hw = load_hardware(args.hardware, device)
    # before any GPU op: DISABLE_ADDMM_CUDA_LT is read at the first addmm
    from cloudweaver.train import apply_backends
    apply_backends(hw.get("backends") or {})
    hw_eval = hw.get("evaluate") or {}
    batch_size = args.batch_size or hw_eval.get("batch_size", 16)
    member_chunk = min(args.member_chunk or hw_eval.get("member_chunk", 1), args.n_ensemble)
    use_compile = hw_eval.get("compile", False) if args.compile is None else args.compile
    print(f"device: {device} (rank {rank}/{world_size}) | hardware {hw_name}: "
          f"batch {batch_size} x {member_chunk} members/call, compile {use_compile}")

    cfg, module, ckpt_path = load_model(
        args.ckpt, device, instance_overrides=OmegaConf.select(hw, "model.instance"))
    if use_compile:
        # compile the backbone in place (state_dict keys unchanged); the last batch is padded
        module.denoiser.compile()
        module.conditioner.backbone.compile()

    module.steps = args.steps
    module.method = args.sampling_method
    module.last_pass_fp32 = args.last_pass_fp32
    grid = module.sampling_grid().tolist()
    print(f"sampling   : method={module.method} steps={module.steps} "
          f"grid={[round(t, 4) for t in grid]}")

    loader, n_samples, indices = build_loader(
        cfg, args.split, batch_size, args.num_workers, args.max_samples,
        rank, world_size, subset_seed=args.subset_seed)

    blob = generate(module, loader, indices, device, args.n_ensemble,
                    use_autocast=not args.no_autocast, member_chunk=member_chunk,
                    seed=args.seed, pad_batches=use_compile,
                    temperature=args.temperature)
    blob.update({
        "checkpoint": str(ckpt_path),
        "split": SPLIT_KEYS[args.split],
        "n_samples": n_samples,
        "sampling": {
            "method": module.method,
            "steps": module.steps,
            "time_grid": grid,
            "last_pass_fp32": module.last_pass_fp32,
            "n_ensemble": args.n_ensemble,
            "seed": args.seed,
            "temperature": args.temperature,
            "noise_scale": module.noise_scale,
            "subset_seed": args.subset_seed,
            "noise": "per (seed, sample_id, member)" if args.seed >= 0 else "global RNG",
            "hardware": hw_name,
            "batch_size": batch_size,
            "member_chunk": member_chunk,
            "compile": use_compile,
            "autocast": "bf16" if (not args.no_autocast and device.type == "cuda") else "fp32",
        },
    })

    out = Path(args.out)
    # world_size > 1: one shard per rank; --merge combines them
    out_path = shard_path(out, rank, world_size) if world_size > 1 else out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, out_path)
    print(f"wrote {blob['n_overpass']} overpass slices x {args.n_ensemble} members "
          f"from {n_samples} samples -> {out_path}")


if __name__ == "__main__":
    main()
