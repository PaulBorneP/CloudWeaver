"""Combine single-member `weave` caches (one per --seed) into one M-member ensemble cache: the
`--arm` fill of seed m becomes member m (the paper's (3D): seeds 0-9, nn:200).

    cloudweaver ensemble --arm nn:200 --out <3d.pt> <seed0/fm_3d.pt> <seed1/fm_3d.pt> ...
"""
import argparse

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("caches", nargs="+")
    p.add_argument("--arm", default="nn:200")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    fill, n = a.arm.split(":")
    n = int(n)

    blobs = [torch.load(c, weights_only=False, mmap=True) for c in a.caches]
    ref = blobs[0]
    for c, b in zip(a.caches, blobs):
        assert b.get("n_ensemble", 1) == 1, c
        assert list(b["sample_id"]) == list(ref["sample_id"]), f"{c}: sample_id order differs"
        assert list(b["channel_names"]) == list(ref["channel_names"]), c
        seed = b.get("sampling", {}).get("seed")
        print(f"{c}: seed {seed}, {len(b['sample_id'])} overpasses")
    seeds = [b.get("sampling", {}).get("seed") for b in blobs]
    assert None in seeds or len(set(seeds)) == len(seeds), f"duplicate seeds {seeds}"
    # different draws, not one cache twice: pairs must differ on most sampled overpasses
    sample = range(0, len(ref["sample_id"]), 200)
    for j in range(1, len(blobs)):
        same = sum(torch.equal(ref["fill_profile_data_list"][fill][n][i],
                               blobs[j]["fill_profile_data_list"][fill][n][i]) for i in sample)
        print(f"member {j}: identical to member 0 on {same}/{len(sample)} sampled overpasses")
        assert same < len(sample) // 2, f"{a.caches[j]} looks like a copy of {a.caches[0]}"
    for i in range(len(ref["sample_id"])):     # same targets in every cache
        if i % 2000 == 0:
            assert all(torch.equal(b["dardar_profile_data_list"][i], ref["dardar_profile_data_list"][i])
                       for b in blobs[1:]), f"target {i} differs"

    out = {k: v for k, v in ref.items()
           if k not in ("y_hat_profile_data_list", "oracle_profile_data_list", "fill_profile_data_list",
                        "track_hit")}
    out["y_hat_profile_data_list"] = [
        torch.stack([b["fill_profile_data_list"][fill][n][i] for b in blobs])
        for i in range(len(ref["sample_id"]))]
    out["n_ensemble"] = len(blobs)
    out["stacked_from"] = {"caches": list(a.caches), "arm": a.arm, "seeds": seeds,
                           "note": "member m = the --seed seeds[m] weave run's fill, read back on the track"}
    torch.save(out, a.out)
    print(f"-> {a.out}: {len(blobs)} members, seeds {seeds}, arm {a.arm}")


if __name__ == "__main__":
    main()
