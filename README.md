<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark_dark.png">
  <img src="assets/wordmark_light.png" alt="🧵 CloudWeaver" width="560">
</picture>

### Generative 3D Cloud Reconstruction from a Single Satellite Image

[Paul Borne Pons](https://paulbornep.github.io/)<sup>1</sup> &nbsp;·&nbsp;
Kara D. Lamb<sup>2</sup> &nbsp;·&nbsp;
Mikolaj Czerkawski<sup>3</sup> &nbsp;·&nbsp;
Odran Sourdeval<sup>4</sup> &nbsp;·&nbsp;
Loïc Landrieu<sup>1</sup>

<sub><sup>1</sup> LIGM, CNRS, Univ Gustave Eiffel, ENPC, IP Paris &nbsp;
<sup>2</sup> Columbia University &nbsp;
<sup>3</sup> Asterisk Labs &nbsp;
<sup>4</sup> LOA, UMR 8518, CNRS, Univ. Lille</sub>

<br>

<a href="https://arxiv.org/abs/2612.29328"><img height="24" alt="arXiv 2612.29328" src="https://img.shields.io/badge/arXiv-2612.29328-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white"></a>
<a href="https://paulbornep.github.io/cloudweaver/"><img height="24" alt="Project page" src="https://img.shields.io/badge/Project-page-205EA6?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI%2BPHBhdGggZD0iTTcgMTguNWgxMC41YTQgNCAwIDAgMCAuMy04QTYgNiAwIDAgMCA2LjMgOS4zIDQuNiA0LjYgMCAwIDAgNyAxOC41eiIvPjwvc3ZnPg%3D%3D"></a>
<a href="https://paulbornep.github.io/cloudweaver/viewer.html"><img height="24" alt="3D viewer" src="https://img.shields.io/badge/3D-viewer-0E8A7E?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI%2BPHBhdGggZD0iTTEyIDIuNSAzLjUgN3YxMGw4LjUgNC41IDguNS00LjVWN3pNMy41IDcgMTIgMTEuNSAyMC41IDdNMTIgMTEuNXYxMCIvPjwvc3ZnPg%3D%3D"></a>
<a href="https://huggingface.co/NewtNewt/CloudWeaver"><img height="24" alt="Model on Hugging Face" src="https://img.shields.io/badge/Model-Hugging%20Face-E0A800?style=for-the-badge&logo=huggingface"></a>
<a href="https://source.coop/taco/3dclouds"><img height="24" alt="Data on source.coop" src="https://img.shields.io/badge/Data-source.coop-6E40C9?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI%2BPGVsbGlwc2UgY3g9IjEyIiBjeT0iNS41IiByeD0iOCIgcnk9IjMiLz48cGF0aCBkPSJNNCA1LjV2MTNjMCAxLjY2IDMuNTggMyA4IDNzOC0xLjM0IDgtM3YtMTNNNCAxMmMwIDEuNjYgMy41OCAzIDggM3M4LTEuMzQgOC0zIi8%2BPC9zdmc%2B"></a>

</div>

<br>

<p align="center"><img src="assets/overview.gif" alt="Many 3D clouds look the same from above: a deterministic model (FDL) averages them into one blurry cloud, while CloudWeaver samples sharp, plausible ones from noise, as accurate as the average but far more realistic." width="100%"></p>

## Highlights

- **3D ice clouds from a single geostationary image.** From one SEVIRI image covering about
  768 × 768 km, CloudWeaver reconstructs the corresponding 3D cloud ice water content, up to 19 km
  altitude. The problem is ambiguous: many different 3D clouds look the same from above. Where a
  deterministic model returns one smooth average of them, CloudWeaver samples from the
  distribution of 3D clouds consistent with the image, each draw a different, sharp, plausible cloud.
- **Trained without any 3D ground truth.** Radar and lidar only observe 1-pixel-wide vertical
  curtains. CloudWeaver learns a conditional flow-matching model of curtains at arbitrary
  positions and orientations, supervised by these observed curtains. At inference it assembles a
  volume from intersecting curtains, kept consistent where they cross, and interpolates the gaps.
- **A shared evaluation protocol.** Two datasets (IceCloudNet, FDL) and three competing methods,
  scored on accuracy, realism and calibration: much more realistic fields, with competitive
  pointwise accuracy and strong probabilistic scores.

## Quick start

```bash
uv sync                                             # Python 3.11+, CUDA torch
python scripts/download_dataset.py --fraction 0.05  # a 5 % subset of the FDL MSG data, no account
export FDL_PARQUET=METADATA/collection_frac0.05_seed0.parquet
cloudweaver oracle --max_samples 16 --n_ensemble 4 --out eval/demo.pt   # 4 curtains per scene
```

The released weights (EMA, 249 MB) come from the Hugging Face hub on first use, into
`checkpoints/cloudweaver_fdl.pt`. Every command takes `--help`.

<details>
<summary><b>More install options</b></summary>

```bash
uv sync --extra fulldisk     # + a SEVIRI full disk from EUMETSAT's Data Store or DestinE's Data Lake
                             #   (eumdac, destinelab, satpy, pyproj)
uv sync --extra render       # + the 6.2 µm renders (also needs an RTTOV 13.2 build, below)
python scripts/download_dataset.py         # the full FDL MSG split -> DATA/FDL/finetune/msg
python scripts/build_fdl_shards.py ...     # optional: ~360 tar shards instead of ~545k files
```

`FDL_DIR` puts the data elsewhere; `FDLDataset` reads loose files and shards alike. `--ckpt` takes
another checkpoint.

</details>

## Reproduce the paper

Every step is a subcommand of one CLI, `cloudweaver <step>` (`--help` on each).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline_dark.svg">
  <img src="assets/pipeline_light.svg" alt="Pipeline: the FDL test scenes go to oracle (curtains on the real track) and to weave (a 3D volume per seed); ensemble combines the 10 seeds; volumes and render turn the woven volumes into 6.2 µm images; score makes all the paper's tables from the oracle, the ensemble and the renders." width="100%">
</picture>
</p>

```bash
# (O): 16 curtains per scene, generated on the real CloudSat track
cloudweaver oracle --n_ensemble 16 --out eval/oracle.pt

# (3D): one full volume per scene and seed, read back on the track; seeds 0-9
# (seed 0 keeps its curtains, ~150 GB, for the renders; without them, add --no_curtains there too)
cloudweaver weave --seed 0 --out_dir eval/weave/seed0
for s in $(seq 1 9); do
  cloudweaver weave --no_curtains --seed $s --out_dir eval/weave/seed$s
done
for s in $(seq 0 9); do cloudweaver weave --merge --out_dir eval/weave/seed$s; done   # -> fm_3d.pt
cloudweaver ensemble --arm nn:200 --out eval/3d.pt eval/weave/seed*/fm_3d.pt

# the 6.2 µm renders of seed 0's volumes, for the ablation's Render column (RTTOV, below)
cloudweaver volumes --cache_dir eval/weave/seed0 --out eval/volumes
cloudweaver render --stage era5   --vol-dir eval/volumes                     # needs internet
cloudweaver render --stage render --vol-dir eval/volumes --out eval/renders  # CPU

# the scores: per-scene sums, then the tables with bootstrap SEs
cloudweaver score scene eval/oracle.pt --name O --members 10
cloudweaver score scene eval/3d.pt --name 3D
cloudweaver score table O 3D

# the geometry table: cloudy is anything above clear sky (IWC > 1e-5 g m-3)
cloudweaver score scene eval/oracle.pt --name O_geo --members 10 --cloud_thr 0 --no_kid
cloudweaver score scene eval/3d.pt --name 3D_geo --cloud_thr 0 --no_kid
cloudweaver score table O_geo 3D_geo --out_dir eval/scores/geometry

# the p-KID of the renders
cloudweaver score pkid features --renders eval/renders --feat eval/pkid      # 1 GPU
cloudweaver score pkid table --feat eval/pkid
```

`cells.csv` holds each model's values and SEs, `pairs.csv` the paired model differences, and
`rank.csv` the rank histogram (Fig. 4); units are mg m⁻³ and km. Every command runs on one GPU or shards over
`srun --ntasks=N ... --world_size N`, then `--merge` on the same output.

A whole SEVIRI disk, tile by tile, each tile inpainted from its solved neighbours:
`python scripts/fdl_full_disk.py` (`--source dedl` for the DestinE Data Lake, `--bbox` for a crop), then
`cloudweaver full-disk --whole-disk`.

<details>
<summary><b>The 6.2 µm renders, and building RTTOV 13.2</b></summary>

The volumes are rendered with RTTOV 13.2 in SEVIRI's 6.2 µm water-vapour channel (ERA5 clear-sky
atmosphere, Baran-2018 ice optics, along SEVIRI's slant line of sight). p-KID is the KID on 32 px
tiles of the renders against the observed band.

ERA5 is read from Google's public ARCO-ERA5 zarr over https; no account is needed. RTTOV
(<https://nwp-saf.eumetsat.int>) is free but needs a registration. Build v13.2 with its Python
wrapper and pass `--rttov <dir>` (default `~/rttov/rttov132`). With numpy >= 2 the f2py wrapper
needs the meson backend:

```bash
tar -xJf rttov132.tar.xz -C ~/rttov/rttov132 && cd ~/rttov/rttov132/src
# build/arch/gfortran-openmp-meson = gfortran-openmp with F2PY="f2py --backend meson"
../build/rttov_compile.sh                  # meson / ninja on PATH; no make -j (races on .mod)
cp ../src/wrapper/f2py_f2cmap .f2py_f2cmap # the kind map, or real(jprb) comes back as garbage
f2py --backend meson -c ../src/wrapper/rttov_wrapper_f2py.F90 -m rttov_wrapper_f2py \
  -I$PWD/../mod -I$PWD/../include -L$PWD/../lib -lrttov13_wrapper -lrttov13_mw_scatt \
  -lrttov13_brdf_atlas -lrttov13_other -lrttov13_emis_atlas -lrttov13_parallel \
  -lrttov13_coef_io -lrttov13_main -lgomp  # then copy the .so to ../lib/rttov_wrapper_f2py.so
```

Coefficients: `rtcoef_rttov13/rttov13pred54L/rtcoef_msg_{1..4}_seviri_o3.dat`, and
`sccldcoef_msg_{1..4}_seviri.dat` from `cldaer_visir/sccldcoef_visir.tar.bz2` (not the
`_ironly` ones) into `rtcoef_rttov13/cldaer_visir/`.

</details>

<details>
<summary><b>Ablations</b> (flags of <code>weave</code>)</summary>

| Row | Flags |
|---|---|
| Random + S + NN (the method) | defaults |
| Variational / Bilinear completion | `--fills nn tv_moore bilinear`, then `cloudweaver ensemble --arm tv_moore:200` / `bilinear:200` |
| Random + I | `--independent` |
| Parallel + I * | `--curtain_sampler parallel --independent --n_curtains 256` |
| Criss-cross + S * | `--curtain_sampler crisscross --n_curtains 512` |
| Member oracle | `--members 10 --out_dir eval/weave/m10`: 10 members per scene in one run, the oracle arm stored with them |

\* The paper's numbers for these two rows come from an earlier run, with
`--curtain_order row_major`.

</details>

<details>
<summary><b>Seeding and determinism</b></summary>

Member m of a scene is seeded by `(seed, sample_id, m)` (its noise, and in `weave` its
curtains), so a draw doesn't depend on batching, rank count or subset, and `weave`'s oracle arm
is `oracle`'s member m. With `--hardware deterministic`, a rerun on the same GPU is bitwise
identical; another GPU model or torch version can draw other noise from the same seed.

</details>

## Pixel embeddings

The conditioning encoder (a ResNet-34 U-Net) maps every SEVIRI pixel to an 80-dimensional
embedding, at the input's 3 km resolution. For one test tile:

```python
import torch
from cloudweaver.evaluate.common import build_dataset, load_model

cfg, model, _ = load_model(device="cuda")                  # released weights, from the HF hub
sample = build_dataset(cfg, "test")[0]                     # one FDL test tile, normalised
image = torch.as_tensor(sample["image"])[None].cuda()      # [1, 17, 256, 256]: 15 bands + 2 time
with torch.no_grad():
    emb = model.conditioner.features(image)                # [1, 80, 256, 256]
```

Over whole disks and a whole day, as a video of the first three principal components:

```bash
for t in $(seq -w 0 23); do for m in 12 27 42 57; do     # 96 slots, from DestinE's Data Lake
  python scripts/fdl_full_disk.py --source dedl --time 2018-11-30T$t:$m --no-check
done; done
python scripts/embedding_pca_anim.py embed  --date 2018-11-30     # 1 GPU, ~5 s per disk
python scripts/embedding_pca_anim.py fit    --date 2018-11-30 --remove satz
python scripts/embedding_pca_anim.py frames --date 2018-11-30 --remove satz
python scripts/embedding_pca_anim.py video  --date 2018-11-30 --remove satz --fps 9
```

`embed` runs the encoder on native-resolution 256 px windows, blends them over the disk and caches
the embeddings at half resolution in fp16 (550 MB per disk). `fit` fits one PCA basis for every
frame; `--remove satz` first regresses out the viewing-angle trend (17 % of the variance),
`satz-sun` also the sun angle, `pixel-mean` each pixel's mean over the day. The Data Lake needs a
DestinE login (`DESP_USERNAME` / `DESP_PASSWORD` in `.env`); `--source eumetsat` (the default)
uses the EUMETSAT Data Store instead.

CloudSat flies at about 01:30 and 13:30 local time and has been daylight-only since 2011, so the
FDL tiles are 72 % day and 28 % night (2006–2011), with none at twilight: near the terminator the
encoder sees inputs it was not trained on.

The satellite azimuth input (FDL's convention, 0–360°, as in the training tiles) wraps from 360 to
0 along the 0° meridian north of the equator, so the embeddings change abruptly along that line.

## Train

```bash
python cloudweaver/train.py                       # the released run (2 GPUs x 16)
python cloudweaver/train.py experiment=overfit    # one batch, a sanity check
python scripts/fm_smoke_test.py                   # one real batch + backward, CPU is fine
python -m pytest tests/ -q                        # the test suite
```

`configs/train.yaml` is the released run: MuonAdamW at lr 1e-4 (weight decay 0.1), warmup then
ReduceLROnPlateau, EMA 0.9999. The released checkpoint is epoch 39.

## Citation

```bibtex
@article{bornepons2026cloudweaver,
  title   = {CloudWeaver: Generative 3D Cloud Reconstruction from a Single Satellite Image},
  author  = {Borne Pons, Paul and Lamb, Kara D. and Czerkawski, Mikolaj and Sourdeval, Odran and Landrieu, Loic},
  journal = {arXiv preprint arXiv:2612.29328},
  year    = {2026}
}
```

## Acknowledgements

We thank Kai Jeggle and the Atmospheric Physics group of Ulrike Lohmann at ETH Zurich for
providing the IceCloudNet dataset, and the FDL team, in particular Anna Jungbluth and Benoit
Tremblay for sharing the FDL model weights, and Emiliano Díaz Salas-Porras and César Aybar for
their insights into its code and dataset. This work was supported by Hi! PARIS
(ANR-23-IACL-0005). Paul Borne Pons and Odran Sourdeval acknowledge support from the Centre
national d'études spatiales (CNES) through the EarthCARE and CIRSys3D projects, and Odran
Sourdeval from the Agence Nationale de la Recherche (ANR) through the GLACIATE project
(ANR-23-CE01-0022). This work was granted access to the HPC resources of IDRIS and CINES under
GENCI allocations AD011015196, AD011015196R1, AD011015196R2, AD011017497, A0180116178 and
A0200116178, and we thank Asterisk Labs for additional compute.

MIT License, see [LICENSE](LICENSE).
