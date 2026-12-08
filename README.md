<div align="center">

<h1>🧵 CloudWeaver</h1>

<h3>Generative 3D Cloud Reconstruction from a Single Satellite Image</h3>

[Paul Borne-Pons](https://paulbornep.github.io/)<sup>1</sup> &nbsp;·&nbsp;
Kara D. Lamb<sup>2</sup> &nbsp;·&nbsp;
Mikolaj Czerkawski<sup>3</sup> &nbsp;·&nbsp;
Odran Sourdeval<sup>4</sup> &nbsp;·&nbsp;
Loïc Landrieu<sup>1</sup>

<sup>1</sup> LIGM, CNRS, Univ Gustave Eiffel, ENPC, IP Paris &nbsp;
<sup>2</sup> Columbia University &nbsp;
<sup>3</sup> Asterisk Labs &nbsp;
<sup>4</sup> LOA, UMR 8518, CNRS, Univ. Lille

<!-- TODO: link the arXiv badge once the paper is out -->
![arXiv](https://img.shields.io/badge/arXiv-soon-b31b1b?style=flat-square)
[![Project page](https://img.shields.io/badge/Project-page-205ea6?style=flat-square)](https://paulbornep.github.io/cloudweaver/)
[![3D viewer](https://img.shields.io/badge/3D-viewer-205ea6?style=flat-square)](https://paulbornep.github.io/cloudweaver/viewer.html)
[![Data](https://img.shields.io/badge/Data-source.coop-205ea6?style=flat-square)](https://source.coop/taco/3dclouds)
[![Model](https://img.shields.io/badge/🤗%20Model-NewtNewt%2FCloudWeaver-205ea6?style=flat-square)](https://huggingface.co/NewtNewt/CloudWeaver)
[![License: MIT](https://img.shields.io/badge/License-MIT-555?style=flat-square)](LICENSE)

</div>

<p align="center"><img src="assets/teaser.webp" alt="From one top-view image, CloudWeaver generates vertical curtains one after the other, each conditioned on the ones already drawn, and fills the volume between them." width="100%"></p>

Recovering the 3D structure of a cloud from a satellite image alone is an ambiguous task: many
different clouds look the same from above. Instead of regressing one blurry average,
**CloudWeaver samples from the distribution of plausible 3D cloud structures.**

<p align="center"><img src="assets/overview.gif" alt="Many 3D clouds look the same from above: a deterministic model (FDL) averages them into one blurry cloud, while CloudWeaver samples sharp, plausible ones from noise, as accurate as the average but far more realistic." width="100%"></p>

Radar and lidar only observe clouds along a one-pixel-wide vertical curtain under the satellite
track. CloudWeaver learns a conditional flow-matching model of these curtains given the
top-view image, for any line through it. At inference it weaves a full volume from many
intersecting curtains, each consistent with the ones already drawn, and fills the remaining gaps.

This repository has the released model (Meteosat SEVIRI, trained on the FDL 3D-clouds dataset),
its training, the inference and scoring behind the paper's numbers, and the 6.2 µm RTTOV renders.

## Install

```bash
uv sync                      # Python 3.11+, CUDA torch
uv sync --extra fulldisk     # + a SEVIRI full disk from EUMETSAT's Data Store (eumdac, satpy)
uv sync --extra render       # + the 6.2 µm renders (also needs an RTTOV 13.2 build, see below)
```

## Data and checkpoint

```bash
python scripts/download_dataset.py           # FDL MSG split -> DATA/FDL/finetune/msg (no account)
python scripts/download_dataset.py --fraction 0.05   # a 5 % per-split subset, then
export FDL_PARQUET=METADATA/collection_frac0.05_seed0.parquet   # (its index) for every command
python scripts/build_fdl_shards.py ...       # optional: ~360 tar shards instead of ~545k files
```

Set `FDL_DIR` to put the data elsewhere. Everything reads it through `FDLDataset`, which
handles the loose files and the shards alike.

The released weights (EMA, 249 MB) are downloaded from the Hugging Face hub into
`checkpoints/cloudweaver_fdl.pt` the first time a command needs them; `--ckpt` takes another file.

## Train

```bash
python cloudweaver/train.py                              # the released model's run (2 GPUs x 16)
python cloudweaver/train.py experiment=overfit           # one batch, sanity check
python scripts/fm_smoke_test.py                          # one real batch + backward, CPU is fine
```

`configs/train.yaml` is the released model's run: MuonAdamW at lr 1e-4 (weight decay 0.1),
warmup followed by ReduceLROnPlateau, and EMA 0.9999. The released checkpoint is epoch 39.

## Inference

`cloudweaver <command>` (installed with the package; `python -m cloudweaver.eval` is the same) runs
every step below; `cloudweaver <command> --help` lists its flags. All of them run on one GPU and also shard across `srun --ntasks=N ... --world_size N`.
Use `--merge` on the same output to combine the shards. Each scene's noise is seeded by
`(seed, sample_id[, member])`, so a scene's draw doesn't depend on batching, rank count or
subset. With `--hardware deterministic`, a rerun on the same GPU is bitwise identical.

| | What | Command |
|---|---|---|
| (O) | oracle: the curtain generated on the real overpass, 16 members | `cloudweaver oracle --n_ensemble 16 --out eval/oracle.pt` |
| (3D) | 200 sequential random curtains + NN fill, read back on the overpass; one seed | `cloudweaver sweep3d --no_curtains --seed 0 --out_dir eval/sweep3d/seed0` |
| (3D) ensemble | seeds 0-9 stacked into a 10-member cache | `cloudweaver stack --arm nn:200 --out eval/3d.pt eval/sweep3d/seed*/fm_3d.pt` |
| member oracle | `cloudweaver sweep3d --members M`: M members per scene in one sweep, each with its own curtains and noise. The oracle arm is stored with them | `... --members 10 --out_dir eval/sweep3d/m10` |
| full disk | a whole SEVIRI disk, 256 px tiles every 192 px, each tile inpainted from its overlap with tiles already solved (paper figure: 2018-11-30 12:42 UTC) | `python scripts/fdl_full_disk.py` then `cloudweaver full-disk --whole-disk` |

Ablation variants (paper's ablation table) are flags of `sweep3d`:

| Row | Flags |
|---|---|
| Random + S + NN (the method) | defaults |
| Variational / Bilinear completion | `--fills nn tv_moore bilinear`, then `cloudweaver stack --arm tv_moore:200` / `bilinear:200` |
| Random + I | `--curtain_sampler uniform --independent` |
| Parallel + I | `--curtain_sampler parallel --independent --n_curtains 256` |
| Criss-cross + S | `--curtain_sampler crisscross --n_curtains 512` |

## Scores

`cloudweaver score` computes every number in the paper's tables.

```bash
# per scene sums, Inception features of each curtain, column geometry, rank of the truth
cloudweaver score scene eval/oracle.pt --name O --members 10
cloudweaver score scene eval/3d.pt     --name 3D
# the table: RMSE, CRPS (fair), MAE (mean / median), KID x 1000, IoU, thickness / top / base errors;
# +- = 2000 bootstrap draws over test days (and over scenes), paired across models
cloudweaver score table O 3D
```

The outputs are `cells.csv` (each model's values and SEs), `pairs.csv` (the differences between
models) and `rank.csv` (Fig. 4). Errors are in physical units: mg m⁻³ for RMSE / MAE / CRPS, km
for the geometry. A cloud is any voxel above 0.002 in stored [0, 1] space.

## 6.2 µm renders (ablation "Render" column)

The 3D volumes are rendered in RTTOV 13.2 at SEVIRI's 6.2 µm water-vapour channel, with ERA5
for the clear-sky atmosphere and Baran-2018 ice optics, along SEVIRI's slant line of sight.
The renders are then compared to the observed image with p-KID, a KID on 32 px tiles.

```bash
cloudweaver volumes --cache_dir <sweep> --out eval/volumes     # IWC volumes
cloudweaver render --stage era5   --vol-dir eval/volumes                     # needs internet
cloudweaver render --stage render --vol-dir eval/volumes --out eval/renders  # CPU
cloudweaver pkid features --renders eval/renders --feat eval/pkid           # 1 GPU
cloudweaver pkid table --feat eval/pkid
```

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

## Tests

```bash
python -m pytest tests/ -q
```

## Citation

```bibtex
@article{bornepons2026cloudweaver,
  title   = {CloudWeaver: Generative 3D Cloud Reconstruction from a Single Satellite Image},
  author  = {Borne-Pons, Paul and Lamb, Kara D. and Czerkawski, Mikolaj and Sourdeval, Odran and Landrieu, Lo{\"i}c},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## Acknowledgements

We thank Kai Jeggle and the Atmospheric Physics group of Ulrike Lohmann at ETH Zurich for
providing the IceCloudNet dataset, and the FDL team, in particular Anna Jungbluth and Benoit
Tremblay for sharing the FDL model weights, and Emiliano Díaz Salas-Porras and César Aybar for
their insights into its code and dataset. This work was supported by Hi! PARIS
(ANR-23-IACL-0005). Paul Borne-Pons and Odran Sourdeval acknowledge support from the Centre
national d'études spatiales (CNES) through the EarthCARE and CIRSys3D projects, and Odran
Sourdeval from the Agence Nationale de la Recherche (ANR) through the GLACIATE project
(ANR-23-CE01-0022). This work was granted access to the HPC resources of IDRIS and CINES under
GENCI allocations AD011015196, AD011015196R1, AD011015196R2, AD011017497, A0180116178 and
A0200116178, and we thank Asterisk Labs for additional compute.

## License

MIT, see [LICENSE](LICENSE).
