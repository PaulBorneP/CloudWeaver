"""PCA animations of the conditioning encoder's features over SEVIRI full disks or crops.

    full_disk.tif per slot (scripts/fdl_full_disk.py)
      -> embed : encoder features stitched over the disk (GPU), 2x2-averaged, fp16
                 -> <cache>/<slot>.npy [H/2, W/2, 80] + <slot>.mask.npy [H/2, W/2]
      -> fit   : one PCA basis (80 -> 3) over pixels pooled from every slot + 1-99 % colour limits
                 -> <cache>/bases/<name>.pt
      -> frames: per slot, satellite image | PCA RGB -> <cache>/frames/<name>/frame_###.png
      -> video : ffmpeg -> <cache>/<name>.mp4

The encoder always sees native-resolution 256 x 256 windows, as in training; only its output is
averaged to half resolution for the cache.

    python scripts/embedding_pca_anim.py embed  --date 2018-11-30
    python scripts/embedding_pca_anim.py fit    --date 2018-11-30
    python scripts/embedding_pca_anim.py frames --date 2018-11-30
    python scripts/embedding_pca_anim.py video  --date 2018-11-30

A crop (fdl_full_disk.py --bbox) over several days, at full resolution, panels stacked:

    python scripts/embedding_pca_anim.py embed  --input-dir DATA/uk_2026-10 \
        --date 2026-10-20:2026-10-26 --cache DATA/embeddings/uk_2026-10 --scale 1
    python scripts/embedding_pca_anim.py frames ... --layout wide --fade none --place "UK"
"""

import pyrootutils

root = pyrootutils.setup_root(__file__, indicator=[".git"], pythonpath=True, dotenv=False)

import argparse
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

import hydra
import matplotlib
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling

from cloudweaver.data.constants import BAND_MAPPING
from cloudweaver.data.full_disk import (CHANNELS, MAX_SATZ, SATZ, SUNZ, TILE, fdl_date,
                                        scan_end_time)
from cloudweaver.evaluate.common import load_model

SATELLITES = {"MSG1": "Meteosat-8", "MSG2": "Meteosat-9", "MSG3": "Meteosat-10",
              "MSG4": "Meteosat-11"}
RIM_END_DEG = 78.0          # the PCA panel fades from MAX_SATZ (70°) to black at this viewing angle
WORDMARK = {"white": root / "assets" / "wordmark_light.png",     # dark lettering
            "black": root / "assets" / "wordmark_dark.png"}
STYLE = {"white": {"bg": (255, 255, 255), "text": (0, 0, 0), "note": (60, 60, 60),
                   "faint": (115, 115, 115)},
         "black": {"bg": (0, 0, 0), "text": (255, 255, 255), "note": (200, 200, 200),
                   "faint": (140, 140, 140)}}
# --style asterisk (asterisk.coop/brand): League Spartan, accents indigo #492ae8 on white, mint
# #c4ffc2 on black. --style neutral: DejaVu Sans, accents in the text colour.
ACCENT = {"white": (73, 42, 232), "black": (196, 255, 194)}
BRAND_FONT = Path.home() / ".local" / "share" / "fonts" / "league-spartan" / "LeagueSpartan[wght].ttf"
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"


# ---- slots and inputs ----------------------------------------------------------------------
def find_slots(input_dir: Path, dates: str) -> list[str]:
    """Product ids under `input_dir` with a converted tif whose scan ends on `dates` (one day, or
    an inclusive range FIRST:LAST), in time order. ISO dates compare correctly as strings."""
    first, _, last = dates.partition(":")
    slots = [p.parent.name for p in input_dir.glob("*/full_disk.tif")
             if first <= scan_end_time(p.parent.name).strftime("%Y-%m-%d") <= (last or first)]
    return sorted(slots, key=scan_end_time)


def tif_path(args, slot: str) -> Path:
    """The slot's converted tif under --input-dir."""
    return Path(args.input_dir) / slot / "full_disk.tif"


def date_range(dates: str) -> tuple[datetime, datetime]:
    """--date (one day or FIRST:LAST) -> (first day 00:00, the day after the last 00:00)."""
    first, _, last = dates.partition(":")
    return (datetime.strptime(first, "%Y-%m-%d"),
            datetime.strptime(last or first, "%Y-%m-%d") + timedelta(days=1))


def image_transforms(cfg, h: int, w: int):
    """The run's image transforms (NormalizeImage, AddTimeChannels, FillNaN) sized to a whole disk.

    All three are per pixel, or constant planes (the time channels), so applying them to the disk
    and then cutting windows equals cutting windows and applying them per window.
    """
    tcfg = cfg.data.transforms.test
    names = [n for n in tcfg.order if n != "normalize_cs"]
    fns = [hydra.utils.instantiate(tcfg[n], **({"h": h, "w": w} if n == "add_time_channels" else {}))
           for n in names]

    def apply(d):
        for f in fns:
            d = f(d=d)
        return d
    return apply


class DiskInputs(torch.utils.data.Dataset):
    """Slot -> (slot, model input [17, H, W] float32, on-disk mask [H, W]), read in a worker."""

    def __init__(self, slots: list[str], cfg, input_dir: Path):
        self.slots, self.cfg, self.input_dir = slots, cfg, input_dir

    def __len__(self):
        return len(self.slots)

    def __getitem__(self, i):
        slot = self.slots[i]
        with rasterio.open(self.input_dir / slot / "full_disk.tif") as src:
            bands = src.read()                                         # [16, H, W] FDL band order
        on = np.isfinite(bands[: len(CHANNELS)]).all(0)
        tf = image_transforms(self.cfg, *on.shape)
        d = tf({"image": bands[BAND_MAPPING][:-1].astype(np.float32),   # drop the overpass mask
                "date": fdl_date(scan_end_time(slot))})
        return slot, torch.from_numpy(d["image"]), torch.from_numpy(on)


# ---- embed ---------------------------------------------------------------------------------
def window_positions(on: np.ndarray, stride: int) -> list[tuple[int, int]]:
    """Top-left corners of the windows that touch `on`: every `stride` px, plus one flush with the
    bottom and right edges when the grid does not reach them (a crop; the full disk, 3712 =
    256 + 27 * 128, is covered exactly)."""
    H, W = on.shape
    rows = sorted({*range(0, H - TILE + 1, stride), H - TILE})
    cols = sorted({*range(0, W - TILE + 1, stride), W - TILE})
    return [(r, c) for r in rows for c in cols if on[r:r + TILE, c:c + TILE].any()]


@torch.no_grad()
def disk_features(conditioner, image, on, stride: int, batch: int) -> torch.Tensor:
    """Encoder features over the whole disk -> [D, H, W] float32 on the GPU.

    Windows every `stride` px that touch the disk, blended with the sin^2 ramp of `cond_canvas`
    (cloudweaver/evaluate/fm_full_disk.py), accumulated on the GPU.
    """
    _, H, W = image.shape
    num = torch.zeros(conditioner.embed_dim, H, W, device=image.device)
    den = torch.zeros(H, W, device=image.device)
    ramp = torch.sin(torch.pi * (torch.arange(TILE, device=image.device) + 0.5) / TILE) ** 2
    weight = ramp[:, None] * ramp[None, :]
    pos = window_positions(on.cpu().numpy(), stride)
    for lo in range(0, len(pos), batch):
        chunk = pos[lo:lo + batch]
        x = torch.stack([image[:, r:r + TILE, c:c + TILE] for r, c in chunk])
        with torch.autocast("cuda", torch.bfloat16):
            feat = conditioner.features(x).float()
        for f, (r, c) in zip(feat, chunk):
            num[:, r:r + TILE, c:c + TILE] += f * weight
            den[r:r + TILE, c:c + TILE] += weight
    return num / den.clamp_min(1e-8)


def halve(feat: torch.Tensor, on: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """2x2 average over on-disk pixels only -> ([H/2, W/2, D] fp16, mask [H/2, W/2] bool)."""
    m = on.float()[None, None]
    cover = F.avg_pool2d(m, 2)
    f = F.avg_pool2d(feat[None] * m, 2) / cover.clamp_min(1e-6)
    mask = cover[0, 0] >= 0.5                       # at least half of the 4 pixels on the disk
    f = f[0].permute(1, 2, 0) * mask[..., None]
    return f.half().cpu().numpy(), mask.cpu().numpy()


def full(feat: torch.Tensor, on: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """No averaging: ([H, W, D] fp16, zero off the disk; mask [H, W] bool)."""
    return (feat.permute(1, 2, 0) * on[..., None]).half().cpu().numpy(), on.cpu().numpy()


def embed(args):
    cache = cache_dir(args)
    slots = [s for s in find_slots(Path(args.input_dir), args.date) if args.match in s]
    todo = [s for s in slots if args.overwrite or not (cache / f"{s}.npy").exists()]
    print(f"{len(slots)} slots on {args.date}, {len(todo)} to embed -> {cache}", flush=True)
    if not todo:
        return
    cfg, model, _ = load_model(device="cuda")
    loader = torch.utils.data.DataLoader(DiskInputs(todo, cfg, Path(args.input_dir)), batch_size=None,
                                         num_workers=min(args.workers, len(todo)),
                                         pin_memory=True, prefetch_factor=2)
    for slot, image, on in loader:
        t0 = time.time()
        image, on = image.cuda(non_blocking=True), on.cuda(non_blocking=True)
        feat = disk_features(model.conditioner, image, on, args.stride, args.batch)
        f, mask = halve(feat, on) if args.scale == 2 else full(feat, on)
        np.save(cache / f"{slot}.npy", f)
        np.save(cache / f"{slot}.mask.npy", mask)
        print(f"{slot}: {f.shape} in {time.time() - t0:.1f}s, "
              f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


# ---- fit -----------------------------------------------------------------------------------
def load_cached(cache: Path, slot: str) -> tuple[np.ndarray, np.ndarray]:
    """(features [H, W, D] fp16 memmap, mask [H, W] bool) of one slot."""
    return np.load(cache / f"{slot}.npy", mmap_mode="r"), np.load(cache / f"{slot}.mask.npy")


def read_band(tif: Path, band: int, shape: tuple[int, int]) -> np.ndarray:
    """Band `band` (0-based, FDL order) of a slot's tif, averaged to `shape`."""
    with rasterio.open(tif) as src:
        return src.read(band + 1, out_shape=shape, resampling=Resampling.average)


def satellite_zenith(tif: Path, shape: tuple[int, int]) -> np.ndarray:
    """Satellite zenith angle [deg] at `shape` (fixed geometry: the same for every 0° slot)."""
    return read_band(tif, SATZ, shape)


def solar_zenith(tif: Path, shape: tuple[int, int]) -> np.ndarray:
    """Solar zenith angle [deg] at `shape` (changes every slot)."""
    return read_band(tif, SUNZ, shape)


def rim_fade(satz: np.ndarray) -> np.ndarray:
    """1 up to MAX_SATZ (70°, the training tiles reach 70.8°), 0 from RIM_END_DEG, linear between."""
    return np.nan_to_num(np.clip((RIM_END_DEG - satz) / (RIM_END_DEG - MAX_SATZ), 0, 1))


REMOVE_NAMES = {"none": "global", "satz": "global-nosatz", "satz-sun": "global-nosatz-nosun",
                "pixel-mean": "global-anomaly"}
REMOVE_NOTES = {"none": "PCA 1–3 as RGB, one basis for all frames",
                "satz": "PCA 1–3 as RGB, one basis for all frames, viewing-angle trend removed",
                "satz-sun": "PCA 1–3 as RGB, one basis, viewing- and sun-angle trends removed",
                "pixel-mean": "PCA 1–3 as RGB, one basis, each pixel's daily mean removed"}


def angle_design(satz, sunz=None) -> torch.Tensor:
    """Satellite zenith [deg], any shape -> regressors (1, s, s^2), s = satz / 90; with the solar
    zenith `sunz` [deg] also (c, c^2, day), c = cos(sunz) and day the 0 -> 1 ramp from the
    terminator to 81° (`satellite_rgb`'s blend): the step where the visible channels go dark.
    """
    z = torch.as_tensor(np.nan_to_num(np.asarray(satz, dtype=np.float32)) / 90.0)
    cols = [torch.ones_like(z), z, z ** 2]
    if sunz is not None:
        c = torch.as_tensor(np.cos(np.radians(np.nan_to_num(np.asarray(sunz, np.float32), nan=180.0))))
        cols += [c, c ** 2, (c / 0.15).clamp(0, 1)]
    return torch.stack(cols, -1)


def pixel_mean(cache: Path, slots: list[str]) -> np.ndarray:
    """Each pixel's feature mean over `slots` -> [H, W, D] float32, cached as pixel_mean.npy."""
    path = cache / "pixel_mean.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    acc = None
    for slot in slots:
        f, _ = load_cached(cache, slot)
        acc = np.asarray(f, np.float32) if acc is None else acc + f
    acc /= len(slots)
    np.save(path, acc)
    print(f"{path}: mean of {len(slots)} slots", flush=True)
    return acc


def residual(x: torch.Tensor, basis: dict, satz, pm, sunz=None) -> torch.Tensor:
    """Features [N, D] minus what the basis' `remove` takes out (satz, sunz [N] deg, pm [N, D])."""
    if basis["remove"] == "satz":
        return x - angle_design(satz) @ basis["B"]
    if basis["remove"] == "satz-sun":
        return x - angle_design(satz, sunz) @ basis["B"]
    if basis["remove"] == "pixel-mean":
        return x - torch.as_tensor(np.asarray(pm, np.float32))
    return x


def fit(args):
    """One basis for every slot: pixels sampled evenly from each, so each frame weighs the same.
    Only pixels within MAX_SATZ are used, so the rim does not set the colour limits. `--remove`
    first takes out the viewing-angle trend or each pixel's daily mean.
    """
    cache = cache_dir(args)
    slots = [s for s in find_slots(Path(args.input_dir), args.date) if (cache / f"{s}.npy").exists()]
    rng = np.random.default_rng(args.seed)
    xs, zs, us, pms = [], [], [], []
    satz = pm = None
    for slot in slots:
        f, mask = load_cached(cache, slot)
        if satz is None:
            satz = satellite_zenith(tif_path(args, slot), mask.shape)
            pm = pixel_mean(cache, slots) if args.remove == "pixel-mean" else None
        rows, cols = np.nonzero(mask & (satz <= MAX_SATZ))
        pick = np.sort(rng.choice(len(rows), min(args.n_per_slot, len(rows)), replace=False))
        r, c = rows[pick], cols[pick]
        xs.append(torch.from_numpy(np.asarray(f[r, c], dtype=np.float32)))
        zs.append(satz[r, c])
        if args.remove == "satz-sun":
            us.append(solar_zenith(tif_path(args, slot), mask.shape)[r, c])
        if pm is not None:
            pms.append(np.asarray(pm[r, c]))
    X, Z = torch.cat(xs), np.concatenate(zs)
    U = np.concatenate(us) if us else None
    basis = {"remove": args.remove, "slots": slots, "n_pixels": len(X)}
    if args.remove in ("satz", "satz-sun"):
        A = angle_design(Z, U)
        # float64: in float32 the solve over ~2M rows is wrong (it removed -1.9 % of the variance)
        basis["B"] = torch.linalg.lstsq(A.double(), X.double()).solution.float()   # [k, D]
    R = residual(X, basis, Z, np.concatenate(pms) if pms else None, U)
    total = (X - X.mean(0)).pow(2).sum()
    if args.remove != "none":
        print(f"{args.remove} removes {1 - (R - R.mean(0)).pow(2).sum() / total:.1%} of the "
              f"feature variance", flush=True)
    mean = R.mean(0)
    _, S, V = torch.pca_lowrank(R - mean, q=3, center=False, niter=8)
    V = V * torch.sign(V[V.abs().argmax(0), torch.arange(3)])   # fixed sign: largest loading > 0
    P = (R - mean) @ V
    basis.update(mean=mean, V=V, lo=torch.quantile(P, 0.01, dim=0),
                 hi=torch.quantile(P, 0.99, dim=0), explained=(S ** 2 / total).tolist())
    out = cache / "bases" / f"{basis_name(args)}.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save(basis, out)
    print(f"{out}: {len(slots)} slots, {len(X):,} pixels, PC1-3 explain "
          + ", ".join(f"{e:.1%}" for e in basis["explained"]) + " of the original variance")


# ---- frames --------------------------------------------------------------------------------
def pca_rgb(f: np.ndarray, mask: np.ndarray, fade: np.ndarray, basis: dict, satz, pm,
            sunz=None) -> np.ndarray:
    """Features [H, W, D] -> residual -> PC1-3 scaled to the basis' colour limits -> (uint8
    [H, W, 3], alpha [H, W]: the rim `fade` on the disk, 0 off it)."""
    H, W, D = f.shape
    x = torch.from_numpy(np.asarray(f, dtype=np.float32).reshape(-1, D))
    r = residual(x, basis, satz.reshape(-1), None if pm is None else np.asarray(pm).reshape(-1, D),
                 None if sunz is None else sunz.reshape(-1))
    p = ((r - basis["mean"]) @ basis["V"]).reshape(H, W, 3)
    rgb = ((p - basis["lo"]) / (basis["hi"] - basis["lo"])).clamp(0, 1).numpy()
    return (np.nan_to_num(rgb) * 255).round().astype(np.uint8), fade * mask


def satellite_rgb(tif: Path, shape: tuple[int, int]) -> np.ndarray:
    """Natural colour (1.6 / 0.8 / 0.6 um) by day, 10.8 um BT (cold = white) by night, blended
    over the terminator, at `shape` -> (uint8 [H, W, 3], alpha [H, W]: 1 on the disk). Fixed
    scales, so frames are comparable.
    """
    with rasterio.open(tif) as src:
        b = src.read(out_shape=(src.count, *shape), resampling=Resampling.average)
    idx = {c: i for i, c in enumerate(CHANNELS)}
    cos_sza = np.cos(np.radians(b[SUNZ]))
    refl = np.stack([b[idx[c]] for c in ("IR_016", "VIS008", "VIS006")], -1) / 100.0
    day = np.clip(refl / np.clip(cos_sza, 0.1, None)[..., None], 0, 1) ** 0.7
    night = np.clip((300.0 - b[idx["IR_108"]]) / 100.0, 0, 1)[..., None].repeat(3, -1)
    w = np.clip(cos_sza / 0.15, 0, 1)[..., None]                       # 1 above ~81 deg sun height
    rgb = np.nan_to_num(w * day + (1 - w) * night)
    alpha = np.isfinite(b[idx["IR_108"]]).astype(np.float32)
    return (rgb * 255).round().astype(np.uint8), alpha


def on_background(rgb: np.ndarray, alpha: np.ndarray, bg) -> Image.Image:
    """Blend onto the background colour before any resize, so the disk edge gets no fringe."""
    a = alpha[..., None]
    return Image.fromarray((rgb * a + np.asarray(bg, np.float32) * (1 - a)).round().astype(np.uint8))


def font(size: int, weight: int, style: str = "neutral") -> ImageFont.FreeTypeFont:
    """League Spartan at `weight` (300 / 400 / 500) with --style asterisk if installed, else
    DejaVu Sans (bold from weight 500)."""
    if style != "asterisk" or not BRAND_FONT.exists():
        name = "DejaVuSans-Bold.ttf" if weight >= 500 else "DejaVuSans.ttf"
        return ImageFont.truetype(str(FONT.with_name(name)), size)
    f = ImageFont.truetype(str(BRAND_FONT), size)
    f.set_variation_by_axes([weight])
    return f


def compose(left, right, slot: str, note: str = "", background: str = "white",
            style: str = "neutral") -> Image.Image:
    """1920 x 1080, sized to stay readable in a phone feed: the CloudWeaver wordmark as title, a
    subtitle, two square panels (each (rgb, alpha)) with a label and a sub-label each (`note`
    under the embeddings), the UTC time in the accent colour, a short caption, and a bar along
    the bottom for the time of day."""
    st = dict(STYLE[background])
    st["accent"] = ACCENT[background] if style == "asterisk" else st["text"]
    frame = Image.new("RGB", (1920, 1080), st["bg"])
    draw = ImageDraw.Draw(frame)
    t = scan_end_time(slot)

    def f(size, weight):
        return font(size, weight, style)
    sat = SATELLITES.get(slot.split("-")[0], slot.split("-")[0])

    mark = Image.open(WORDMARK[background])
    mark = mark.resize((round(mark.width * 96 / mark.height), 96), Image.LANCZOS)
    frame.paste(mark, ((1920 - mark.width) // 2, 18), mark)
    draw.text((960, 124), f"full-disk pixel embeddings · SEVIRI · {t:%Y-%m-%d}",
              font=f(44, 400), fill=st["note"], anchor="ma")

    size, top, xs = 730, 276, (200, 990)
    for (rgb, alpha), x in ((left, xs[0]), (right, xs[1])):
        frame.paste(on_background(rgb, alpha, st["bg"]).resize((size, size), Image.LANCZOS), (x, top))
    for x, head, sub_ in ((xs[0], "SEVIRI image", "natural colour by day, 10.8 µm by night"),
                          (xs[1], "pixel embeddings", note)):
        draw.text((x + size // 2, 196), head, font=f(36, 500), fill=st["text"], anchor="ma")
        draw.text((x + size // 2, 240), sub_, font=f(24, 400), fill=st["note"], anchor="ma")

    draw.text((xs[0], 1016), f"{t:%H:%M} UTC", font=f(44, 500), fill=st["accent"])
    draw.text((xs[1] + size, 1028), f"{sat} · 15-min scans · faded beyond {MAX_SATZ:.0f}° viewing angle",
              font=f(24, 400), fill=st["faint"], anchor="ra")
    day = (t.hour * 60 + t.minute) / 1440
    draw.rectangle((0, 1072, 1919, 1079), fill=tuple((c + b) // 2 for c, b in zip(st["faint"], st["bg"])))
    draw.rectangle((0, 1072, round(1919 * day), 1079), fill=st["accent"])
    return frame


def compose_wide(top, bottom, slot: str, note: str, period: tuple[datetime, datetime],
                 place: str = "", faded: bool = False, background: str = "white",
                 style: str = "neutral") -> Image.Image:
    """1920 x 1080 for a wide crop: two 1300 x 430 panels (each (rgb, alpha)) stacked on the left,
    each labelled in a box in its top-left corner; a 500 px column on the right with the wordmark,
    subtitle, `period`, the date and UTC time in the accent colour, and a bar over `period` with
    one segment per day. The panel size leaves the column wide enough for a 62 px wordmark."""
    st = dict(STYLE[background])
    st["accent"] = ACCENT[background] if style == "asterisk" else st["text"]
    frame = Image.new("RGB", (1920, 1080), st["bg"])
    draw = ImageDraw.Draw(frame)
    t = scan_end_time(slot)
    sat = SATELLITES.get(slot.split("-")[0], slot.split("-")[0])

    def f(size, weight):
        return font(size, weight, style)

    pw, ph, x, ys = 1300, 430, 40, (90, 544)
    for (rgb, alpha), y, head, sub_ in (
            (top, ys[0], "SEVIRI image", "natural colour by day, 10.8 µm by night"),
            (bottom, ys[1], "pixel embeddings", note)):
        frame.paste(on_background(rgb, alpha, st["bg"]).resize((pw, ph), Image.LANCZOS), (x, y))
        w = max(draw.textlength(head, font=f(30, 500)), draw.textlength(sub_, font=f(20, 400)))
        draw.rectangle((x + 12, y + 12, x + 12 + w + 24, y + 12 + 76), fill=st["bg"])
        draw.text((x + 24, y + 20), head, font=f(30, 500), fill=st["text"])
        draw.text((x + 24, y + 58), sub_, font=f(20, 400), fill=st["note"])
    caption = f"{sat} · 15-min scans · full resolution" + (
        f" · faded beyond {MAX_SATZ:.0f}° viewing angle" if faded else "")
    draw.text((x + pw, ys[1] + ph + 14), caption, font=f(22, 400), fill=st["faint"], anchor="ra")

    cx, cw = 1380, 500
    mark = Image.open(WORDMARK[background])
    mark = mark.resize((cw, round(mark.height * cw / mark.width)), Image.LANCZOS)
    frame.paste(mark, (cx, ys[0]), mark)
    start, end = period
    last = end - timedelta(days=1)
    span = (f"{start:%-d}–{last:%-d %b %Y}" if start.month == last.month
            else f"{start:%-d %b}–{last:%-d %b %Y}") if last > start else f"{start:%-d %b %Y}"
    draw.text((cx, 186), "pixel embeddings", font=f(40, 500), fill=st["text"])
    draw.text((cx, 238), f"SEVIRI · {place}" if place else "SEVIRI", font=f(30, 400), fill=st["note"])
    draw.text((cx, 278), span, font=f(30, 400), fill=st["note"])

    draw.text((cx, 560), f"{t:%a %-d %b}", font=f(48, 500), fill=st["text"])
    draw.text((cx, 620), f"{t:%H:%M} UTC", font=f(72, 500), fill=st["accent"])
    days = (end - start).days
    by, bh = 740, 14
    frac = min(max((t.replace(tzinfo=None) - start) / (end - start), 0.0), 1.0)
    draw.rectangle((cx, by, cx + cw, by + bh), fill=tuple((c + b) // 2 for c, b in zip(st["faint"], st["bg"])))
    draw.rectangle((cx, by, cx + round(cw * frac), by + bh), fill=st["accent"])
    for d in range(days):
        x0 = cx + cw * d / days
        if d:
            draw.line((x0, by - 4, x0, by + bh + 4), fill=st["bg"], width=3)
        draw.text((x0 + cw / days / 2, by + bh + 10), f"{start + timedelta(days=d):%a}",
                  font=f(20, 400), fill=st["faint"], anchor="ma")
    return frame


def frames(args):
    cache = cache_dir(args)
    name = basis_name(args)
    basis = torch.load(cache / "bases" / f"{name}.pt")
    out = cache / "frames" / out_name(args)
    out.mkdir(parents=True, exist_ok=True)
    slots = [s for s in basis["slots"] if args.match in s]
    satz = None
    pm = np.load(cache / "pixel_mean.npy") if basis["remove"] == "pixel-mean" else None
    for i, slot in enumerate(slots):
        f, mask = load_cached(cache, slot)
        tif = tif_path(args, slot)
        if satz is None:
            satz = satellite_zenith(tif, mask.shape)
            fade = rim_fade(satz) if args.fade == "rim" else np.ones_like(satz)
        sunz = solar_zenith(tif, mask.shape) if basis["remove"] == "satz-sun" else None
        panels = (satellite_rgb(tif, mask.shape), pca_rgb(f, mask, fade, basis, satz, pm, sunz))
        note = REMOVE_NOTES[basis["remove"]]
        if args.layout == "wide":
            frame = compose_wide(*panels, slot, note, date_range(args.date), args.place,
                                 args.fade == "rim", args.background, args.style)
        else:
            frame = compose(*panels, slot, note, args.background, args.style)
        frame.save(out / f"frame_{i:03d}.png")
        print(f"{out / f'frame_{i:03d}.png'} ({slot})", flush=True)


# ---- video ---------------------------------------------------------------------------------
def video(args):
    """frame_###.png -> H.264 MP4, yuv420p (plays in browsers and on LinkedIn)."""
    cache = cache_dir(args)
    mp4 = cache / f"{out_name(args)}.mp4"
    subprocess.run([args.ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps),
                    "-i", str(cache / "frames" / out_name(args) / "frame_%03d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow",
                    "-movflags", "+faststart", str(mp4)], check=True)
    print(f"wrote {mp4}")


# ---- CLI -----------------------------------------------------------------------------------
def basis_name(args) -> str:
    """--name, else the default for --remove (global, global-nosatz, global-anomaly)."""
    return args.name or REMOVE_NAMES[args.remove]


def out_name(args) -> str:
    """Frames / video name: the basis name, + "-white" on white, + "-asterisk" in that style."""
    return (basis_name(args) + ("-white" if args.background == "white" else "")
            + ("-asterisk" if args.style == "asterisk" else ""))


def cache_dir(args) -> Path:
    d = Path(args.cache) if args.cache else root / "DATA" / "embeddings" / args.date.replace(":", "_")
    d.mkdir(parents=True, exist_ok=True)
    return d


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["embed", "fit", "frames", "video"])
    p.add_argument("--date", required=True,
                   help="UTC day YYYY-MM-DD, or an inclusive range YYYY-MM-DD:YYYY-MM-DD")
    p.add_argument("--input-dir", default=str(root / "DATA" / "full_disk"),
                   help="folder of <slot>/full_disk.tif (fdl_full_disk.py --out-root)")
    p.add_argument("--cache", default=None, help="default: DATA/embeddings/<date>")
    p.add_argument("--match", default="", help="only slots whose id contains this (e.g. 124242)")
    p.add_argument("--remove", choices=list(REMOVE_NAMES), default="none",
                   help="fit: take out the viewing-angle trend or each pixel's daily mean first")
    p.add_argument("--name", default=None,
                   help="basis name (fit / frames / video); default from --remove")
    p.add_argument("--overwrite", action="store_true", help="embed: redo cached slots")
    p.add_argument("--stride", type=int, default=128, help="embed: window stride, px")
    p.add_argument("--scale", type=int, choices=[1, 2], default=2,
                   help="embed: 2 = cache 2x2-averaged features, 1 = full resolution")
    p.add_argument("--batch", type=int, default=64, help="embed: windows per forward pass")
    p.add_argument("--workers", type=int, default=4, help="embed: tif-reading processes")
    p.add_argument("--n-per-slot", type=int, default=20_000, help="fit: pixels sampled per slot")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--layout", choices=["disk", "wide"], default="disk",
                   help="frames: square panels side by side, or wide panels stacked (a crop)")
    p.add_argument("--fade", choices=["rim", "none"], default="rim",
                   help=f"frames: fade the embeddings beyond {MAX_SATZ:.0f}° viewing angle, or not")
    p.add_argument("--place", default="", help="frames, wide layout: region name in the subtitle")
    p.add_argument("--background", choices=list(STYLE), default="white",
                   help="frames / video: white (wordmark_light) or black (wordmark_dark)")
    p.add_argument("--style", choices=["neutral", "asterisk"], default="neutral",
                   help="frames / video: plain, or the Asterisk Labs brand (League Spartan, "
                        "indigo / mint accents)")
    # the system build: a conda env can put its own ffmpeg first on PATH, built without libopenh264
    p.add_argument("--ffmpeg", default="/usr/bin/ffmpeg", help="video: the ffmpeg binary")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    {"embed": embed, "fit": fit, "frames": frames, "video": video}[args.step](args)
