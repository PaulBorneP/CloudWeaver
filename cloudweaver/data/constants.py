"""FDL dataset constants: which GeoTIFF bands are read, and the CloudSat curtain variable."""

# ⚠️ The FDL `geo_patch.tif` band descriptions are wrong (an upstream bug): the pixels are in
# satpy's alphabetical order,
#   tif band  0       1       2       3       4       5       6       7       8       9       10
#   true      IR_016  IR_039  IR_087  IR_097  IR_108  IR_120  IR_134  VIS006  VIS008  WV_062  WV_073
# then 11-14 the angles and 15 the overpass mask. The model channels are: 0 VIS0.6, 1 VIS0.8,
# 2 NIR1.6, 3 IR3.9, 4 IR8.7, 5 IR9.7, 6 IR10.8, 7 IR12.0, 8 IR13.4, 9 WV6.2, 10 WV7.3, 11-14
# angles. Name bands by wavelength (`cloudweaver.plotting.scene.band_index`), never by index.
BAND_MAPPING = [7, 8, 0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15]

# band kind: reflectance ("nr"), brightness temperature ("bt") or an angle in degrees
BAND_TYPES = ["nr"] * 3 + ["bt"] * 8 + ["angle_zen", "angle_azi", "angle_zen", "angle_azi"]

# The curtain variable: `band` of cloudsat_aligned.tif, `norm` (mode, lo, hi) of
# NormalizeCloudSat (log10 clipped to [lo, hi], to [-1, 1]; clear sky -1), `nan_fill` for clear sky.
# 2C-ICE IWC: 125 levels of 240 m, of which NormalizeCloudSat keeps 80 (0 to 19 km).
CS_VARS = {
    "iwc": {
        "band": 4,
        "long_name": "Ice_Water_Content",
        "display_name": "Ice Water Content",
        "unit": "g m⁻³",
        "norm": ("log", 1e-5, 10.0),
        "nan_fill": 0.0,
    },
}
