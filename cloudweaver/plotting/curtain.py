"""Drawing a curtain [levels, along-track]: the panel (`draw_curtain`), its km height axis, its colour bar."""
import numpy as np

from cloudweaver.plotting.style import BOTTOM_KM, LEVEL_M, level_altitudes_km, style


def curtain_axes(ax, *, n_levels, y_ticks=True, ylabel=None, xlabel=None, step_km=5.0,
                 bottom=BOTTOM_KM, aspect="equal"):
    """Annotate an `imshow`-ed curtain: y in km (240 m levels, lowest at `bottom`), x in columns."""
    ax.set_aspect(aspect)
    if y_ticks:
        alt = level_altitudes_km(n_levels, bottom)
        first = np.ceil(alt.min() / step_km) * step_km
        ticks_km = np.arange(first, alt.max() + 1e-9, step_km)
        # row index of an altitude: index 0 is the top level, so rows run downwards.
        rows = (n_levels - 1) - (ticks_km - bottom) / (LEVEL_M / 1000.0)
        ax.set_yticks(rows)
        ax.set_yticklabels([f"{k:g}" for k in ticks_km], fontsize=7)
        if ylabel is not None:
            ax.set_ylabel(ylabel, fontsize=8)
    else:
        ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=7)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=8)
    return ax


def draw_curtain(ax, x, name, *, space="norm", raw_w=None, title=None,
                 height_axis=True, ylabel="km", aspect="equal", vmin=None, vmax=None,
                 cmap=None):
    """Curtain `x` [levels, along-track] of variable `name` (in `space`) on `ax`, cropped to `raw_w`
    -> the image. `vmin` / `vmax` / `cmap` override the variable's scale.
    """
    st = style(name)
    x = x.float().cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)
    if raw_w is not None:
        x = x[:, :int(raw_w)]
    d = st.to_display(x, space) if space != "display" else x
    im = ax.imshow(d, cmap=cmap or st.cmap, vmin=st.vmin if vmin is None else vmin,
                   vmax=st.vmax if vmax is None else vmax, aspect=aspect,
                   interpolation="none")
    curtain_axes(ax, n_levels=x.shape[0], y_ticks=height_axis,
                 ylabel=ylabel if height_axis else None, bottom=BOTTOM_KM,
                 aspect=aspect)
    if title is not None:
        ax.set_title(title, fontsize=9)
    return im


def add_colorbar(fig, mappable, ax, name=None, *, label=None,
                 is_log=None, **kw):
    """A labelled colour bar (10^N ticks for a log variable); `label` / `is_log` override `name`'s."""
    if name is not None:
        st = style(name)
        label = f"{st.label} ({st.unit})" if label is None else label
        is_log = st.is_log if is_log is None else is_log
    cbar = fig.colorbar(mappable, ax=ax, **{"pad": 0.02, "fraction": 0.046, **kw})
    if label is not None:
        cbar.set_label(label, fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    if is_log:
        vmin, vmax = mappable.get_clim()
        decades = list(range(int(np.floor(vmin)), int(np.ceil(vmax)) + 1))
        if len(decades) > 6:
            decades = decades[::max(1, len(decades) // 5)]
        cbar.set_ticks(decades)
        cbar.set_ticklabels([f"$10^{{{d}}}$" for d in decades])
    return cbar
