"""Рисунки (однаковий стиль для обох експериментів)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.animation import FuncAnimation, PillowWriter

from analysis import contours_xy, components, rings_of, orders

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
C_EXACT = "#eb6834"
PAIR = ["#2a78d6", "#eb6834"]                       # два моменти часу в таблицях
COMP_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6",
               "#00b5c9", "#7a4a2a", "#9bbf2e", "#c42e8c", "#f2e14c", "#1d3b7a",
               "#ffffff", "#6b6b6b", "#ff9e9e"]
BLUE_RAMP = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP_PHI = LinearSegmentedColormap.from_list(
    "phi", ["#104281", "#3987e5", "#f0efec", "#eb6834", "#a8401a"])

TITLE_EXACT = {"L1": r"$E_1=\dfrac{1}{R^*|B_h|}\sum_{B_h}|\varphi-\varphi^*|$",
               "Linf": r"$E_\infty=\dfrac{1}{R^*}\max_{B_h}|\varphi-\varphi^*|$",
               "Eint": r"$E_\Gamma=\dfrac{|\Omega_h\,\triangle\,\Omega^*|}{|\Gamma^*|\,R^*}$",
               "H": r"$E_{\Gamma,\max}=\dfrac{\mathrm{dist}_H(\Gamma_h,\Gamma^*)}{R^*}$"}
TITLE_SELF = {"L1": r"$\widetilde E_1=\dfrac{1}{R\,|B_h|}\sum_{B_h}|\varphi_h-\varphi_{h/2}|$",
              "Linf": r"$\widetilde E_\infty=\dfrac{1}{R}\max_{B_h}|\varphi_h-\varphi_{h/2}|$",
              "Eint": r"$\widetilde E_\Gamma=\dfrac{|\Omega_h\,\triangle\,\Omega_{h/2}|}{|\Gamma_{h/2}|\,R}$",
              "H": r"$\widetilde E_{\Gamma,\max}=\dfrac{\mathrm{dist}_H(\Gamma_h,\Gamma_{h/2})}{R}$"}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "legend.frameon": False, "lines.linewidth": 2,
})


def ramp(n):
    idx = np.linspace(0, len(BLUE_RAMP) - 1, n).round().astype(int)
    return [BLUE_RAMP[i] for i in idx]


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _mark_events(ax, events):
    for t in events:
        ax.axvline(t, color=MUTED, lw=0.8, ls=":")


def _frame(ax, view, image=None, extent=None):
    if image is not None:
        ax.imshow(image, extent=extent, origin="upper", zorder=0)
    ax.set_aspect("equal")
    ax.set_xlim(view[0], view[2]); ax.set_ylim(view[1], view[3])
    ax.set_xlabel("x"); ax.set_ylabel("y")


# ---------------------------------------------------------------------- збіжність
def plot_vs_h(hs, res, titles, path, suptitle, xlabel="крок сітки h"):
    """res: {t: [словники величин для кожного h]}; осі log-log, x обернена."""
    keys = [k for k in titles if any(np.isfinite(r[k]) for rows in res.values() for r in rows)]
    nc = 2 if len(keys) > 2 else len(keys)
    nr = int(np.ceil(len(keys) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(6.3 * nc, 4.9 * nr), squeeze=False)
    hs = np.asarray(hs)
    for ax, k in zip(axs.ravel(), keys):
        top = 0
        for (t, rows), c, m in zip(res.items(), PAIR, "os"):
            e = np.array([r[k] for r in rows])
            top = max(top, np.nanmax(e))
            p = orders(e, hs)[-1]
            ax.loglog(hs, e, marker=m, ms=7, color=c, mec=SURF, mew=1.2,
                      label=f"t = {t:.2f}:  p ≈ {p:.2f}")
        top *= 1.6
        ax.loglog(hs, top * hs / hs[0], color=MUTED, lw=0.8, ls=(0, (6, 3)), label=r"$O(h)$")
        ax.loglog(hs, top * (hs / hs[0]) ** 0.5, color=MUTED, lw=0.8, ls=(0, (1, 2)),
                  label=r"$O(h^{1/2})$")
        ax.set_title(titles[k], loc="left"); ax.set_xlabel(xlabel)
        ax.grid(True, which="both", lw=0.4); ax.invert_xaxis()
        ax.legend(fontsize=8.5, loc="upper right")
    for ax in axs.ravel()[len(keys):]:
        ax.set_visible(False)
    fig.suptitle(suptitle, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, path)


def plot_vs_t(times, curves, labels, titles, path, suptitle, events=(), logy=False):
    """curves: {мітка сітки: [словники величин у моменти times]}."""
    keys = [k for k in titles if any(np.isfinite(e[k]) for c in curves.values() for e in c[1:])]
    nc = 2 if len(keys) > 2 else len(keys)
    nr = int(np.ceil(len(keys) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(6.3 * nc, 4.5 * nr), squeeze=False)
    for ax, k in zip(axs.ravel(), keys):
        for (g, c), col in zip(curves.items(), ramp(len(curves))):
            tt, yy = np.asarray(times), np.array([e[k] for e in c], float)
            if logy:                                  # у момент t = 0 похибки E_1, E_inf нульові
                m = yy > 0; tt, yy = tt[m], yy[m]
            ax.plot(tt, yy, marker="o", ms=3, color=col, label=labels[g])
        _mark_events(ax, events)
        ax.set_xlim(0, times[-1])
        if logy:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        ax.set_xlabel("t"); ax.set_title(titles[k], loc="left")
    axs.ravel()[0].legend(fontsize=9)
    for ax in axs.ravel()[len(keys):]:
        ax.set_visible(False)
    fig.suptitle(suptitle, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, path)


def plot_motion(grid, sols, path, title, view, exact_region=None, image=None, extent=None,
                cuts=None):
    """sols: {t: phi}. Чисельні границі різних моментів; пунктир - точні границі."""
    fig, ax = plt.subplots(figsize=(9, 9 * (view[3] - view[1]) / (view[2] - view[0]) + 0.6))
    _frame(ax, view, image, extent)
    for (t, phi), col in zip(sols.items(), ramp(len(sols))):
        if image is not None:
            col = plt.cm.YlOrRd(0.25 + 0.75 * list(sols).index(t) / max(1, len(sols) - 1))
        _, M = components(phi)
        for i, c in enumerate(contours_xy(phi, grid)):
            ax.plot(c[:, 0], c[:, 1], color=col, lw=1.8,
                    label=f"t = {t:.2f}  ({M} обл.)" if i == 0 else None)
        if exact_region is not None:
            for n, r in enumerate(rings_of(exact_region(t))):
                ax.plot(r[:, 0], r[:, 1], "--", color=INK if image is not None else C_EXACT,
                        lw=0.7, label="точна границя" if (t == list(sols)[0] and n == 0) else None)
    if cuts is not None:                       # лінії розрізу (там F < 0)
        for n, ln in enumerate(cuts[0].geoms):
            xy = np.asarray(ln.coords)
            ax.plot(xy[:, 0], xy[:, 1], color="#2a78d6", lw=2.2, zorder=4,
                    label="лінії розрізу (F < 0)" if n == 0 else None)
    ax.grid(image is None)
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    save(fig, path)


def plot_levelset_maps(grid, sols, path, view, clim, ncols=3):
    """Карти phi з нульовим рівнем у кількох моментах (ncols кадрів у рядку)."""
    n = len(sols)
    nrows = int(np.ceil(n / ncols))
    aspect = (view[3] - view[1]) / (view[2] - view[0])
    w = 4.6
    fig, axs = plt.subplots(nrows, ncols, figsize=(w * ncols + 1.2, (w * aspect + 0.7) * nrows),
                            squeeze=False)
    for ax, (t, phi) in zip(axs.ravel(), sols.items()):
        im = ax.imshow(phi, origin="lower", extent=grid.extent, cmap=CMAP_PHI,
                       vmin=-clim, vmax=clim)
        for c in contours_xy(phi, grid):
            ax.plot(c[:, 0], c[:, 1], color=INK, lw=1)
        _frame(ax, view); ax.grid(False)
        ax.set_title(f"t = {t:.2f}", loc="left")
    for ax in axs.ravel()[n:]:
        ax.set_visible(False)
    fig.colorbar(im, ax=axs.ravel().tolist(), shrink=0.85, label=r"$\varphi$")
    save(fig, path)


def _bw(ax, grid, phi, view):
    """Чорно-біле зображення: {phi < 0} білим на чорному тлі, лише в межах view."""
    ax.set_facecolor("black")
    ax.contourf(grid.x, grid.y, phi, levels=[-1e9, 0], colors=["white"])   # гладкі межі
    ax.set_xlim(view[0], view[2]); ax.set_ylim(view[1], view[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def plot_snapshots_bw(grid, sols, path, view, ncols=None):
    """Чорно-білі знімки області {phi < 0} у кілька моментів (для тексту замість анімації).
    Підписи: (а) t = 0, (б) t = ..., ..."""
    letters = "абвгдежзиклмн"
    n = len(sols)
    aspect = (view[3] - view[1]) / (view[2] - view[0])
    ncols = ncols or (3 if aspect > 0.8 else 2)        # квадратні кадри - по 3 в рядку
    nrows = int(np.ceil(n / ncols))
    w = 5.6 if ncols == 2 else 4.2
    fig, axs = plt.subplots(nrows, ncols, figsize=(w * ncols, (w * aspect + 0.45) * nrows),
                            squeeze=False)
    axs = axs.ravel()
    for k, (ax, (t, phi)) in enumerate(zip(axs, sols.items())):
        _bw(ax, grid, phi, view)
        _, M = components(phi)
        ax.set_xlabel(f"({letters[k]}) t = {t:.3g},  {M} обл.", fontsize=11, color=INK)
    for ax in axs[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    save(fig, path)


def animation(grid, sols, path, view, image=None, extent=None, fps=8, bw=False):
    """Анімація руху. bw=True - чорно-біла (білі області на чорному тлі)."""
    ts = list(sols)
    fig, ax = plt.subplots(figsize=(7, 7 * (view[3] - view[1]) / (view[2] - view[0]) + 0.4))

    def draw(k):
        ax.clear()
        _, M = components(sols[ts[k]])
        if bw:
            _bw(ax, grid, sols[ts[k]], view)
            ax.set_title(f"t = {ts[k]:.3f}:  {M} обл.", loc="left")
            return
        _frame(ax, view, image, extent)
        if image is None:
            ax.contourf(grid.x, grid.y, sols[ts[k]], levels=[-1e9, 0], colors=["#9ec5f4"])
        for c in contours_xy(sols[ts[k]], grid):
            ax.plot(c[:, 0], c[:, 1], color=C_EXACT if image is not None else "#184f95", lw=1.8)
        ax.set_title(f"t = {ts[k]:.3f}:  {M} обл.", loc="left")
        ax.grid(False)

    FuncAnimation(fig, draw, frames=len(ts)).save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def animation_levelset(grid, sols, path, view, clim, fps=8):
    """Кольорова анімація: функція рівня phi (та сама шкала, що й у plot_levelset_maps)
    і нульовий рівень - границя області - чорною лінією."""
    ts = list(sols)
    aspect = (view[3] - view[1]) / (view[2] - view[0])
    fig, ax = plt.subplots(figsize=(7.6, 6.4 * aspect + 0.6))
    im = ax.imshow(sols[ts[0]], origin="lower", extent=grid.extent, cmap=CMAP_PHI,
                   vmin=-clim, vmax=clim)
    _frame(ax, view); ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.85, label=r"$\varphi$")
    lines = []

    def draw(k):
        phi = sols[ts[k]]
        im.set_data(phi)
        for ln in lines:
            ln.remove()
        lines.clear()
        for c in contours_xy(phi, grid):
            lines.extend(ax.plot(c[:, 0], c[:, 1], color=INK, lw=1.2))
        _, M = components(phi)
        ax.set_title(f"t = {ts[k]:.3f}:  {M} обл.", loc="left")
        return [im, *lines]

    FuncAnimation(fig, draw, frames=len(ts)).save(path, writer=PillowWriter(fps=fps), dpi=110)
    plt.close(fig)
