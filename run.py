"""
Рух областей зі змінними межами методом рівневих множин: два чисельні експерименти.

    python run.py circles [--full]          # 3 круги, F = V = 1, точний розв'язок (Гопф)
    ... [--reinit 0.05]                     # реініціалізація через кожні 0.05 одиниць часу
    python run.py photo   [--full]          # пухлини з фото: ростуть і зливаються, а вздовж
                                            # ліній з data/cuts.txt розрізаються
          [--field cuts|sign|const|split] [--cuts data/cuts.txt] [--speed 1.0] [--T 0.3] [--smooth 6]
          [--contours data/contours_coordinates_corrected.txt] [--image data/1.jpg]

Схема одна для обох випадків:
  1. phi_0 = min_k d_k - ОДНА функція знакової відстані (мінімум лише в початковій умові);
  2. phi_t + F |grad phi| = 0 - ОДНА задача Коші (Годунов 1-го порядку + TVD RK2, CFL 0.45);
  3. границі - marching squares, окремі області - зв'язні компоненти {phi < 0} (8-зв'язність).

Що рахується:
  * круги (стала F = V): відносні похибки E_1, E_inf, E_Gamma, E_Gamma,max відносно точного
    розв'язку, чутливість до ширини смуги;
  * обидві задачі: самозбіжність (різниці розв'язків на сітках h і h/2) і порівняння границь
    з границею на найдрібнішій сітці (відстань Гаусдорфа, q, p = log2(q - 1)).
    Ці оцінки не потребують точного розв'язку, тому працюють і для змінної F(x, y).
Результати - у теці results_<задача>/.
"""
import os
import sys
import time
import argparse
import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from geometry import CircleShapes, PolygonShapes
from solver import Grid, evolve
import analysis as A
import plots as G

CFL = 0.45


# ====================================================================== швидкість
def speed_field(X, Y, V, field, bounds, cuts=None):
    """Нормальна швидкість F у вузлах сітки.

    field = "const": F = V;
    field = "sign":  F = V (x_c - x) / L, де x_c і L - середина і половина ширини прямокутника,
                     що містить початкові області. Ліворуч від x = x_c F > 0 (області ростуть),
                     праворуч F < 0 (області зменшуються), на прямій x = x_c F = 0.
    field = "cuts":  F = V (1 - 4 exp(-(d/w)^2)), d - відстань до найближчої лінії розрізу з файлу
                     data/cuts.txt, w = CUT_WIDTH: далеко від ліній F = V (пухлини ростуть і
                     зливаються), на самих лініях F = -3V, тому пухлини розрізаються вздовж них;
                     крім того, на пухлинах з номерами SHRINK_LABELS F = -V: вони зменшуються
                     і розпадаються на частини у вузьких місцях;
    field = "split": F = V (1 - 4 exp(-((x - x_0)/w_x)^2 - ((y - y_0)/w_y)^8)) - усюди F = V
                     (пухлини ростуть), а у вузькій вертикальній смузі через пухлину в центрі
                     зображення (x_0, y_0) F = -3V; ця пухлина розрізається на дві.
    Сюди можна підставити будь-яку F(x, y)."""
    if field == "const":
        return V
    if field == "cuts":
        lines, shrink = cuts
        pts = shapely.points(X.ravel(), Y.ravel())
        # біля ліній розрізу F -> -3V (d - відстань від вузла до найближчої лінії)
        d = shapely.distance(pts, lines).reshape(X.shape)
        F = V * (1 - 4 * np.exp(-(d / CUT_WIDTH) ** 2))
        if shrink is not None:
            # на пухлинах, що зменшуються, і поблизу них F = -V (S = 1 на них, S -> 0 далі 0.25)
            ds = shapely.distance(pts, shrink).reshape(X.shape)
            S = np.exp(-(np.maximum(ds - 0.1, 0) / 0.15) ** 2)
            F = np.minimum(F, V * (1 - 2 * S))
        return F
    if field == "split":
        x0, y0, wx, wy = SPLIT_CENTER[0], SPLIT_CENTER[1], 0.1, 0.8
        return V * (1 - 4 * np.exp(-((X - x0) / wx) ** 2 - ((Y - y0) / wy) ** 8))
    xmin, _, xmax, _ = bounds
    xc, L = (xmin + xmax) / 2, (xmax - xmin) / 2
    return V * (xc - X) / L


CUT_WIDTH = 0.08                 # напівширина смуги розрізу
PHOTO_REINIT = 0.05              # для фото: реініціалізація через кожні 0.05 (0 - вимкнути)
SHRINK_LABELS = (166, 62)        # пухлини праворуч, що зменшуються (номери контурів у файлі)
SPLIT_CENTER = (5.43, 2.76)      # центр пухлини 123 (у центрі зображення), яку розрізає смуга


def read_cuts(path):
    """Лінії розрізу з файлу: блоки "Cut N:", далі рядки "x, y" (фізичні координати)."""
    import re
    text = open(path, encoding="utf-8").read()
    lines = []
    for b in re.split(r"Cut\s+\d+\s*:", text)[1:]:
        pts = [[float(v) for v in l.split(",")] for l in b.strip().splitlines()
               if l.strip() and not l.startswith("#")]
        lines.append(LineString(pts))
    return MultiLineString(lines)


def max_speed(V, field):
    """Оцінка max|F| для запасу сітки й обрізання phi_0 (з урахуванням запасу поза областями)."""
    return abs(V) * {"const": 1.0, "sign": 1.2, "split": 3.0, "cuts": 3.0}[field]


# ====================================================================== таблиці
def write_table(path, title, hs, rows, keys, letter="E"):
    o = {k: A.orders([r[k] for r in rows], hs) for k in keys}
    head = f"{'h':>9} | " + " | ".join(f"{A.HEAD[k].replace('E', letter, 1):>11} {'p':>5}" for k in keys)
    lines = [title, head]
    for i, r in enumerate(rows):
        lines.append(f"{hs[i]:9.5f} | " + " | ".join(f"{r[k]:11.3e} {o[k][i]:5.2f}" for k in keys))
    txt = "\n".join(lines)
    print(txt + "\n")
    with open(path + ".txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    with open(path + ".csv", "w", encoding="utf-8") as f:
        f.write("h," + ",".join(f"{k},p_{k}" for k in keys) + "\n")
        for i, r in enumerate(rows):
            f.write(f"{hs[i]:.6g}," + ",".join(f"{r[k]:.6e},{o[k][i]:.3f}" for k in keys) + "\n")


def write_vs_finest(path, grids, tab_sols, t_tab):
    """Порівняння з найдрібнішою сіткою (Hogea, Murray, Sethian 2006, формули (6.2)-(6.3)),
    але з відстанню Гаусдорфа: e(h) = dist_H(Gamma_h, Gamma_fin), q = e(h)/e(h/2), p = log2(q - 1)."""
    hs = [g.h for g in grids]
    lines = ["Порівняння з найдрібнішою сіткою:",
             f"e(h) = dist_H(Gamma_h, Gamma_fin), найдрібніша сітка h_fin = {hs[-1]:.4g};",
             "q = e(h)/e(h/2);  p = log2(q - 1) за трьома найдрібнішими сітками (q = 3 -> p = 1)", ""]
    lines.append(f"{'t':>7} | " + " | ".join(f"{'e(' + format(h, '.4g') + ')':>12}" for h in hs[:-1])
                 + " | " + " | ".join(f"{'q(' + format(h, '.4g') + ')':>9}" for h in hs[:-2])
                 + f" | {'p':>5}")
    for t in t_tab:
        _, e = A.vs_finest(grids, [s[t] for s in tab_sols])
        q = e[:-1] / e[1:]
        lines.append(f"{t:7.3f} | " + " | ".join(f"{v:12.4e}" for v in e) + " | "
                     + " | ".join(f"{v:9.3f}" for v in q) + f" | {A.ratio_order(q[-1]):5.2f}")
    txt = "\n".join(lines)
    print(txt + "\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt + "\n")


# ====================================================================== експеримент
def run(shapes, grids, V, field, T, t_tab, out, view, exact, image=None, extent=None, cuts=None,
        reinit=None,
        display=-2):
    """exact = True - є точний розв'язок (круги, стала V): рахуються ще й похибки відносно нього."""
    os.makedirs(out, exist_ok=True)
    hs = np.array([g.h for g in grids])
    labels = {k: f"h = {g.h:.4g}" for k, g in enumerate(grids)}
    cutoff = max_speed(V, field) * T + 4 * hs.max()          # phi_0 обрізається на рівні C

    t_err = sorted(set(np.round(np.linspace(0, T, 21), 10)) | set(t_tab)) if exact else []
    motion_t = list(np.round(np.linspace(0, T, 5), 10))
    snap_t = list(np.round(np.linspace(0, T, 6), 10))                   # знімки в тексті
    gif_t = list(np.round(np.linspace(0, T, 31), 10))
    times = sorted(set(t_tab) | set(t_err) | set(motion_t) | set(snap_t) | set(gif_t))
    ex_cache = {}

    def exact_reg(t):
        if t not in ex_cache:
            ex_cache[t] = shapes.exact_region(t, V)
        return ex_cache[t]

    err_t, tab_sols, disp_sols = {}, [], {}
    for k, g in enumerate(grids):
        t0 = time.time()
        phi0 = shapes.sdf(g.X, g.Y, cutoff)
        F = speed_field(g.X, g.Y, V, field, shapes.bounds, cuts)
        err_t[k] = {}

        def on_time(t, phi):
            if exact and (t in t_err or t in t_tab):
                err_t[k][t] = A.errors_vs_exact(phi, g, shapes, t, V, exact_reg(t))

        is_disp = k == len(grids) + display
        keep = set(t_tab) | (set(times) if is_disp else set())
        sols = evolve(g, phi0, F, times if (exact or is_disp) else sorted(t_tab), CFL,
                      keep=keep, on_time=on_time, reinit_every=reinit)
        tab_sols.append({t: sols[t] for t in t_tab})
        if is_disp:
            disp_sols = sols
        n_end = A.components(sols[T])[1]
        print(f"  {g}: {time.time() - t0:6.1f} с, областей у t = {T}: {n_end}")

    # ---------------- похибки відносно точного розв'язку (лише круги)
    if exact:
        for t in t_tab:
            write_table(os.path.join(out, f"errors_vs_exact_t{t:.2f}"),
                        f"Відносні похибки відносно точного розв'язку, t = {t:.3f}",
                        hs, [err_t[k][t] for k in range(len(grids))], A.KEYS_EXACT)
        lines = [f"Порядок p (сітки h = {hs[-2]:.4g} і {hs[-1]:.4g}, t = {T}) "
                 "залежно від ширини смуги |phi*| <= k h"]
        for kb in (1.0, np.sqrt(2), 2.0, 3.0, 6.0):
            r2 = [A.errors_vs_exact(tab_sols[i][T], grids[i], shapes, T, V, exact_reg(T), band_k=kb)
                  for i in (-2, -1)]
            pl = [np.log(r2[0][q] / r2[1][q]) / np.log(hs[-2] / hs[-1]) for q in ("L1", "Linf")]
            lines.append(f"  k = {kb:4.2f}:  E_1 = {r2[1]['L1']:.3e} (p = {pl[0]:.2f}),  "
                         f"E_inf = {r2[1]['Linf']:.3e} (p = {pl[1]:.2f})")
        txt = "\n".join(lines)
        print(txt + "\n")
        with open(os.path.join(out, "band_sensitivity.txt"), "w", encoding="utf-8") as f:
            f.write(txt + "\n")

    # ---------------- самозбіжність і порівняння з найдрібнішою сіткою (обидві задачі)
    res_self = {}
    for t in t_tab:
        hc, rows = A.self_convergence(grids, [s[t] for s in tab_sols])
        res_self[t] = rows
        write_table(os.path.join(out, f"self_convergence_t{t:.2f}"),
                    f"Самозбіжність: різниці розв'язків на сітках h і h/2, t = {t:.3f} "
                    f"(h - крок грубішої сітки пари; p = log2(D_h / D_h/2))",
                    hc, rows, A.KEYS_SELF, letter="D")
    write_vs_finest(os.path.join(out, "vs_finest_hogea.txt"), grids, tab_sols, t_tab)

    # ---------------- рисунки
    G.plot_vs_h(hs[:-1], res_self, G.TITLE_SELF, os.path.join(out, "fig_self_convergence.png"),
                "Залежність похибок від кроку сітки",
                xlabel="крок грубішої сітки пари h")
    if exact:
        res = {t: [err_t[k][t] for k in range(len(grids))] for t in t_tab}
        titles_exact = ({k: v.replace(r"\varphi^*", "d^*") for k, v in G.TITLE_EXACT.items()}
                        if A.REF == "dist" else G.TITLE_EXACT)
        G.plot_vs_h(hs, res, titles_exact, os.path.join(out, "fig_errors_vs_h.png"),
                    "Залежність похибок від кроку сітки")
        G.plot_vs_t(t_err, {k: [err_t[k][t] for t in t_err] for k in range(1, len(grids))},
                    labels, titles_exact, os.path.join(out, "fig_errors_vs_t.png"),
                    "Залежність похибок від часу")

    gd = grids[display]
    speed_txt = {"const": f"V = {V:g}", "sign": "F змінює знак", "split": "смуга з F < 0",
                 "cuts": "розрізи вздовж ліній"}[field]
    G.plot_motion(gd, {t: disp_sols[t] for t in snap_t}, os.path.join(out, "fig_motion.png"),
                  f"Рух границь (h = {gd.h:.4g}, {speed_txt})", view,
                  exact_reg if exact else None, image, extent)
    G.plot_levelset_maps(gd, {t: disp_sols[t] for t in snap_t},
                         os.path.join(out, "fig_levelset_maps.png"), view, cutoff)
    G.plot_snapshots_bw(gd, {t: disp_sols[t] for t in snap_t},
                        os.path.join(out, f"{shapes.name}_snapshots_bw.png"), view)
    G.animation(gd, {t: disp_sols[t] for t in gif_t}, os.path.join(out, "motion_bw.gif"),
                view, bw=True)
    G.animation_levelset(gd, {t: disp_sols[t] for t in gif_t},
                         os.path.join(out, "motion_levelset.gif"), view, cutoff)
    print(f"\nУсе збережено в {out}")


# ====================================================================== вхідні дані
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=["circles", "circles_line", "photo"])
    ap.add_argument("--full", action="store_true", help="ще одна, найдрібніша сітка")
    ap.add_argument("--speed", type=float, default=1.0, help="масштаб швидкості V")
    ap.add_argument("--field", choices=["const", "sign", "split", "cuts"], default=None,
                    help="const - F = V; sign - F змінює знак; split - смуга з F < 0 розрізає одну пухлину "
                         "; cuts - розрізи вздовж ліній з --cuts (за замовчуванням: круги const, фото cuts)")
    ap.add_argument("--cuts", default=os.path.join(HERE, "data", "cuts.txt"),
                    help="файл з лініями розрізу для --field cuts")
    ap.add_argument("--T", type=float, default=None, help="кінцевий час")
    ap.add_argument("--reinit", type=float, default=None,
                    help="реініціалізація через кожні REINIT одиниць часу; 0 - без неї "
                         "(за замовчуванням: фото 0.05, круги без реініціалізації)")
    ap.add_argument("--contours", default=os.path.join(HERE, "data", "contours_coordinates_corrected.txt"))
    ap.add_argument("--image", default=os.path.join(HERE, "data", "1.jpg"))
    ap.add_argument("--px-per-unit", type=float, default=100.0, help="пікселів на одиницю довжини")
    ap.add_argument("--smooth", type=float, default=6.0,
                    help="радіус згладжування контурів у пікселях (0 - без згладжування)")
    ap.add_argument("--exclude", type=int, nargs="*", default=[257],
                    help="номери контурів, які не є пухлинами (257 - кут фото)")
    ap.add_argument("--ref", choices=["hopf", "dist"], default=None,
                    help="еталон для E_1, E_inf: формула Гопфа або знакова відстань до точної границі "
                         "(за замовчуванням dist з --reinit, інакше hopf)")
    a = ap.parse_args()
    V = a.speed
    A.REF = a.ref or ("dist" if a.reinit else "hopf")
    suf = ("_reinit" if a.reinit else "") + ("_dist" if A.REF == "dist" else "")

    if a.case == "circles":
        field = a.field or "const"
        shapes = CircleShapes([[-0.6, 0.0], [0.6, 0.0], [0.0, 1.3]], [0.35, 0.35, 0.20])
        T = a.T or 0.6                     # верхнє коло зливається з нижніми при t = 0.441
        Ns = [51, 101, 201, 401, 801] + ([1601] if a.full else [])
        grids = [Grid.square(-2.5, 2.5, N) for N in Ns]
        run(shapes, grids, V, field, T, [0.2, T],
            os.path.join(HERE, "results_circles" + ("" if field == "const" else "_" + field)
                         + suf),
            view=(-1.8, -1.3, 1.8, 2.4), exact=(field == "const"), reinit=a.reinit or None)
    elif a.case == "circles_line":
        # три круги з центрами на одній (похилій) прямій: об'єднання кругів з центрами на прямій
        # не має порожнин, тому при злитті порожнина не утворюється
        field = a.field or "const"
        th = np.deg2rad(20.0)
        e = np.array([np.cos(th), np.sin(th)])
        centers = [list(s * e) for s in (-1.0, 0.05, 1.15)]
        shapes = CircleShapes(centers, [0.35, 0.45, 0.30])
        shapes.name = "circles_line"
        T = a.T or 0.4                     # злиття: t12 = 0.125, t23 = 0.175
        Ns = [51, 101, 201, 401, 801] + ([1601] if a.full else [])
        grids = [Grid.square(-2.5, 2.5, N) for N in Ns]
        run(shapes, grids, V, field, T, [0.15, T],
            os.path.join(HERE, "results_circles_line" + suf),
            view=(-1.9, -1.3, 1.9, 1.3), exact=(field == "const"), reinit=a.reinit or None)
    else:
        field = a.field or "cuts"
        from matplotlib.image import imread
        img = imread(a.image)
        H, W = img.shape[:2]
        shapes = PolygonShapes.from_contour_file(a.contours, (W, H), a.px_per_unit,
                                                 smooth_px=a.smooth, exclude=tuple(a.exclude))
        print(f"Зчитано {len(shapes.polygons)} областей: {shapes.labels}")
        cuts = None
        if field == "cuts":
            from shapely.ops import unary_union
            sh = [p for p, l in zip(shapes.polygons, shapes.labels) if l in SHRINK_LABELS]
            cuts = (read_cuts(a.cuts), unary_union(sh) if sh else None)
        T = a.T or 0.3
        reinit = PHOTO_REINIT if a.reinit is None else a.reinit     # 0 - без реініціалізації
        h_list = [0.08, 0.04, 0.02, 0.01] + ([0.005] if a.full else [])
        margin = max_speed(V, field) * T + 0.3
        grids = Grid.nested(shapes.bounds, margin, h_list)
        run(shapes, grids, V, field, T, [round(T / 3, 10), T],
            os.path.join(HERE, "results_photo" + ("" if field == "cuts" else "_" + field)
                         + ("" if reinit == PHOTO_REINIT else
                            ("_noreinit" if not reinit else f"_reinit{reinit:g}"))),
            view=(0.0, 0.0, *shapes.image_extent[1::2]), exact=False,
            image=img, extent=shapes.image_extent, cuts=cuts, reinit=reinit or None)


if __name__ == "__main__":
    main()