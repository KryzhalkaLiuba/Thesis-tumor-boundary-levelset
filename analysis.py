"""
Обробка розв'язку: контури, компоненти, похибки, оцінки збіжності.

Позначення (як у дипломі):
  Gamma_h  - чисельна границя (marching squares за нульовим рівнем phi);
  Omega_h  - чисельна область, обмежена Gamma_h;
  Omega*   - точна область (для сталої V - сума Мінковського / формула Гопфа);
  R        - еквівалентний радіус sqrt(|Omega|/pi) для переходу до відносних похибок.

Три групи величин:
  1) errors_vs_exact  - похибки відносно точного розв'язку
        E_1, E_inf  - лише якщо відома точна функція phi* (круги);
        E_Gamma, E_Gamma,max - якщо відома точна область (будь-яка форма при сталій V);
  2) self_convergence - різниці розв'язків на вкладених сітках h і h/2
        (точний розв'язок не потрібен; працює й для змінної швидкості F(x, y));
  3) vs_finest        - порівняння границь з границею на найдрібнішій сітці (Hogea та ін.).
"""
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiLineString
from skimage import measure

BAND_K = np.sqrt(2)          # смуга |phi| <= sqrt(2) h - вузли комірок, які перетинає границя
KEYS_EXACT = ("L1", "Linf", "Eint", "H")
KEYS_SELF = ("L1", "Linf", "Eint", "H")
HEAD = {"L1": "E_1", "Linf": "E_inf", "Eint": "E_Gamma", "H": "E_Gamma,max"}   # як у дипломі


# ====================================================================== геометрія
def contours_xy(phi, grid):
    """Нульовий рівень phi (marching squares) -> список масивів точок (x, y)."""
    return [np.c_[grid.x0 + c[:, 1] * grid.h, grid.y0 + c[:, 0] * grid.h]
            for c in measure.find_contours(phi, 0.0)]


def region_from_contours(cs):
    """Omega_h з контурів; порожнини вирізаються симетричною різницею."""
    g = Polygon()
    for c in cs:
        if len(c) >= 4:
            g = g.symmetric_difference(Polygon(c).buffer(0))
    return g


def rings_of(reg):
    """Усі контури многокутника (зовнішні та контури порожнин)."""
    geoms = [reg] if reg.geom_type == "Polygon" else list(reg.geoms)
    return ([np.asarray(g.exterior.coords) for g in geoms] +
            [np.asarray(i.coords) for g in geoms for i in g.interiors])


def hausdorff(cs_a, cs_b):
    """Відстань Гаусдорфа між двома наборами кривих."""
    la = MultiLineString([c for c in cs_a if len(c) > 1])
    lb = MultiLineString([c for c in cs_b if len(c) > 1])
    pa = shapely.points(np.vstack(cs_a))
    pb = shapely.points(np.vstack(cs_b))
    return max(shapely.distance(pa, lb).max(), shapely.distance(pb, la).max())


def components(phi):
    """Мітки зв'язних компонент {phi < 0} (8-зв'язність) та їх кількість."""
    lab = measure.label(phi < 0, connectivity=2)
    return lab, int(lab.max())


# ====================================================================== 1) похибки відносно точного
REF = "hopf"   # еталон для E_1, E_inf: "hopf" - формула Гопфа, "dist" - знакова відстань до Gamma*


def errors_vs_exact(phi, grid, shapes, t, V, exact_reg=None, band_k=BAND_K):
    """Відносні похибки (поділені на R* = sqrt(|Omega*|/pi)).

    E_1     = середнє |phi - phi*| у смузі |phi*| <= band_k h  / R*
    E_inf   = max     |phi - phi*| у тій самій смузі           / R*
    E_Gamma = |Omega_h (сим. різниця) Omega*| / |Gamma*|        / R*
    E_Gamma,max = dist_H(Gamma_h, Gamma*)                              / R*
    E_1, E_inf повертаються як nan, якщо точна phi* невідома."""
    reg = shapes.exact_region(t, V) if exact_reg is None else exact_reg
    R = np.sqrt(reg.area / np.pi)
    cs = contours_xy(phi, grid)
    out = dict(L1=np.nan, Linf=np.nan)
    ref = shapes.exact_phi(grid.X, grid.Y, t, V)
    if ref is not None:
        band = np.abs(ref) <= band_k * grid.h
        if REF == "dist":
            # еталон - знакова відстань d* до точної границі (для розрахунку з переприсвоєнням).
            # Зовні множини d* = phi* (Гопф), всередині |d*| >= |phi*|, тому вузли смуги
            # |d*| <= band_k h містяться серед вузлів |phi*| <= band_k h.
            ref = ref.copy()
            pts = shapely.points(grid.X[band], grid.Y[band])
            ref[band] = np.sign(ref[band]) * shapely.distance(pts, reg.boundary)
            band = band & (np.abs(ref) <= band_k * grid.h)
        e = np.abs(phi - ref)[band]
        out.update(L1=e.mean() / R, Linf=e.max() / R)
    out["Eint"] = region_from_contours(cs).symmetric_difference(reg).area / reg.boundary.length / R
    out["H"] = hausdorff(cs, rings_of(reg)) / R
    return out


# ====================================================================== 2) самозбіжність
def restrict(phi_fine):
    """Значення дрібної сітки у вузлах удвічі грубішої (вузли збігаються)."""
    return phi_fine[::2, ::2]


def pair_difference(phi_c, grid_c, phi_f, grid_f, band_k=BAND_K):
    """Різниця розв'язків на сітках h (грубій) і h/2 (дрібній), відносна до R_f.

    D_1     = середнє |phi_h - phi_{h/2}| у спільних вузлах смуги |phi_{h/2}| <= band_k h
    D_inf   = max ... у тій самій смузі
    D_Gamma = |Omega_h (сим. різниця) Omega_{h/2}| / |Gamma_{h/2}|
    D_Gamma,max = dist_H(Gamma_h, Gamma_{h/2})
    Якщо e_h = C h^p, то D(h) = e_h - e_{h/2} (з точністю до знаку) ~ C (1 - 2^-p) h^p,
    тобто D спадає з тим самим порядком p, що й похибка."""
    assert np.isclose(grid_f.h * 2, grid_c.h) and phi_f.shape[0] == 2 * phi_c.shape[0] - 1
    pf = restrict(phi_f)
    cs_c, cs_f = contours_xy(phi_c, grid_c), contours_xy(phi_f, grid_f)
    reg_c, reg_f = region_from_contours(cs_c), region_from_contours(cs_f)
    R = np.sqrt(reg_f.area / np.pi)
    d = np.abs(phi_c - pf)[np.abs(pf) <= band_k * grid_c.h]
    return dict(L1=d.mean() / R, Linf=d.max() / R,
                Eint=reg_c.symmetric_difference(reg_f).area / reg_f.boundary.length / R,
                H=hausdorff(cs_c, cs_f) / R)


def self_convergence(grids, sols, band_k=BAND_K):
    """grids, sols - вкладені сітки (від грубої до дрібної) і розв'язки в один момент.
    Повертає (h грубих сіток пар, список словників D, порядки p_k = log2(D_k / D_{k+1}))."""
    hs, rows = [], []
    for k in range(len(grids) - 1):
        hs.append(grids[k].h)
        rows.append(pair_difference(sols[k], grids[k], sols[k + 1], grids[k + 1], band_k))
    return np.array(hs), rows


def vs_finest(grids, sols):
    """Порівняння з найдрібнішою сіткою, як у Hogea, Murray, Sethian (2006), формули (6.2)-(6.3):
        e(h) = d_H(Gamma_h, Gamma_fin)  для кожної сітки, крім найдрібнішої.
    Відмінність від статті: замість зіставлення k-тих точок (у статті одна пухлина) береться
    відстань Гаусдорфа, бо кількість контурів на різних сітках може відрізнятися.
    Повертає (кроки h, відстані e) без нормування."""
    cs_fin = contours_xy(sols[-1], grids[-1])
    e = [hausdorff(contours_xy(s, g), cs_fin) for g, s in zip(grids[:-1], sols[:-1])]
    return np.array([g.h for g in grids[:-1]]), np.array(e)


def ratio_order(q):
    """Порядок p за відношенням q = e(h)/e(h/2), коли еталон - сітка h/4:
    q = (1 - 4^-p)/(2^-p - 4^-p) = 1 + 2^p, тобто p = log2(q - 1)
    (q = 3 - перший порядок, q = 5 - другий)."""
    return np.log2(q - 1) if q > 1 else np.nan


# ====================================================================== порядки
def orders(e, hs):
    """p між сусідніми сітками: ln(E_{k-1}/E_k) / ln(h_{k-1}/h_k); перший - nan."""
    e, hs = np.asarray(e, float), np.asarray(hs, float)
    return np.r_[np.nan, np.log(e[:-1] / e[1:]) / np.log(hs[:-1] / hs[1:])]
