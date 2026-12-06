"""
Початкові області та їхні функції знакової відстані.

Два типи вхідних даних:
  * CircleShapes  - набір кругів (тестова задача з точним розв'язком);
  * PolygonShapes - многокутники, зчитані з файлу контурів пухлин на фото.

Для обох типів:
  * sdf(X, Y)              - початкова умова phi_0 = min_k d_k (формула min_union у теорії);
  * exact_phi, exact_region - точний розв'язок (лише для кругів зі сталою V >= 0, інакше None).
"""
import re
import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

QUAD_SEGS = 256          # точність апроксимації дуг кола многокутником


def _polygons_of(geom):
    """Список многокутників, з яких складається геометрія."""
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [g for part in geom.geoms for g in _polygons_of(part)]


class Shapes:
    """Базовий клас: набір початкових областей Omega_k(0) у фізичних координатах."""

    name = "shapes"
    polygons: list = []

    @property
    def union(self):
        return unary_union(self.polygons)

    @property
    def bounds(self):
        return self.union.bounds                     # (xmin, ymin, xmax, ymax)

    def sdf(self, X, Y, cutoff=np.inf):
        raise NotImplementedError

    def exact_phi(self, X, Y, t, V):
        return None

    def exact_region(self, t, V):
        """Точна область (відома лише для кругів зі сталою швидкістю)."""
        return None


# ====================================================================== круги
class CircleShapes(Shapes):
    name = "circles"

    def __init__(self, centers, radii):
        self.centers = np.asarray(centers, float)
        self.radii = np.asarray(radii, float)
        self.polygons = [Point(c).buffer(r, quad_segs=QUAD_SEGS)
                         for c, r in zip(self.centers, self.radii)]

    def sdf(self, X, Y, cutoff=np.inf):
        d = np.min([np.hypot(X - c[0], Y - c[1]) - r for c, r in zip(self.centers, self.radii)],
                   axis=0)
        return np.minimum(d, cutoff)

    def exact_phi(self, X, Y, t, V):
        """Точний в'язкий розв'язок (формула Гопфа) для V >= 0."""
        if V < 0:
            return None
        return np.min([np.maximum(np.hypot(X - c[0], Y - c[1]) - V * t, 0) - r
                       for c, r in zip(self.centers, self.radii)], axis=0)

    def exact_region(self, t, V):
        """Об'єднання кругів радіусів r_k + V t (кола з r_k + V t <= 0 зникають).
        Для V < 0 це правильно, поки круги не перетинаються (як у тесті)."""
        parts = [Point(c).buffer(r + V * t, quad_segs=QUAD_SEGS)
                 for c, r in zip(self.centers, self.radii) if r + V * t > 0]
        return unary_union(parts) if parts else Polygon()


# ====================================================================== многокутники з фото
class PolygonShapes(Shapes):
    name = "photo"

    def __init__(self, polygons, labels, image_size=None, px_per_unit=1.0):
        self.polygons = polygons
        self.labels = labels
        self.image_size = image_size          # (ширина, висота) у пікселях
        self.px_per_unit = px_per_unit
        for p in self.polygons:
            shapely.prepare(p)

    @classmethod
    def from_contour_file(cls, path, image_size, px_per_unit=100.0, smooth_px=2.0,
                          min_area_px=1500.0, min_compactness=0.25, exclude=()):
        """Зчитує файл вигляду

            Contour 61:
            592, 625
            ...

        де точки - (стовпець, рядок) у пікселях фото. Кожен контур перетворюється на
        многокутник, самоперетини виправляються, дрібні зубці згладжуються (морфологічне
        закриття й відкриття радіуса smooth_px), відкидаються замалі (площа < min_area_px)
        і витягнуті (4 pi A / P^2 < min_compactness) області та контури з номерами exclude.
        Координати переводяться у фізичні: x = u / s, y = (H - v) / s, s = px_per_unit
        (вісь y спрямована вгору)."""
        text = open(path, encoding="utf-8").read()
        blocks = re.split(r"Contour\s+(\d+)\s*:", text)[1:]
        W, H = image_size
        polys, labels, report = [], [], []
        for k in range(0, len(blocks), 2):
            label = int(blocks[k])
            pts = np.array([[float(v) for v in line.split(",")]
                            for line in blocks[k + 1].strip().splitlines() if line.strip()])
            if label in exclude or len(pts) < 4:
                report.append((label, "виключено вручну" if label in exclude else "замало точок"))
                continue
            poly = Polygon(pts)
            try:
                poly = shapely.make_valid(poly, method="structure", keep_collapsed=False)
            except TypeError:                                     # shapely < 2.1
                poly = poly.buffer(0)
            if smooth_px > 0:
                poly = poly.buffer(smooth_px).buffer(-2 * smooth_px).buffer(smooth_px)
            for part in _polygons_of(poly):
                comp = 4 * np.pi * part.area / part.length ** 2
                if part.area < min_area_px:
                    report.append((label, f"замала площа {part.area:.0f} px^2"))
                elif comp < min_compactness:
                    report.append((label, f"витягнута форма (компактність {comp:.2f})"))
                else:
                    xy = np.asarray(part.exterior.coords)
                    holes = [np.asarray(h.coords) for h in part.interiors]
                    tr = lambda a: np.c_[a[:, 0] / px_per_unit, (H - a[:, 1]) / px_per_unit]
                    polys.append(Polygon(tr(xy), [tr(h) for h in holes]))
                    labels.append(label)
        obj = cls(polys, labels, image_size, px_per_unit)
        obj.report = report
        return obj

    @property
    def image_extent(self):
        """Межі фото у фізичних координатах (для imshow)."""
        W, H = self.image_size
        return (0.0, W / self.px_per_unit, 0.0, H / self.px_per_unit)

    def sdf(self, X, Y, cutoff=np.inf):
        """phi_0 = min_k d_k, обрізана зверху рівнем cutoff.

        d_k обчислюється точно (відстань до ламаної границі многокутника) лише у вузлах на
        відстані до cutoff від многокутника; решта вузлів дістає значення cutoff. Обрізання
        min(phi_0, C) не змінює розв'язку поблизу границі: за формулою Гопфа
        min(phi, C) - теж в'язкий розв'язок, тож рівні нижче C (зокрема нульовий) ті самі."""
        phi = np.full(X.shape, float(cutoff) if np.isfinite(cutoff) else np.inf)
        for P in self.polygons:
            x0, y0, x1, y1 = P.bounds
            c = cutoff if np.isfinite(cutoff) else np.inf
            m = (X >= x0 - c) & (X <= x1 + c) & (Y >= y0 - c) & (Y <= y1 + c)
            xs, ys = X[m], Y[m]
            d = shapely.distance(shapely.points(xs, ys), P.boundary)
            d = np.where(shapely.contains_xy(P, xs, ys), -d, d)
            phi[m] = np.minimum(phi[m], d)
        return phi
