"""
Розв'язування задачі Коші phi_t + F |grad phi| = 0 на прямокутній сітці
(схема Годунова 1-го порядку + TVD RK2 з бібліотеки LevelSetPy).

Масиви numpy у цьому модулі й далі мають індексацію [j, i] (рядки = y, стовпці = x),
як у зображеннях. LevelSetPy працює з індексацією [i, j], тому на межі транспонуємо.
"""
import os
import logging
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)       # docstring-и бібліотеки
warnings.filterwarnings("ignore", category=DeprecationWarning)
# os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")         # лише якщо з'явиться OMP Error #15

import numpy as np
import torch
from levelsetpy.grids import createGrid
from levelsetpy.utilities import Bundle, DTYPE
from levelsetpy.spatialderivative import upwindFirstFirst
from levelsetpy.explicitintegration.integration import odeCFL2, odeCFLset
from levelsetpy.explicitintegration.term import termNormal

logging.getLogger("levelsetpy").setLevel(logging.ERROR)
torch.set_num_threads(max(1, os.cpu_count() or 1))


class Grid:
    """Рівномірна сітка x_i = x0 + i h, y_j = y0 + j h, i = 0..Nx-1, j = 0..Ny-1."""

    def __init__(self, x0, y0, h, Nx, Ny):
        self.x0, self.y0, self.h, self.Nx, self.Ny = x0, y0, h, Nx, Ny
        self.x = x0 + h * np.arange(Nx)
        self.y = y0 + h * np.arange(Ny)
        self.X, self.Y = np.meshgrid(self.x, self.y)        # [j, i]
        self._lsp = None

    @classmethod
    def nested(cls, bounds, margin, h_list):
        """Вкладені сітки з кроками h_list (кожен наступний удвічі менший) на одному
        прямокутнику, що містить bounds з запасом margin. Вузли грубої сітки збігаються
        з кожним другим вузлом дрібнішої - це потрібно для оцінки самозбіжності."""
        h0 = max(h_list)
        xmin, ymin, xmax, ymax = bounds
        x0 = np.floor((xmin - margin) / h0) * h0
        y0 = np.floor((ymin - margin) / h0) * h0
        nx = int(np.ceil((xmax + margin - x0) / h0))
        ny = int(np.ceil((ymax + margin - y0) / h0))
        grids = []
        for h in h_list:
            k = int(round(h0 / h))
            grids.append(cls(x0, y0, h0 / k, nx * k + 1, ny * k + 1))
        return grids

    @classmethod
    def square(cls, a, b, N):
        """Квадрат [a, b]^2 з N вузлами вздовж кожної осі."""
        h = (b - a) / (N - 1)
        return cls(a, a, h, N, N)

    @property
    def extent(self):
        return (self.x[0], self.x[-1], self.y[0], self.y[-1])

    @property
    def lsp(self):
        """Сітка LevelSetPy (створюється при першому зверненні)."""
        if self._lsp is None:
            lo = np.array([[self.x[0]], [self.y[0]]])
            hi = np.array([[self.x[-1]], [self.y[-1]]])
            N = np.array([[self.Nx], [self.Ny]], dtype=np.int64)
            g = createGrid(lo, hi, N, process=True)
            g.xs = [torch.as_tensor(v, dtype=DTYPE) for v in g.xs]
            self._lsp = g
        return self._lsp

    def __repr__(self):
        return f"Grid(h={self.h:.5g}, {self.Nx}x{self.Ny})"


# ====================================================================== реініціалізація
def _godunov_norm(psi, h, sgn):
    """|grad psi| за схемою Годунова (формули godunov / godunov_minus у теорії):
    у вузлах з sgn > 0 - варіант для додатної швидкості, з sgn < 0 - для від'ємної."""
    q = np.pad(psi, 1, mode="edge")
    a = (psi - q[1:-1, :-2]) / h                    # D_x^-
    b = (q[1:-1, 2:] - psi) / h                     # D_x^+
    c = (psi - q[:-2, 1:-1]) / h                    # D_y^-
    d = (q[2:, 1:-1] - psi) / h                     # D_y^+
    gp = np.sqrt(np.maximum(np.maximum(a, 0) ** 2, np.minimum(b, 0) ** 2)
                 + np.maximum(np.maximum(c, 0) ** 2, np.minimum(d, 0) ** 2))
    gm = np.sqrt(np.maximum(np.minimum(a, 0) ** 2, np.maximum(b, 0) ** 2)
                 + np.maximum(np.minimum(c, 0) ** 2, np.maximum(d, 0) ** 2))
    return np.where(sgn > 0, gp, gm)


def reinitialize(phi, h, iters=30, cfl=0.45, eps=None):
    """Переприсвоєння функції рівня (рівняння reinitialization у теорії):

        psi_tau + S_eps(phi_hat) (|grad psi| - 1) = 0,  psi(., 0) = phi_hat,
        S_eps(phi_hat) = phi_hat / sqrt(phi_hat^2 + eps^2),  eps = h
        (Sussman, Smereka, Osher, 1994).

    |grad psi| - схема Годунова з тими самими односторонніми різницями, що й для основного
    рівняння (вибір варіанта за знаком S_eps); інтегрування за tau - метод Хойна (RK2),
    крок d tau = cfl h / sqrt(2) (умова CFL при |S_eps| <= 1).
    У вузлах, сусідніх з границею (знак phi_hat змінюється між вузлом і сусідом), права частина
    замінюється поправкою Russo, Smereka (2000): -(sign(phi_hat) |psi| - D) / h, де
    D = phi_hat / |grad phi_hat| - відстань до границі, оцінена за phi_hat; це утримує границю
    на місці. За iters кроків функцією відстані стає смуга шириною близько iters * d tau."""
    eps = h if eps is None else eps
    phi0 = phi.copy()
    S = phi0 / np.sqrt(phi0 ** 2 + eps ** 2)
    sg = np.sign(phi0)
    p = np.pad(phi0, 1, mode="edge")
    c = p[1:-1, 1:-1]
    l, r, d, u = p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1]
    near = (c * l < 0) | (c * r < 0) | (c * d < 0) | (c * u < 0)
    grad = np.maximum.reduce([np.hypot((r - l) / 2, (u - d) / 2), np.abs(r - c), np.abs(c - l),
                              np.abs(u - c), np.abs(c - d), np.full_like(c, 1e-12)])
    D = h * phi0 / grad                              # відстань до границі за phi_hat

    def rhs(psi):
        far = -S * (_godunov_norm(psi, h, S) - 1)
        return np.where(near, -(sg * np.abs(psi) - D) / h, far)

    dtau = cfl * h / np.sqrt(2)
    psi = phi0
    for _ in range(iters):                            # метод Хойна (RK2)
        k1 = rhs(psi)
        k2 = rhs(psi + dtau * k1)
        psi = psi + dtau / 2 * (k1 + k2)
    return psi


def evolve(grid, phi0, speed, times, cfl=0.45, keep=None, on_time=None, reinit_every=None,
           reinit_iters=30):
    """Одна задача Коші phi_t + F |grad phi| = 0, phi(r, 0) = phi0.

    phi0    - масив [j, i];
    speed   - стала (будь-якого знаку) або масив [j, i] значень F у вузлах;
    times   - зростаючий список моментів виведення;
    keep    - які з цих моментів зберегти (за замовчуванням усі);
    on_time - функція on_time(t, phi), що викликається в кожен момент виведення
              (щоб рахувати величини, не зберігаючи всіх розв'язків у пам'яті);
    reinit_every - якщо задано, через кожні reinit_every одиниць часу виконується
              реініціалізація (функція reinitialize).
    Повертає словник {t: phi [j, i]} для збережених моментів."""
    g = grid.lsp
    if np.ndim(speed) > 0:
        speed = torch.as_tensor(np.asarray(speed).T.copy(), dtype=DTYPE)
    sd = Bundle(dict(grid=g, derivFunc=upwindFirstFirst, speed=speed))
    opts = odeCFLset(Bundle(dict(factorCFL=cfl, stats="off")))
    y = torch.as_tensor(phi0.T.copy(), dtype=DTYPE).flatten()
    keep = set(times) if keep is None else set(keep)
    times = set(times)
    re_t = set()
    if reinit_every:                       # моменти реініціалізації - однакові на всіх сітках
        re_t = set(np.round(np.arange(reinit_every, max(times), reinit_every), 10))
    t, out = 0.0, {}
    for ts in sorted(times | re_t):
        if ts > t:
            t, y, sd = odeCFL2(termNormal, [t, ts], y, opts, sd)
            t = float(t)
        if ts in times:                    # спершу виведення, потім (за потреби) реініціалізація
            phi = y.reshape(g.shape).detach().cpu().numpy().T
            if on_time is not None:
                on_time(ts, phi)
            if ts in keep:
                out[ts] = phi.copy()
        if ts in re_t:
            phi = reinitialize(y.reshape(g.shape).detach().cpu().numpy().T, grid.h, reinit_iters)
            y = torch.as_tensor(phi.T.copy(), dtype=DTYPE).flatten()
    return out
