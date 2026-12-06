# Рух областей зі змінними межами: два чисельні експерименти

```
tumor_levelset/
├── geometry.py   початкові області: CircleShapes (круги, є точний розв'язок) і PolygonShapes (контури з фото)
├── solver.py     сітки (вкладені h, h/2, h/4, ...) і задача Коші (Годунов 1-го порядку + TVD RK2, CFL 0.45)
├── analysis.py   контури, компоненти, похибки, самозбіжність, порівняння з найдрібнішою сіткою
├── plots.py      рисунки
├── run.py        запуск; функція speed_field задає швидкість F(x, y)
└── data/         1.jpg і contours_coordinates_corrected.txt
```

## Запуск

```
python run.py circles          # 3 круги, F = V = 1, T = 0.6, сітки N = 51 ... 801
python run.py circles --full   # + N = 1601
python run.py photo            # пухлини з фото, F змінює знак, T = 0.3, h = 0.08 ... 0.01
python run.py photo --full     # + h = 0.005
python run.py photo --field const   # стала швидкість F = V
```

## Що виводиться

| файл | круги | фото |
|---|---|---|
| `errors_vs_exact_t*.txt`, `fig_errors_vs_h.png`, `fig_errors_vs_t.png`, `band_sensitivity.txt` | ✓ | — |
| `self_convergence_t*.txt`, `fig_self_convergence.png` (самозбіжність) | ✓ | ✓ |
| `vs_finest_hogea.txt` (порівняння з найдрібнішою сіткою, q і p) | ✓ | ✓ |
| `fig_motion.png`, `fig_levelset_maps.png`, `*_snapshots_bw.png`, `motion_bw.gif` | ✓ | ✓ |
