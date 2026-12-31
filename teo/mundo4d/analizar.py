"""Time-lapses: cada muestra se sigue a sí misma, se reduce a una tasa y se comparan tasas."""
import numpy as np
import pandas as pd
from ..estadistica import comparar


def es_logaritmica(m):
    """Lo que crece multiplicándose (recuentos, volúmenes, áreas) se ajusta en logaritmo."""
    return m == "n" or m.startswith(("n_", "vol_", "area_"))


def tasas(instantes, medidas, min_instantes=4):
    """Pendiente de cada muestra. Logarítmicas: fracción por unidad de tiempo; el resto: unidades por unidad de tiempo."""
    t, Y, filas = instantes.t.to_numpy(float), instantes[medidas].to_numpy(float), []
    for (m, cond, b), i in instantes.groupby(["muestra", "condicion", "bloque"]).indices.items():
        r = {"muestra": m, "condicion": cond, "bloque": b, "instantes": len(i)}
        for v, y in zip(medidas, Y[i].T):
            hay = ~np.isnan(y)
            x, y = t[i][hay], y[hay]
            if len(y) < min_instantes or (es_logaritmica(v) and (y <= 0).any()):
                continue                        # un cero no tiene logaritmo, y quitarlo sesgaría la pendiente
            x = x - x.mean()
            r[v] = (np.log(y) if es_logaritmica(v) else y) @ x / (x @ x)
        filas.append(r)
    return pd.DataFrame(filas)


def comparar_timelapse(tabla_tasas, referencia, medidas):
    """Una tasa por muestra: los instantes no cuentan como réplicas."""
    return comparar(tabla_tasas, [m for m in medidas if m in tabla_tasas], referencia).drop(columns="t")


def deformacion(contornos, instantes):
    """Velocidad del contorno en su normal entre instantes seguidos (µm por unidad de tiempo; > 0 = hacia fuera)."""
    info = instantes.set_index(["muestra", "t"])[["condicion", "bloque"]]
    por_muestra, filas = {}, []
    for (m, t), v in contornos.items():
        por_muestra.setdefault(m, []).append((t, *v))
    for m, s in por_muestra.items():
        s.sort(key=lambda q: q[0])
        for (t0, p0, n0), (t1, p1, _) in zip(s[:-1], s[1:]):
            v = ((p1 - p0) * n0).sum(axis=1) / (t1 - t0)
            cond, b = info.loc[(m, t0)]
            filas.append({"muestra": m, "condicion": cond, "bloque": b, "t": t0, "t_siguiente": t1,
                          "velocidad": v.mean(), "desigualdad": v.std()})
    return pd.DataFrame(filas)
