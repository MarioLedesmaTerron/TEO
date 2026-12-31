"""Comprobar las series y ponerlas en un marco común que no gire de un instante a otro."""
import numpy as np
import pandas as pd
from ..mundo3d.procesar import ejes_tejido


def revisar_series(n):
    """Instantes por muestra, huecos y saltos bruscos de recuento (posible fallo de imagen o de segmentación)."""
    c = n.groupby(["muestra", "t"]).size().rename("n").reset_index()
    tiempos, filas = np.sort(c.t.unique()), []
    for m, g in c.groupby("muestra"):
        entre = tiempos[(tiempos >= g.t.min()) & (tiempos <= g.t.max())]
        salto = np.abs(np.diff(np.log(g.n.to_numpy(float))))
        filas.append({"muestra": m, "instantes": len(g), "t_inicio": g.t.min(), "t_fin": g.t.max(),
                      "huecos": len(entre) - len(g), "salto_max": np.exp(salto.max()) if len(salto) else np.nan})
    return pd.DataFrame(filas)


def ejes_iniciales(n, minimo=20):
    """Ejes del primer instante válido de cada muestra. Con los propios de cada instante, el tejido «giraría» solo."""
    ejes = {}
    for m, g in n.groupby("muestra"):
        for _, h in g.groupby("t"):
            if len(h) >= minimo:
                ejes[m] = ejes_tejido(h[["x", "y", "z"]].to_numpy())[1]
                break
    return ejes
