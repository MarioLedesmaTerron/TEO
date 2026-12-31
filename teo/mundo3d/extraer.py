"""Medidas de cada objeto: las suyas, las de su vecindad y las de su sitio en el tejido."""
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError, cKDTree
from ..tabla import tramos
from .procesar import a_coordenadas, ejes_tejido


def objetos_desde_secciones(s, dxy, dz):
    """Agrupa las secciones de cada objeto. Volumen = suma de áreas · dxy² · dz."""
    g = s.groupby("objeto")
    n = pd.DataFrame({"x": g.x.mean() * dxy, "y": g.y.mean() * dxy, "z": g.z.mean() * dz, "vol": g.area.sum() * dxy ** 2 * dz,
                      "n_secciones": g.size(), "n_planos": g.z.nunique(), "alto": (g.z.max() - g.z.min() + 1) * dz})
    for c in [c for c in s if c.startswith("senal_")]:
        n["ocupacion_" + c[6:]] = g[c].sum() / g.area.sum()
    for c in [c for c in s if c.startswith("suma_")]:
        n["intensidad_" + c[5:]] = g[c].sum() / g.area.sum()
    # Eje mayor con las elipses enteras, no solo con sus centros: segundo momento del objeto pesado por área.
    r = np.radians(s.angulo)
    a2, b2 = (s.A * dxy) ** 2 / 16, (s.B * dxy) ** 2 / 16
    X, Y, Z = s.x * dxy, s.y * dxy, s.z * dz
    p = s.area / g.area.transform("sum")
    k = s.objeto
    m = {e: (p * v).groupby(k).transform("sum") for e, v in zip("xyz", (X, Y, Z))}
    dx, dy, dzz = X - m["x"], Y - m["y"], Z - m["z"]
    mom = {"xx": dx * dx + a2 * np.cos(r) ** 2 + b2 * np.sin(r) ** 2, "yy": dy * dy + a2 * np.sin(r) ** 2 + b2 * np.cos(r) ** 2,
           "xy": dx * dy + (a2 - b2) * np.sin(r) * np.cos(r), "zz": dzz * dzz + dz ** 2 / 12, "xz": dx * dzz, "yz": dy * dzz}
    M = pd.DataFrame({c: (p * v).groupby(k).sum() for c, v in mom.items()}).loc[n.index]
    C = np.stack([np.stack([M.xx, M.xy, M.xz], -1), np.stack([M.xy, M.yy, M.yz], -1), np.stack([M.xz, M.yz, M.zz], -1)], 1)
    val, vec = np.linalg.eigh(C)
    n[["eje_x", "eje_y", "eje_z"]] = vec[:, :, 2]
    n["elongacion"] = np.sqrt(val[:, 2] / np.maximum(val[:, 0], 1e-9))
    return n.reset_index()


def vecindad(P, fen, k=5):
    """Distancia media a los k vecinos (µm, sin contarse a sí mismo) y fracción de vecinos de cada grupo."""
    d, i = cKDTree(P).query(P, k=k + 1)
    r = {"knn_um": d[:, 1:].mean(axis=1)}
    for f, v in fen.items():
        r["vecinos_" + f] = v[i[:, 1:]].mean(axis=1)
    return r


def capa_externa(rho, theta, phi, sectores=25, capa=0.10):
    """El 10 % más externo de cada sector angular (al menos un objeto por sector)."""
    def sector(v):
        lo, hi = v.min(), v.max()
        return np.clip(np.ceil((v - lo) / max(hi - lo, 1e-12) * sectores).astype(int) - 1, 0, sectores - 1)
    s = sector(theta) * sectores + sector(phi)
    o = np.lexsort((-rho, s))
    n = np.bincount(s, minlength=sectores ** 2)
    puesto = np.empty(len(s), int)
    puesto[o] = np.arange(len(s)) - np.r_[0, np.cumsum(n)[:-1]][s[o]]
    return puesto < np.ceil(n[s] * capa)


def envolvente(P):
    """Casco convexo de los centros de los objetos; None si no hay volumen. Rellena las concavidades: es una cota superior."""
    try:
        return ConvexHull(P) if len(P) >= 4 else None
    except QhullError:
        return None


def profundidad(casco, P, trozo=20000):
    """µm desde la envolvente: 0 en la superficie, positivo hacia dentro."""
    ec = np.unique(np.round(casco.equations, 9), axis=0)
    return np.concatenate([-(P[i:i + trozo] @ ec[:, :3].T + ec[:, 3]).max(axis=1) for i in range(0, len(P), trozo)])


def medir(n, k=5, minimo=20, marcador=None, ejes=None):
    """Añade a la tabla de objetos vecindad, coordenadas y profundidad, instante a instante.

    marcador: grupo que define la superficie biológica; añade es_<marcador>_sup.
    ejes: función muestra -> (centro, ejes) para imponer una orientación; si no, la propia de cada instante.
    """
    n = n.reset_index(drop=True)
    F = {c[3:]: n[c].to_numpy(float) for c in n if c.startswith("es_")}
    P, m = n[["x", "y", "z"]].to_numpy(float), n.muestra.to_numpy()
    R, vale = {}, np.zeros(len(n), bool)
    for s in tramos(n):
        p = P[s]
        casco = envolvente(p) if len(p) >= max(minimo, k + 1) else None
        if casco is None:
            continue
        r = vecindad(p, {f: v[s] for f, v in F.items()}, k)
        c, V = ejes_tejido(p) if ejes is None else (p.mean(axis=0), ejes[m[s.start]])
        r.update(a_coordenadas(p, c, V))
        r["prof_um"] = profundidad(casco, p)
        r["capa"] = capa_externa(r["rho"], r["theta"], r["phi"])
        if marcador:
            pos = F[marcador][s]
            r[f"es_{marcador}_sup"] = np.where(np.isnan(pos), np.nan, (pos == 1) & r["capa"])
        for col, v in r.items():
            if col not in R:
                R[col] = np.full(len(n), np.nan)
            R[col][s] = v
        vale[s] = True
    if not vale.any():
        raise ValueError(f"ningún instante llega a {minimo} objetos")
    R["capa"] = R["capa"] == 1
    return n.assign(**R)[vale].reset_index(drop=True)
