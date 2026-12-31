"""De objetos a una fila por muestra e instante. Aquí se decide todo lo que después se compara."""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from ..estadistica import comparar, diferencia
from ..tabla import LLAVE, tramos
from .extraer import envolvente
from .procesar import ejes_tejido

FIJAS = LLAVE + ["condicion", "bloque"]


def desorden(V):
    """0 = todos los objetos alineados; 0,67 = orientaciones al azar."""
    V = V[~np.isnan(V).any(axis=1)]
    if len(V) < 20:
        return np.nan
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    return 1 - np.linalg.eigvalsh(V.T @ V)[-1] / len(V)


def segregacion(tipo, vecinos):
    """Vecinos del mismo tipo menos los esperados por azar con esa composición: 0 = mezclado, > 0 = agrupado.

    tipo y vecinos: matrices objetos x tipos (pertenencia 0/1 y fracción de vecinos de cada tipo).
    """
    n, k = len(tipo), tipo.sum(axis=0)
    return ((tipo * vecinos).sum() - (k * (k - 1) / (n - 1)).sum()) / n if k.min() >= 10 else np.nan


def resumir(n, zonas=None, tipos=None):
    """Una fila por muestra e instante. zonas = {nombre: [prof_min, prof_max]} en µm; tipos = grupos excluyentes."""
    F = {c[3:]: n[c].to_numpy(float) for c in n if c.startswith("es_")}
    P, knn, rho, prof = (n[c].to_numpy(float) for c in (["x", "y", "z"], "knn_um", "rho", "prof_um"))
    vol = n["vol"].to_numpy(float) if "vol" in n else None
    med = {c[4:]: n[c].to_numpy(float) for c in n if c.startswith("med_")}
    eje = n[["eje_x", "eje_y", "eje_z"]].to_numpy(float) if "eje_x" in n else None
    if tipos:
        T, W = n[["es_" + f for f in tipos]].to_numpy(float), n[["vecinos_" + f for f in tipos]].to_numpy(float)
    quien, filas = n[FIJAS], []
    for s in tramos(n):
        p, d, N = P[s], knn[s], s.stop - s.start
        casco, (c0, V) = envolvente(p), ejes_tejido(p)
        lados = np.sort(np.ptp((p - c0) @ V, axis=0))      # con los ejes propios del instante, también en 4D
        r = dict(quien.iloc[s.start])
        r.update(n=N, knn_um=d.mean(), knn_p10_um=np.quantile(d, 0.1), knn_cv=d.std(ddof=1) / d.mean(),
                 vol_tejido_um3=casco.volume, area_um2=casco.area,
                 esfericidad=np.pi ** (1 / 3) * (6 * casco.volume) ** (2 / 3) / casco.area, aspecto=lados[2] / lados[0],
                 densidad=1e3 * N / casco.volume)
        if vol is not None:
            r["vol_objeto_um3"] = np.nanmedian(vol[s])
        r.update({f"media_{k}": np.nanmean(v[s]) for k, v in med.items() if not np.isnan(v[s]).all()})
        medidos = {f: v[s] == 1 for f, v in F.items() if not np.isnan(v[s]).all()}
        for f, pos in medidos.items():
            r[f"n_{f}"], r[f"frac_{f}"] = int(pos.sum()), pos.mean()
            r[f"centralidad_{f}"] = rho[s][pos].mean() / rho[s].mean() if pos.sum() >= 10 else np.nan
            if f.endswith("_sup"):
                h = envolvente(p[pos])
                if h is not None:
                    r[f"vol_{f}_um3"], r[f"area_{f}_um2"] = h.volume, h.area
        if tipos:
            r["segregacion"] = segregacion(T[s], W[s])
        if eje is not None:
            r["desorden"] = desorden(eje[s])
        for z, (a, b) in (zonas or {}).items():
            q = (prof[s] >= a) & (prof[s] < b)
            r[f"{z}: fracción"] = q.mean()
            if q.sum() >= 10:
                r[f"{z}: knn_um"] = d[q].mean()
                r.update({f"{z}: {f}": pos[q].mean() for f, pos in medidos.items()})
        filas.append(r)
    return pd.DataFrame(filas)


def medidas_de(instantes):
    return [c for c in instantes if c not in FIJAS]


def comparar_fijadas(instantes, referencia, medidas=None):
    """Imágenes fijadas: cada edad son muestras distintas, así que se compara dentro de cada edad."""
    return comparar(instantes, medidas or medidas_de(instantes), referencia, por="t")


def tendencia(instantes, medidas, n=1000, semilla=0):
    """Fijadas: cambio por unidad de tiempo de la población, con intervalo del 95 % remuestreando muestras en cada edad.

    No es el crecimiento de ninguna muestra concreta: para eso hace falta un time-lapse.
    """
    rng, filas = np.random.default_rng(semilla), []
    for cond, g in instantes.groupby("condicion"):
        for m in medidas:
            h = g[["t", m]].dropna()
            h = h[h[m] > 0]
            if h.t.nunique() < 3:
                continue
            t, y = h.t.to_numpy(float), np.log(h[m].to_numpy(float))
            idx = np.empty((n, len(h)), int)
            for e in np.unique(t):
                i = np.flatnonzero(t == e)
                idx[:, i] = rng.choice(i, (n, len(i)))
            tc = t - t.mean()                       # remuestrear dentro de cada edad no mueve las edades
            b = (y[idx] @ tc) / (tc @ tc)
            filas.append({"condicion": cond, "medida": m, "n": len(h), "tasa": (y @ tc) / (tc @ tc),
                          "ic_bajo": np.quantile(b, 0.025), "ic_alto": np.quantile(b, 0.975)})
    return pd.DataFrame(filas, columns=["condicion", "medida", "n", "tasa", "ic_bajo", "ic_alto"])


def perfiles(n, valores, coord="prof_um", limites=(0, 60), bins=12, minimo=5):
    """Curva de cada muestra a lo largo de una coordenada. 'densidad' = fracción de sus objetos en cada tramo."""
    b = np.linspace(*limites, bins + 1)
    d = n.assign(tramo=pd.cut(n[coord], b, labels=False, include_lowest=True)).dropna(subset=["tramo"])
    g = d.groupby(FIJAS + ["tramo"], sort=False)
    r = pd.DataFrame({"n": g.size()})
    for v in valores:
        if v != "densidad":
            r[v] = g[v].mean().where(r.n >= minimo)
    r = r.reset_index()
    r["densidad"] = r.n / r.groupby(LLAVE).n.transform("sum")
    r[coord] = ((b[:-1] + b[1:]) / 2)[r.tramo.astype(int)]
    return r.drop(columns="tramo")


def mapas(n, x="u", y="v", limites=((-150, 150), (-150, 150)), bins=30, solo=None, minimo=5):
    """Un mapa por muestra e instante sobre malla fija; cada uno suma 1. solo = grupo que se cuenta."""
    d = n if solo is None else n[n["es_" + solo] == 1]
    info, M = [], []
    for llave, g in d.groupby(FIJAS, sort=False):
        h = np.histogram2d(g[x], g[y], bins=bins, range=limites)[0]
        if h.sum() >= minimo:
            info.append(llave)
            M.append(h / h.sum())
    return pd.DataFrame(info, columns=FIJAS), np.array(M)


def comparar_mapas(info, M, referencia, condicion, suavizado=0.8):
    """Diferencia celda a celda entre condiciones, con p corregida por el máximo. Usar en un solo instante."""
    s = info.condicion.isin([referencia, condicion]).to_numpy()
    i = info[s]
    if i.muestra.duplicated().any():
        raise ValueError("un mapa por muestra: filtra antes un solo instante")
    G = np.array([gaussian_filter(m, suavizado) for m in M[s]])
    d, p, na, nb = diferencia(G.reshape(len(G), -1), (i.condicion == condicion).to_numpy(), i.bloque, n=1999)
    return d.reshape(G.shape[1:]), p.reshape(G.shape[1:]), na, nb
