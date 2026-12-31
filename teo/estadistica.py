"""Comparar muestras, nunca células. Un valor por muestra; el bloque (experimento, tratamiento) se respeta."""
import numpy as np
import pandas as pd


def _preparar(x, a, bloque):
    """Centra por bloque y quita los bloques en los que falta uno de los dos grupos."""
    x, a, bloque = np.asarray(x, float), np.asarray(a, bool), np.asarray(bloque)
    usar, peso = np.zeros(len(a), bool), 0.0
    xc = x.copy()
    for b in np.unique(bloque):
        i = bloque == b
        na, nb = (i & a).sum(), (i & ~a).sum()
        if na and nb:
            usar |= i
            peso += na * nb / (na + nb)
            xc[i] -= x[i].mean(axis=0)
    return xc[usar], a[usar], bloque[usar], peso


def _permutar(a, bloque, n, rng):
    """n reordenaciones de la etiqueta dentro de cada bloque."""
    L = np.empty((n, len(a)), bool)
    for b in np.unique(bloque):
        i = np.flatnonzero(bloque == b)
        L[:, i] = a[i][np.argsort(rng.random((n, len(i))), axis=1)]
    return L


def diferencia(x, a, bloque, n=9999, semilla=0):
    """Diferencia de medias (grupo a menos el resto) dentro de bloque y su p por permutación.

    Con x de forma (muestras, celdas) corrige por el máximo sobre todas las celdas (mapas).
    """
    x = np.asarray(x, float)
    xc, a, bloque, peso = _preparar(x, a, bloque)
    vacio = np.full(x.shape[1:], np.nan)
    if min(a.sum(), (~a).sum()) < 3:
        return vacio, vacio, int(a.sum()), int((~a).sum())
    L = _permutar(a, bloque, n, np.random.default_rng(semilla)).astype(float)
    if x.ndim == 1:
        obs, nulo = a @ xc / peso, L @ xc / peso
        p = (1 + (np.abs(nulo) >= abs(obs) * (1 - 1e-12)).sum()) / (n + 1)
        return obs, p, int(a.sum()), int((~a).sum())
    ds = xc.std(axis=0)
    ds = np.where(ds > 0, ds, np.inf)
    obs = a.astype(float) @ xc / peso
    maximo = (np.abs(L @ xc) / peso / ds).max(axis=1)
    p = (1 + (maximo[:, None] >= (np.abs(obs) / ds)[None] * (1 - 1e-12)).sum(axis=0)) / (n + 1)
    return obs, p, int(a.sum()), int((~a).sum())


def ajustar_bh(p):
    """Benjamini-Hochberg; deja NaN donde no hubo prueba."""
    p = np.asarray(p, float)
    r, ok = np.full(p.shape, np.nan), ~np.isnan(p)
    v = p[ok]
    if len(v):
        o = np.argsort(v)
        q = np.minimum.accumulate((v[o] * len(v) / np.arange(1, len(v) + 1))[::-1])[::-1]
        s = np.empty(len(v)); s[o] = np.minimum(q, 1); r[ok] = s
    return r


def comparar(tabla, medidas, referencia, por=None):
    """Cada condición frente a la referencia, en cada valor de `por` (p. ej. la edad). Una fila por muestra."""
    filas = []
    if referencia is not None and referencia not in set(tabla.condicion):
        raise ValueError(f"la referencia '{referencia}' no es ninguna de las condiciones: {', '.join(sorted(set(tabla.condicion)))}")
    grupos = tabla.groupby(por) if por else [(np.nan, tabla)]
    for t, g in grupos:
        if g.muestra.duplicated().any():
            raise ValueError("hay más de una fila por muestra: no serían réplicas independientes")
        for cond in sorted(set(g.condicion) - {referencia}) if referencia is not None else []:
            for m in medidas:
                h = g[g.condicion.isin([cond, referencia])].dropna(subset=[m])
                if h.condicion.nunique() < 2:
                    continue
                a = (h.condicion == cond).to_numpy()
                d, p, na, nb = diferencia(h[m], a, h.bloque)
                filas.append({"t": t, "medida": m, "condicion": cond, "referencia": referencia, "n": na, "n_ref": nb,
                              "mediana": h[m][a].median(), "mediana_ref": h[m][~a].median(), "diferencia": float(d), "p": float(p)})
    r = pd.DataFrame(filas, columns=["t", "medida", "condicion", "referencia", "n", "n_ref", "mediana", "mediana_ref", "diferencia", "p"])
    r["p_ajustada"] = ajustar_bh(r.p)
    return r
