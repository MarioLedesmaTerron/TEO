"""Figuras de time-lapses: aquí sí se une cada muestra consigo misma."""
import numpy as np
from matplotlib.colors import ListedColormap
from ..estilo import asterisco, cerrar, colores, eje_y, leyenda, fraccion, nombre, plt, rejilla, tiempo
from ..mundo3d.visualizar import SECUENCIAL
from .analizar import es_logaritmica


def trayectorias(instantes, medidas, referencia, ruta, unidad="h", relativo=False):
    """Una línea fina por muestra y la mediana de cada condición donde haya al menos tres."""
    col = colores(instantes.condicion, referencia)
    fig, ax = rejilla(len(medidas))
    for a, m in zip(ax, medidas):
        v = m + "_rel" if relativo else m
        for c, color in col.items():
            g = instantes[instantes.condicion == c]
            for _, h in g.groupby("muestra"):
                a.plot(h.t, h[v], color=color, lw=0.6, alpha=0.22)
            med = g.groupby("t")[v].agg(["median", "count"])
            med = med[med["count"] >= min(3, g.muestra.nunique())]
            a.plot(med.index, med["median"], color=color, marker="o", ms=5, mec="white", mew=1)
        if relativo:
            a.axhline(1, color="#666666", lw=1.2, ls=(0, (5, 3)))
        eje_y(a, es_logaritmica(m))
        a.set_title(nombre(m) + (", veces su inicio" if relativo else ""))
        a.set_xlabel(tiempo(unidad))
    leyenda(fig, col, instantes.groupby("condicion").muestra.nunique())
    cerrar(fig, ruta)


def tasas(tabla, medidas, referencia, ruta, comparacion=None, unidad="h"):
    """Un punto por muestra."""
    col = colores(tabla.condicion, referencia)
    medidas = [m for m in medidas if m in tabla]
    fig, ax = rejilla(len(medidas), ancho=2.7)
    for a, m in zip(ax, medidas):
        esc = 100 if es_logaritmica(m) else 1
        for i, (c, color) in enumerate(col.items()):
            y = esc * tabla[tabla.condicion == c][m].dropna()
            a.scatter(i + np.random.default_rng(0).uniform(-0.15, 0.15, len(y)), y, s=20, color=color, alpha=0.55, lw=0)
            a.hlines(y.median(), i - 0.27, i + 0.27, color="#191919", lw=2)
            if comparacion is not None and c != referencia:
                p = comparacion[(comparacion.medida == m) & (comparacion.condicion == c)].p_ajustada
                if len(p) and p.iloc[0] < 0.05:
                    asterisco(a, i)
        a.margins(y=0.12)
        eje_y(a)
        a.axhline(0, color="#666666", lw=1)
        a.set_xticks(range(len(col)), list(col))
        a.set_xlim(-0.6, len(col) - 0.4)
        a.set_title(nombre(m))
        a.set_ylabel(f"{'%' if esc == 100 else 'cambio'} por {unidad or 'instante'}")
    if comparacion is not None and len(comparacion):
        fig.supxlabel("* p ajustada < 0,05 frente a " + referencia, fontsize=8, color="#666666")
    cerrar(fig, ruta)


def quimografo(perfiles, valor, ruta, coord="prof_um", unidad="h"):
    """Profundidad por tiempo: media entre muestras, un panel por condición. Fuera, los instantes con menos de 3 muestras (si la condición las tiene)."""
    hay = perfiles.groupby(["condicion", "t"]).muestra.transform("nunique")
    perfiles = perfiles[hay >= perfiles.groupby("condicion").muestra.transform("nunique").clip(upper=3)]
    conds = sorted(perfiles.condicion.unique())
    fig, ax = plt.subplots(1, len(conds), figsize=(3.4 * len(conds) + 0.8, 3.2), layout="constrained", squeeze=False, sharey=True)
    T = {c: perfiles[perfiles.condicion == c].groupby([coord, "t"])[valor].mean().unstack() for c in conds}
    lo, hi = min(np.nanmin(x) for x in T.values()), max(np.nanmax(x) for x in T.values())
    for a, c in zip(ax[0], conds):
        im = a.pcolormesh(T[c].columns, T[c].index, T[c], cmap=SECUENCIAL, vmin=lo, vmax=hi, shading="nearest")
        a.set_title(c)
        a.set_xlabel(tiempo(unidad))
        a.grid(False)
    ax[0, 0].invert_yaxis()
    ax[0, 0].set_ylabel(nombre(coord))
    fig.colorbar(im, ax=ax, label=fraccion() if valor == "densidad" else nombre(valor))
    cerrar(fig, ruta)


def contornos(cont, muestras, ruta, unidad="h"):
    """El contorno de cada muestra a lo largo del tiempo, de claro a oscuro."""
    fig, ax = rejilla(len(muestras), ancho=3.2, alto=3.2)
    tt = sorted({t for m, t in cont if m in muestras})
    norma, tono = plt.Normalize(tt[0], tt[-1]), ListedColormap(SECUENCIAL(np.linspace(0.25, 1, 256)))
    for a, m in zip(ax, muestras):
        for (k, t), (p, _) in sorted(cont.items()):
            if k == m:
                q = np.vstack([p, p[:1]])
                a.plot(q[:, 0], q[:, 1], color=tono(norma(t)), lw=1.6)
        a.set_aspect("equal")
        a.set_title(m[:40])
    fig.colorbar(plt.cm.ScalarMappable(norma, tono), ax=list(ax), label=tiempo(unidad), shrink=0.7)
    cerrar(fig, ruta)
