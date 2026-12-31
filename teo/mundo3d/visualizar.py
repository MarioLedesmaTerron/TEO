"""Figuras de imágenes fijadas: puntos = muestras, línea = mediana."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
from ..estilo import asterisco, cerrar, colores, eje_y, leyenda, fraccion, nombre, plt, rejilla, tiempo

DIVERGENTE = LinearSegmentedColormap.from_list("d", ["#257de0", "#f0f0f0", "#f47230"])
SECUENCIAL = LinearSegmentedColormap.from_list("s", ["#ffffff", "#9cc4f2", "#257de0", "#0b3a75"])


def por_tiempo(instantes, medidas, referencia, ruta, comparacion=None, unidad=""):
    """Cada tiempo son muestras distintas: por eso los puntos no se unen, solo las medianas."""
    col = colores(instantes.condicion, referencia)
    fig, ax = rejilla(len(medidas))
    edades, paso = np.sort(instantes.t.unique()), 0.72 / len(col)
    for a, m in zip(ax, medidas):
        for i, (c, color) in enumerate(col.items()):
            g = instantes[instantes.condicion == c].dropna(subset=[m])
            pos = np.searchsorted(edades, g.t) + (i - (len(col) - 1) / 2) * paso
            a.scatter(pos + np.random.default_rng(0).uniform(-0.06, 0.06, len(g)), g[m], s=13, color=color, alpha=0.45, lw=0)
            med = g.groupby("t")[m].median()
            a.plot(np.searchsorted(edades, med.index) + (i - (len(col) - 1) / 2) * paso, med, color=color, marker="o", ms=6, mec="white", mew=1.2)
        if comparacion is not None and len(comparacion):
            s = comparacion[(comparacion.medida == m) & (comparacion.p_ajustada < 0.05)]
            for t, c in zip(s.t, s.condicion):          # encima de la condición que difiere de la referencia
                asterisco(a, np.searchsorted(edades, t) + (list(col).index(c) - (len(col) - 1) / 2) * paso)
        a.margins(y=0.1)
        eje_y(a)
        a.set_title(nombre(m))
        a.set_xticks(range(len(edades)), [f"{e:g}" for e in edades])
        a.set_xlabel(tiempo(unidad))
    leyenda(fig, col, instantes.groupby("condicion").muestra.nunique())
    if comparacion is not None and len(comparacion):
        fig.supxlabel("* p ajustada < 0,05 frente a " + referencia + " (permutación entre muestras)", fontsize=8, color="#666666")
    cerrar(fig, ruta)


def perfil(perfiles, valores, referencia, ruta, coord="prof_um", unidad=""):
    """Media ± error estándar entre muestras, un panel por tiempo."""
    col = colores(perfiles.condicion, referencia)
    edades = np.sort(perfiles.t.unique())
    fig, ax = plt.subplots(len(valores), len(edades), figsize=(2.5 * len(edades) + 0.6, 2.4 * len(valores) + 0.4), layout="constrained", squeeze=False, sharex=True, sharey="row")
    for i, v in enumerate(valores):
        for j, t in enumerate(edades):
            a = ax[i, j]
            for c, color in col.items():
                g = perfiles[(perfiles.t == t) & (perfiles.condicion == c)].groupby(coord)[v].agg(["mean", "sem", "count"])
                g = g[g["count"] >= min(3, g["count"].max())] if len(g) else g
                a.plot(g.index, g["mean"], color=color)
                a.fill_between(g.index, g["mean"] - g["sem"], g["mean"] + g["sem"], color=color, alpha=0.15, lw=0)
            if i == 0:
                a.set_title(f"{t:g} {unidad}")
            if i == len(valores) - 1:
                a.set_xlabel(nombre(coord))
        ax[i, 0].set_ylabel(fraccion() if v == "densidad" else nombre(v))
    leyenda(fig, col)
    cerrar(fig, ruta)


def mapa_medio(info, M, limites, ruta, ejes=("u", "v"), unidad="", diferencias=None):
    """Media de los mapas de cada muestra. Con `diferencias`, última fila: condición menos referencia y celdas con p < 0,05."""
    edades, conds = np.sort(info.t.unique()), sorted(info.condicion.unique())
    filas = len(conds) + bool(diferencias)
    fig, ax = plt.subplots(filas, len(edades), figsize=(2.3 * len(edades) + 1, 2.4 * filas), layout="constrained", squeeze=False, sharex=True, sharey=True)
    ext = [*limites[0], *limites[1]]
    media = {(c, t): gaussian_filter(M[((info.condicion == c) & (info.t == t)).to_numpy()].mean(axis=0), 0.8)
             for c in conds for t in edades if ((info.condicion == c) & (info.t == t)).any()}
    tope = max(x.max() for x in media.values())
    for i, c in enumerate(conds):
        for j, t in enumerate(edades):
            if (c, t) in media:
                im = ax[i, j].imshow(media[c, t].T, origin="lower", extent=ext, cmap=SECUENCIAL, vmin=0, vmax=tope)
        ax[i, 0].set_ylabel(c + "\n" + nombre(ejes[1]))
    fig.colorbar(im, ax=ax[:len(conds)], shrink=0.7, label=fraccion())
    if diferencias:
        m = max(np.nanmax(np.abs(d)) for d, *_ in diferencias.values())
        for j, t in enumerate(edades):
            if t in diferencias:
                d, p, *_ = diferencias[t]
                im = ax[-1, j].imshow(d.T, origin="lower", extent=ext, cmap=DIVERGENTE, vmin=-m, vmax=m)
                if (p < 0.05).any():
                    ax[-1, j].contour((p < 0.05).T.astype(float), levels=[0.5], extent=ext, colors="#191919", linewidths=1)
        ax[-1, 0].set_ylabel("diferencia\n" + nombre(ejes[1]))
        fig.colorbar(im, ax=ax[-1:], shrink=0.7)
    for j, t in enumerate(edades):
        ax[0, j].set_title(f"{t:g} {unidad}")
        ax[-1, j].set_xlabel(nombre(ejes[0]))
    for a in ax.flat:
        a.grid(False)
    cerrar(fig, ruta)


def nube(n, muestra, t, color, ruta):
    """Los objetos de una muestra en 3D, coloreados por una medida o por un grupo."""
    g = n[(n.muestra == muestra) & (n.t == t)]
    fig = plt.figure(figsize=(5, 4.6), layout="constrained")
    a = fig.add_subplot(projection="3d")
    p = a.scatter(g.u, g.v, g.w, c=g[color], s=8, cmap=SECUENCIAL if g[color].nunique() > 2 else DIVERGENTE, lw=0)
    a.set_box_aspect(np.ptp(g[["u", "v", "w"]].to_numpy(), axis=0))
    a.set_title(f"{muestra}, t = {t:g}"[:60])
    fig.colorbar(p, ax=a, shrink=0.6, label=nombre(color))
    cerrar(fig, ruta)
