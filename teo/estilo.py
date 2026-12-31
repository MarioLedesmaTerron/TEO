"""Un solo aspecto para todas las figuras. El color sigue a la condición, en orden fijo."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

COLORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRIS = "#666666"
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": GRIS,
    "xtick.color": GRIS, "ytick.color": GRIS, "text.color": "#191919", "axes.titlesize": 10, "axes.titlelocation": "left",
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 160, "savefig.facecolor": "white"})

NOMBRES = {"n": "Número de {}", "knn_um": "Distancia entre vecinos (µm)", "knn_p10_um": "Distancia entre vecinos, p10 (µm)", "knn_cv": "Variación de la distancia (CV)",
           "vol_tejido_um3": "Volumen del tejido (µm³)", "vol_objeto_um3": "Volumen mediano de {} (µm³)", "area_um2": "Área de la envolvente (µm²)",
           "esfericidad": "Esfericidad", "aspecto": "Eje largo / eje corto", "densidad": "{} por 1000 µm³", "segregacion": "Segregación (0 = mezclado)",
           "desorden": "Desorden de orientación", "prof_um": "Profundidad (µm)", "velocidad_contorno": "Avance del borde (µm)",
           "u": "Eje 1 del tejido (µm)", "v": "Eje 2 del tejido (µm)"}
objeto = "objetos"      # cómo se llama lo que se cuenta: lo pone cada proyecto


def nombre(m):
    if m in NOMBRES:
        r = NOMBRES[m].format(objeto)
        return r[0].upper() + r[1:]
    for a, b in (("frac_", "Fracción "), ("es_", "Fracción "), ("n_", "Número de "), ("centralidad_", "Posición radial de "), ("media_", "Media de "), ("med_", "")):
        if m.startswith(a):
            return b + m[len(a):].replace("_sup", " en superficie")
    return m


def fraccion():
    return f"Fracción de {objeto}"


def tiempo(unidad):
    return f"Tiempo ({unidad})" if unidad else "Tiempo"


def colores(condiciones, referencia=None):
    orden = sorted(set(condiciones), key=lambda c: (c != referencia, c))
    if len(orden) > len(COLORES):
        raise ValueError(f"{len(orden)} condiciones; a partir de {len(COLORES)} los colores no se distinguen. Agrúpalas o divide el análisis.")
    return dict(zip(orden, COLORES))


def leyenda(fig, col, conteo=None):
    marcas = [plt.Line2D([], [], color=c, marker="o", label=k + (f" (n = {conteo[k]})" if conteo is not None else "")) for k, c in col.items()]
    fig.legend(handles=marcas, loc="outside upper left", ncol=min(len(col), 4))


def _numero(v, _=None):
    if abs(v) >= 1e6:
        return f"{v / 1e6:g} M".replace(".", ",")
    return f"{v:,.0f}".replace(",", " ") if abs(v) >= 1000 else f"{v:g}".replace(".", ",")


def eje_y(a, log=False):
    """Números enteros y legibles, sin notación científica, y aire arriba para el asterisco."""
    if log:
        a.set_yscale("log")
        a.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        a.yaxis.set_minor_formatter(NullFormatter())
        a.minorticks_off()
        lo, hi = a.get_ylim()
        if hi / lo < 5:
            a.yaxis.set_major_locator(MaxNLocator(5))
    a.yaxis.set_major_formatter(FuncFormatter(_numero))


def asterisco(a, x):
    a.annotate("*", (x, 1.0), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=13)


def rejilla(k, ancho=3.4, alto=2.9, columnas=3):
    c = min(k, columnas)
    f = -(-k // c)
    fig, ax = plt.subplots(f, c, figsize=(ancho * c, alto * f + 0.4), layout="constrained", squeeze=False)
    for a in ax.flat[k:]:
        a.remove()
    return fig, ax.flat[:k]


def cerrar(fig, ruta):
    fig.savefig(ruta)
    plt.close(fig)
