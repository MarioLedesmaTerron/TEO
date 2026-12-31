"""Contrato de datos: lee cualquier tabla de objetos (núcleos, células, partículas) y la deja con las mismas columnas y unidades.

muestra, t, condicion, bloque, objeto, x, y, z (µm), vol (µm³), es_<grupo> (0/1, NaN si no se midió), med_<medida>
Solo son obligatorias las coordenadas. Lo que no se declara toma un valor único y el análisis se adapta.
"""
import csv
import glob
import logging
import os
import re
import numpy as np
import pandas as pd
import yaml

LLAVE = ["muestra", "t"]
TABLAS = (".csv", ".tsv", ".txt", ".csv.gz", ".tsv.gz", ".txt.gz", ".xlsx")
registro = logging.getLogger("teo")


# ---------- configuración ----------
def leer_config(ruta):
    """Lee el .yaml; las rutas relativas lo son respecto a él."""
    with open(ruta, encoding="utf8") as f:
        return completar(yaml.safe_load(f), os.path.dirname(os.path.abspath(ruta)))


def completar(c, base="."):
    c = dict(c)
    abre = lambda r: os.path.normpath(os.path.join(base, r))
    if not c.get("tabla") and not c.get("imagenes"):
        raise ValueError("falta 'tabla' (o 'imagenes')")
    if c.get("tabla"):
        c["tabla"] = abre(c["tabla"])
    for clave, campo in (("metadatos", "archivo"), ("excluir", "archivo"), ("imagenes", "ruta")):
        if c.get(clave):
            c[clave] = {**c[clave], campo: abre(c[clave][campo])}
    if c.get("tipo") not in ("fijadas", "timelapse"):
        raise ValueError("'tipo' debe ser fijadas (muestras distintas en cada tiempo) o timelapse (la misma muestra)")
    if c.get("tabla") and len(c.get("coordenadas") or []) != 3:
        raise ValueError("'coordenadas' tiene que nombrar tres columnas: x, y, z")
    return c


# ---------- lectura ----------
def archivos(ruta, tipos=TABLAS):
    """Un archivo, una carpeta o un patrón con asteriscos."""
    if os.path.isdir(ruta):
        r = [os.path.join(ruta, f) for f in os.listdir(ruta) if f.lower().endswith(tipos)]
    else:
        r = glob.glob(ruta) if any(k in ruta for k in "*?") else [ruta]
    r = sorted(f for f in r if os.path.isfile(f))
    if not r:
        raise ValueError(f"no hay archivos en {ruta}")
    return r


def _formato(ruta):
    """Separador y coma decimal según las primeras líneas, no según la extensión."""
    import gzip
    with (gzip.open if ruta.endswith(".gz") else open)(ruta, "rt", encoding="utf-8-sig", errors="replace") as f:
        cab, *resto = [f.readline() for _ in range(6)]
    sep = max("\t;,", key=cab.count)
    campos = [v for fila in csv.reader(resto, delimiter=sep) for v in fila]
    coma = sep != "," and any(re.fullmatch(r"-?\d+,\d+", v.strip()) for v in campos)
    return {"sep": sep, "decimal": "," if coma else "."}


def leer_tabla(ruta, columnas=None, filas=None):
    """Lee una o varias tablas y añade la columna 'archivo' (nombre sin extensión)."""
    partes = []
    quiere = (lambda k: k in columnas) if columnas is not None else None
    for f in archivos(ruta):
        if f.lower().endswith(".xlsx"):
            try:
                d = pd.read_excel(f, usecols=quiere, nrows=filas)
            except ImportError as e:
                raise ValueError("para leer Excel hace falta `pip install openpyxl`; o guárdalo como CSV") from e
        else:
            d = pd.read_csv(f, usecols=quiere, nrows=filas, low_memory=False, encoding="utf-8-sig", **_formato(f))
        nombre = re.sub(r"(\.csv|\.tsv|\.txt|\.xlsx)?(\.gz)?$", "", os.path.basename(f), flags=re.I)
        partes.append(d if "archivo" in d else d.assign(archivo=nombre))
    return pd.concat(partes, ignore_index=True)


def _nombres(regla):
    if not regla:
        return set()
    if isinstance(regla, str):
        return {regla}
    if isinstance(regla, list):
        return set().union(*map(_nombres, regla))
    return _nombres(regla.get("de") or regla.get("columna") or regla.get("senal") or regla.get("valor"))


def _medidas(c):
    m = c.get("medidas") or {}
    return m if isinstance(m, dict) else {k: k for k in m}


def _columna(d, regla):
    """regla: 'columna', ['col1', 'col2'] (se unen) o {columna, extrae, cambia}."""
    if isinstance(regla, str):
        return d[regla]
    if isinstance(regla, list):
        return d[regla].astype(str).agg(" · ".join, axis=1)
    s = d[regla["columna"]]
    if regla.get("extrae"):
        patron = re.compile(regla["extrae"], re.I)     # una vez por valor distinto, no por fila
        s = s.map({v: h.group(1 if patron.groups else 0) if (h := patron.search(str(v))) else None for v in s.unique()})
    if regla.get("cambia"):
        s = s.replace(regla["cambia"])
    return s


def agrupar(d, regla, vol):
    """Pertenencia a un grupo, por una de tres vías:

    {columna, empieza}      etiqueta que ya viene en la tabla
    {senal, min, max}       parte del volumen del objeto que ocupa la señal
    {valor, min, max}       cualquier número: intensidad, tamaño, forma...
    """
    if "columna" in regla:
        return d[regla["columna"]].astype("string").str.startswith(str(regla["empieza"])).astype(float)
    if "senal" in regla:
        if vol is None:
            raise ValueError("un grupo por ocupación ('senal') necesita la columna de volumen")
        v = d[regla["senal"]] / vol
    else:
        v = d[regla["valor"]].astype(float)
    return ((v >= regla.get("min", -np.inf)) & (v <= regla.get("max", np.inf))).astype(float).where(v.notna())


def tramos(n):
    """Filas de cada muestra e instante. La tabla tiene que venir ordenada, como la deja leer_objetos."""
    g = n.groupby(LLAVE, sort=False).ngroup().to_numpy()
    corte = np.flatnonzero(np.diff(g)) + 1
    if len(corte) + 1 != g.max() + 1:
        raise ValueError("la tabla no está ordenada por muestra e instante")
    return [slice(a, b) for a, b in zip(np.r_[0, corte], np.r_[corte, len(g)])]


def leer_objetos(c):
    """Tabla de objetos en micras a partir de la configuración de un proyecto."""
    meta, fuera, t = c.get("metadatos"), c.get("excluir"), c.get("tiempo")
    grupos, medidas = c.get("grupos") or {}, _medidas(c)
    pide = _nombres([c.get("muestra"), t, c.get("condicion"), c.get("bloque"), c.get("volumen"), c["coordenadas"], c.get("eje_objeto"),
                     *grupos.values(), *medidas.values(), *(k["clave"] for k in (meta, fuera) if k)])
    d = leer_tabla(c["tabla"], pide)
    if meta:
        m = leer_tabla(meta["archivo"])[[meta["clave"], *meta["columnas"]]].drop_duplicates(meta["clave"])
        d = d.drop(columns=[x for x in meta["columnas"] if x in d]).merge(m, on=meta["clave"], how="left", validate="many_to_one")
    if fuera:
        d = d[~d[fuera["clave"]].isin(set(leer_tabla(fuera["archivo"])[fuera["clave"]]))].reset_index(drop=True)
    faltan = sorted(pide - set(d))
    if faltan:
        raise ValueError(f"la tabla no tiene estas columnas: {', '.join(faltan)}")

    dx, dy, dz = c.get("escala_um") or (1, 1, 1)
    n = pd.DataFrame({"muestra": _columna(d, c.get("muestra") or "archivo").astype(str)})
    n["t"] = 0.0
    if t:
        regla = t["de"] if isinstance(t, dict) and "de" in t else t
        n["t"] = pd.to_numeric(_columna(d, regla), errors="coerce")
        if isinstance(t, dict):
            n["t"] = (n.t - t.get("cero", 0)) * t.get("factor", 1)
    n["condicion"] = _columna(d, c["condicion"]).astype("string").fillna("sin condición").astype(str) if c.get("condicion") else "todas"
    n["bloque"] = _columna(d, c["bloque"]).astype(str) if c.get("bloque") else "único"
    for eje, col, esc in zip("xyz", c["coordenadas"], (dx, dy, dz)):
        n[eje] = pd.to_numeric(d[col], errors="coerce") * esc
    vol = pd.to_numeric(d[c["volumen"]], errors="coerce") if c.get("volumen") else None
    if vol is not None:
        n["vol"] = vol * dx * dy * dz
    for nombre, regla in grupos.items():
        n["es_" + nombre] = agrupar(d, regla, vol)
        if regla.get("solo_en"):  # en los demás bloques no se midió: es «no medido», no «negativo»
            n.loc[~n.bloque.isin(regla["solo_en"]), "es_" + nombre] = np.nan
    for nombre, col in medidas.items():
        n["med_" + nombre] = pd.to_numeric(d[col], errors="coerce")
    if c.get("eje_objeto"):
        for k, col in zip("xyz", c["eje_objeto"]):
            n["eje_" + k] = d[col].astype(float)
    return revisar(n, c["tipo"])


def revisar(n, tipo):
    """Para en lo que invalida el análisis y avisa de lo demás."""
    malas = n[["t", "x", "y", "z"]].isna().any(axis=1)
    if malas.all():
        raise ValueError("ninguna fila tiene tiempo y posición legibles: revisa qué columnas has elegido")
    if malas.any():
        registro.warning("%d objetos sin tiempo o posición; se quitan", malas.sum())
        n = n[~malas]
    n = n.sort_values(LLAVE, kind="stable").reset_index(drop=True)
    n["objeto"] = n.groupby(LLAVE).cumcount() + 1
    rep = n.duplicated(LLAVE + ["x", "y", "z"]).sum()
    if rep:
        registro.warning("%d objetos en la misma posición exacta que otro", rep)
    firma = n.groupby(LLAVE).agg(n=("x", "size"), x=("x", "sum"), y=("y", "sum"), z=("z", "sum")).round(6).reset_index()
    copias = firma[firma.duplicated(["n", "x", "y", "z"], keep=False) & (firma.n >= 20)]
    if len(copias):
        registro.warning("mismos objetos en muestras o tiempos distintos: %s", ", ".join(sorted(copias.muestra.unique())[:6]))
    varias = n.groupby("muestra")[["condicion", "bloque"]].nunique().max(axis=1)
    if (varias > 1).any():
        raise ValueError(f"{int((varias > 1).sum())} muestras tienen más de una condición o bloque (p. ej. {varias.idxmax()}): el identificador de muestra no es único")
    if tipo == "fijadas" and (n.groupby("muestra").t.nunique() > 1).any():
        raise ValueError("una misma muestra aparece en varios tiempos: o es un time-lapse o el identificador no es único")
    if tipo == "timelapse" and n.groupby("muestra").t.nunique().max() < 2:
        raise ValueError("ninguna muestra tiene más de un tiempo: esto son imágenes fijadas, o falta declarar el tiempo")
    return n


# ---------- ayuda para configurar ----------
PISTAS = {"x": r"^(cx|x|x_?um|centroid[_-]?x|pos(ition)?[_ ]?x|xc|xm|centroid-2)$", "y": r"^(cy|y|y_?um|centroid[_-]?y|pos(ition)?[_ ]?y|yc|ym|centroid-1)$",
          "z": r"^(cz|z|z_?um|centroid[_-]?z|pos(ition)?[_ ]?z|zc|slice|plane|centroid-0)$", "volumen": r"^(vol|volume?n?|vol_?um3|volume.*|area)$",
          "tiempo": r"^(t|time|frame|tiempo|hpf|day|dia|día|hour|hora|timepoint)$", "muestra": r"^(sample.*|muestra|id|embryo|organoid|image|imagen|series_id|archivo)$",
          "condicion": r"^(condition|condicion|condición|genotype|genotipo|treatment|tratamiento|group|grupo)$", "bloque": r"^(experiment.*|exp|batch|lote|bloque|replicate|set)$"}


def proponer(d):
    """Qué columna parece ser cada cosa. Es una propuesta: decide quien analiza."""
    return {k: next((c for c in d if re.match(p, str(c).strip(), re.I)), None) for k, p in PISTAS.items()}
