"""Un proyecto de principio a fin. Lo usan igual la línea de comandos y la app."""
import os
import time
import numpy as np
import pandas as pd
import yaml
from . import estilo
from .tabla import archivos, completar, leer_objetos, registro
from .imagen.abrir import leer
from .imagen.dibujar import control
from .imagen.limpiar import limpiar
from .imagen.medir import medir_secciones
from .imagen.segmentar import segmentar_cellpose, segmentar_umbral
from .mundo3d import analizar as a3, extraer as e3, procesar as p3, visualizar as v3
from .mundo4d import analizar as a4, extraer as e4, procesar as p4, visualizar as v4


def desde_imagenes(c, ruta):
    """TIFF -> objetos 3D. Un archivo por muestra (o por muestra y tiempo). Escribe objetos.csv, ya en micras, y un control por imagen.

    c: ruta, escala_um [x, y, z], canal (objetos), senales {nombre: {canal, umbral}}, metodo (umbral | cellpose), radio, modelo, limpiar, ejes, solape. Los canales se cuentan desde 1
    """
    if not c.get("escala_um"):
        raise ValueError("para partir de imágenes hace falta 'escala_um': micras por píxel en x, y, z")
    dx, dy, dz = c["escala_um"]
    if not np.isclose(dx, dy):
        raise ValueError("las medidas de forma suponen píxeles cuadrados: x e y deben tener la misma escala")
    partes, senales = [], c.get("senales") or {}
    lista = archivos(c["ruta"], (".tif", ".tiff"))
    for f in lista:
        nombre = os.path.splitext(os.path.basename(f))[0]
        img = leer(f, c.get("ejes"))
        malos = [k for k in [c.get("canal", 1), *(s["canal"] for s in senales.values())] if not 1 <= k <= img.shape[1]]
        if malos:
            raise ValueError(f"{nombre} tiene {img.shape[1]} canales (se cuentan desde 1) y se pide el {malos[0]}")
        for t in range(img.shape[0]):
            vol = img[t, c.get("canal", 1) - 1]
            base = limpiar(vol, c["limpiar"]) if c.get("limpiar") else vol
            if c.get("metodo", "umbral") == "cellpose":
                E = segmentar_cellpose(base, c.get("modelo"), c.get("diametro"))
            else:
                E = segmentar_umbral(base, c.get("radio", 6))
            E = p3.unir_por_solape(E, c.get("solape", 0.5))
            s = medir_secciones(E, {k: img[t, v["canal"] - 1] for k, v in senales.items()}, {k: v.get("umbral", 0) for k, v in senales.items()})
            if not len(s):
                registro.warning("%s, t = %d: no se detecta ningún objeto", nombre, t)
                continue
            o = e3.objetos_desde_secciones(s.rename(columns={"seccion": "objeto"}), dx, dz)
            sueltos = o.n_planos < c.get("min_planos", 2)
            partes.append(o[~sueltos].assign(archivo=nombre, t=t))
            if t == 0:
                control(vol, E, ruta(f"control_{nombre}.png"), dx, dz)
            registro.info("%s, t = %d: %d objetos (%d de un solo plano, fuera)", nombre, t, (~sueltos).sum(), sueltos.sum())
    if not partes:
        raise ValueError("no se ha detectado ningún objeto: revisa el canal, el radio y el método")
    pd.concat(partes).to_csv(ruta("objetos.csv"), index=False)
    return ruta("objetos.csv")


def _por_defecto(c, n, inst):
    """Lo que el proyecto no fija sale de sus datos: límites de las figuras y medidas que se dibujan."""
    fig = c.get("figuras") or ["n", "vol_tejido_um3", "knn_um", "esfericidad", *(m for m in inst if m.startswith(("frac_", "media_")) or m == "segregacion")]
    return {"figuras": [m for m in fig if m in inst and inst[m].notna().any()][:12],
            "perfil": ["densidad", *(v for v in (c.get("perfil") or ["knn_um", *(k for k in n if k.startswith(("es_", "med_")) and not k.endswith("_sup"))]) if v in n)][:6],
            "limites_perfil": c.get("limites_perfil") or (0, float(np.ceil(n.prof_um.quantile(0.98)))),
            "limite_mapa": c.get("limite_mapa") or float(np.ceil(n[["u", "v"]].abs().quantile(0.995).max() * 1.1))}


def fijadas(c, n, inst, ruta):
    """Muestras distintas en cada tiempo -> se comparan condiciones dentro de cada tiempo."""
    ref, u, d = c.get("referencia"), c.get("unidad_tiempo", ""), _por_defecto(c, n, inst)
    comp = a3.comparar_fijadas(inst, ref)
    a3.tendencia(inst, [m for m in inst if a4.es_logaritmica(m)]).to_csv(ruta("tendencia_por_tiempo.csv"), index=False)
    v3.por_tiempo(inst, d["figuras"], ref, ruta("comparacion.png"), comp, u)
    perf = a3.perfiles(n, d["perfil"], limites=d["limites_perfil"])
    v3.perfil(perf, d["perfil"], ref, ruta("perfil_profundidad.png"), unidad=u)
    L = d["limite_mapa"]
    lim = ((-L, L), (-L, L))
    info, M = a3.mapas(n, limites=lim)
    dif, otra = {}, sorted(set(info.condicion) - {ref})
    if ref is not None and len(otra) == 1:
        for t in sorted(info.t.unique()):
            s = (info.t == t).to_numpy()
            r = a3.comparar_mapas(info[s], M[s], ref, otra[0])
            if min(r[2:]) >= 3:
                dif[t] = r
    v3.mapa_medio(info, M, lim, ruta("mapas.png"), unidad=u, diferencias=dif)
    return comp, perf


def timelapse(c, n, inst, ruta):
    """La misma muestra en cada tiempo -> una tasa por muestra y se comparan tasas."""
    ref, u, d = c.get("referencia"), c.get("unidad_tiempo", ""), _por_defecto(c, n, inst)
    p4.revisar_series(n).to_csv(ruta("revision_series.csv"), index=False)
    cont = e4.contornos(n)
    defo = a4.deformacion(cont, inst)
    defo.to_csv(ruta("deformacion_contorno.csv"), index=False)
    med = a3.medidas_de(inst)
    tas = a4.tasas(inst, med)
    if len(defo):
        tas = tas.merge(defo.groupby("muestra").velocidad.mean().rename("velocidad_contorno").reset_index(), how="left")
    tas.to_csv(ruta("tasas_por_muestra.csv"), index=False)
    comp = a4.comparar_timelapse(tas, ref, med + ["velocidad_contorno"])
    v4.trayectorias(inst, d["figuras"], ref, ruta("trayectorias.png"), u)
    rel = [m for m in d["figuras"] if a4.es_logaritmica(m)]
    if rel:
        v4.trayectorias(e4.respecto_al_inicio(inst, rel), rel, ref, ruta("respecto_al_inicio.png"), u, relativo=True)
    if any(m in tas for m in d["figuras"]):
        v4.tasas(tas, d["figuras"], ref, ruta("tasas.png"), comp, u)
    perf = a3.perfiles(n, d["perfil"], limites=d["limites_perfil"])
    for v in d["perfil"]:
        v4.quimografo(perf, v, ruta(f"quimografo_{v}.png"), unidad=u)
    if cont:
        largas = tas[tas.muestra.isin({m for m, _ in cont})].sort_values("instantes", ascending=False, kind="stable").groupby("condicion").muestra.first()
        v4.contornos(cont, list(largas), ruta("contornos.png"), u)
    return comp, perf


def correr(config, salida, base="."):
    """config: diccionario. Escribe tablas, figuras y el propio proyecto.yaml, para poder repetirlo tal cual."""
    t0, c = time.time(), completar(config, base)
    os.makedirs(salida, exist_ok=True)
    ruta = lambda f: os.path.join(salida, f)
    with open(ruta("proyecto.yaml"), "w", encoding="utf8") as f:
        yaml.safe_dump(c, f, allow_unicode=True, sort_keys=False)
    estilo.objeto = c.get("objeto", "objetos")
    registro.info(c.get("nombre", "sin nombre"))
    if c.get("imagenes"):
        c["tabla"] = desde_imagenes(c["imagenes"], ruta)
        c.update(coordenadas=["x", "y", "z"], volumen="vol", escala_um=[1, 1, 1], eje_objeto=["eje_x", "eje_y", "eje_z"])
    n = leer_objetos(c)
    instantes = lambda: n.groupby(["muestra", "t"]).ngroups
    todos, minimo = instantes(), c.get("minimo", 20)
    ejes = p4.ejes_iniciales(n, minimo) if c["tipo"] == "timelapse" else None
    n = e3.medir(n, c.get("vecinos", 5), minimo, c.get("marcador_superficie"), ejes)
    registro.info("%d %s, %d muestras, %d instantes (%d con menos de %d, fuera)", len(n), estilo.objeto, n.muestra.nunique(), instantes(), todos - instantes(), minimo)
    inst = a3.resumir(n, c.get("zonas"), c.get("excluyentes"))
    comp, perf = {"fijadas": fijadas, "timelapse": timelapse}[c["tipo"]](c, n, inst, ruta)
    inst.to_csv(ruta("instantes.csv"), index=False)
    comp.to_csv(ruta("comparaciones.csv"), index=False)
    perf.to_csv(ruta("perfiles.csv"), index=False)
    if c.get("guardar_objetos"):
        n.to_csv(ruta("objetos_medidos.csv.gz"), index=False)
    registro.info("%d comparaciones, %d con p ajustada < 0,05; %.0f s", len(comp), (comp.p_ajustada < 0.05).sum(), time.time() - t0)
    return inst, comp, perf
