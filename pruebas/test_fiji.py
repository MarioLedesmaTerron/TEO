"""Las dos versiones de cada función TEO, la macro de Fiji y la de Python, son la misma.

Lo primero (mismos nombres, parámetros y valores por defecto) se comprueba siempre. Lo segundo (mismos píxeles y mismas tablas) necesita Fiji:
    FIJI=C:/ruta/Fiji.app python -m pytest pruebas/test_fiji.py
Solo se usa para comparar: ni las macros ni la app llaman la una a la otra.
"""
import glob
import os
import re
import subprocess
import threading
import numpy as np
import pandas as pd
import pytest
from teo.funcion import FUNCIONES, imagenes, llamar, parametros, sin_extension
from teo import funciones  # noqa: F401
from teo.imagen.abrir import guardar, leer, leer_escala
from teo.imagen.recortar import apuntar_region, clave

MACROS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fiji", "TEO")
FIJI = os.environ.get("FIJI")
CLASES = {"carpeta": "File", "archivo": "File", "entero": "Integer", "numero": "Double", "si_no": "Boolean", "texto": "String", "elegir": "String"}
sin_tildes = lambda s: s.translate(str.maketrans("áéíóúñÁÉÍÓÚÑ", "aeiounAEIOUN"))


def cabecera(nombre):
    with open(os.path.join(MACROS, nombre + ".ijm"), encoding="ascii") as f:          # ASCII: Fiji con Java 8 lee mal las tildes
        for clase, ops, variable in re.findall(r"^#@ (\w+) \((.*)\) (\w+)$", f.read(), re.M):
            yield clase, ops, variable


def test_hay_una_macro_por_funcion():
    assert sorted(os.path.basename(f)[:-4] for f in glob.glob(MACROS + "/*.ijm")) == sorted(FUNCIONES)


@pytest.mark.parametrize("nombre", list(FUNCIONES))
def test_mismos_parametros(nombre):
    P, M = parametros(FUNCIONES[nombre]), list(cabecera(nombre))
    assert [p["nombre"] for p in P] == [m[2] for m in M]
    for p, (clase, ops, _) in zip(P, M):
        assert clase == CLASES[p["clase"]] and re.search('label="(.*?)"', ops)[1] == sin_tildes(p["etiqueta"])
        assert ("style=\"directory\"" in ops) == (p["clase"] == "carpeta")
        if p["clase"] == "elegir":
            assert re.findall('"(.*?)"', ops.split("choices={")[1]) == p["opciones"] and p["defecto"] == p["opciones"][0]
        elif "defecto" in p:
            assert re.search(r'value="?([^",]*)', ops)[1] == str(p["defecto"]).lower()


# ---------- los mismos números ----------
def volumen(g, bits, forma=(14, 90, 110), n=26):
    """Objetos de tamaños distintos, muchos tocándose, sobre un fondo que no es cero."""
    z, y, x = np.indices(forma)
    v = np.zeros(forma)
    for _ in range(n):
        c, r = g.uniform([2, 8, 8], [forma[0] - 2, forma[1] - 8, forma[2] - 8]), g.uniform(5, 10)
        v = np.maximum(v, g.uniform(.5, 1) * np.clip(1.5 - np.sqrt((2.2 * (z - c[0])) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / r, 0, 1))
    tope = 200 if bits == 8 else 9000
    return np.clip(v * tope + g.normal(.08, .02, forma) * tope, 0, 2 ** bits - 1).astype(f"uint{bits}")


def correr_en_fiji(pasos, carpeta):
    """[(macro, {parámetro: valor})] en un solo arranque de Fiji, sin ventanas."""
    sep = os.pathsep
    java = glob.glob(FIJI + "/java/**/bin/java*", recursive=True)
    java = next((j for j in java if os.path.basename(j) in ("java", "java.exe")), "java")
    orden = [java, "-Djava.awt.headless=true", "-Xmx2g", f"-Dplugins.dir={FIJI}", f"-Dimagej.dir={FIJI}", "-cp", sep.join(f"{FIJI}/{d}/*" for d in ("jars", "jars/bio-formats", "plugins")),
             "net.imagej.Main", "--headless"]
    for macro, valores in pasos:
        t = lambda v: str(v).lower() if isinstance(v, bool) else v if isinstance(v, (int, float)) else "'" + str(v).replace("\\", "/") + "'"
        orden += ["--run", macro, ",".join(f"{k}={t(v)}" for k, v in valores.items())]
    p = subprocess.Popen(orden, cwd=carpeta, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    reloj = threading.Timer(240, p.kill)
    reloj.start()
    lineas, hechas = [], 0
    try:
        for linea in p.stdout:                                  # Java no siempre se cierra solo: se para al acabar o al primer error
            lineas.append(linea)
            hechas += linea.startswith("Hecho. ")
            if hechas == len(pasos) or "Macro Error" in linea:
                break
    finally:
        reloj.cancel()
        p.kill()
        lineas += p.stdout.readlines()
        p.wait()
    assert hechas == len(pasos), "".join(lineas)[-3000:]


@pytest.fixture(scope="session")
def dos(tmp_path_factory):
    if not FIJI:
        pytest.skip("sin Fiji: define la variable FIJI con la carpeta Fiji.app")
    b = tmp_path_factory.mktemp("dos")
    d = lambda *p: str(b.joinpath(*p))
    g = np.random.default_rng(3)
    os.makedirs(d("crudas"))
    for k, bits in enumerate((8, 16, 16)):
        guardar(d("crudas", f"im_{k + 1}.tif"), np.stack([volumen(g, bits), volumen(g, bits, n=8)])[None], 0.5, 1.5)
    guardar(d("serie.tif"), np.stack([np.stack([volumen(g, 16), volumen(g, 16, n=5)]) for _ in range(3)]), 0.65, 1.3, 20)
    guardar(d("crudas", "tiempos.tif"), np.stack([volumen(g, 8, n=9)[None] for _ in range(2)]).repeat(2, axis=1), 0.5, 1.5)
    # regiones: por fuera, por dentro, y con lados oblicuos
    for nombre, vista, borrar, p in (("serie_t001", "XY", "fuera", [[8, 5], [70, 9], [101, 60], [30, 81]]), ("serie_t001", "XZ", "fuera", [[5, 1], [95, 2], [90, 11], [12, 12]]),
                                     ("serie_t002", "XY", "fuera", [[20, 15], [90, 3], [77, 70]]), ("serie_t002", "XZ", "dentro", [[40, 3], [60, 3], [50, 9]]),
                                     ("serie_t003", "XY", "dentro", [[30, 30], [60, 25], [66, 66], [28, 50]])):
        for lado in "fp":
            apuntar_region(d(lado + "_reg"), nombre, vista, borrar, p)
    # {c}: resultado de la misma versión en un paso anterior; {p}: el de Python, para que cada comparación sea independiente de la anterior
    pasos = {"separar": ("Abrir_separar", dict(archivo="{b}/serie.tif", canales="nucleos,rojo")), "juntar": ("Abrir_juntar", dict(entrada="{p}_separar", canales="nucleos,rojo")),
             "comun": ("Recortar_aplicar", dict(entrada="{p}_separar", regiones="{c}_reg/regiones.csv")), "suelta": ("Recortar_aplicar", dict(entrada="{p}_separar", regiones="{c}_reg/regiones.csv", comun=False, margen=3)),
             "limpiar": ("Limpiar", dict(entrada="{b}/crudas", mediana=2)), "limpiar_abre": ("Limpiar", dict(entrada="{b}/crudas", canal=2, mediana=1.5, apertura=2.5, fondo="mediana", saturado=1)),
             "limpiar_tramos": ("Limpiar", dict(entrada="{b}/crudas", canal=1, mediana=0, saturado=0, fondo="debil", tramos=3)), "restar": ("Limpiar_restar_canal", dict(entrada="{b}/crudas", factor=0.35)),
             "segmentar": ("Segmentar", dict(entrada="{p}_limpiar")), "segmentar_otro": ("Segmentar", dict(entrada="{b}/crudas", canal=2, umbral=40, rellenar=False)),
             "escala": ("Escala", dict(entrada="{p}_limpiar")), "medir": ("Medir", dict(entrada="{b}/crudas", mascaras="{p}_segmentar", minimo=12)),
             "proyectar": ("Proyectar", dict(entrada="{b}/crudas", canal=2)), "media": ("Proyectar", dict(entrada="{p}_separar", contiene="_rojo", metodo="Average Intensity")), "suma": ("Proyectar", dict(entrada="{b}/crudas", contiene="im_", metodo="Sum Slices")),
             "dibujar": ("Dibujar", dict(entrada="{b}/crudas", tabla="{p}_medir/secciones.csv", valor="area"))}
    base = str(b).replace("\\", "/")
    listo = lambda v, lado: v.format(b=base, p=base + "/p", c=f"{base}/{lado}") if isinstance(v, str) else v
    en_fiji = []
    for paso, (nombre, valores) in pasos.items():
        llamar(nombre, {k: listo(v, "p") for k, v in valores.items()} | {"salida": d("p_" + paso)})
        en_fiji.append((os.path.join(MACROS, nombre + ".ijm"), {p["nombre"]: p.get("defecto") for p in parametros(FUNCIONES[nombre])} | {k: listo(v, "f") for k, v in valores.items()} | {"salida": d("f_" + paso)}))
    # Recortar_dibujar, con el ratón cambiado por un polígono fijo
    with open(os.path.join(MACROS, "Recortar_dibujar.ijm"), encoding="ascii") as f:
        m = re.sub(r"waitForUser\(.*\);", 'if (V[v] == "XY") makePolygon(8 + i, 5, 50, 5, 52, 45, 10, 40); else makePolygon(5, 1, 55, 2, 50, 10);', f.read())
    with open(d("dibujar_sin_raton.ijm"), "w", encoding="ascii") as f:
        f.write(m.replace('setTool("polygon");', "").replace('setBatchMode("exit and display");', ""))
    en_fiji.append((d("dibujar_sin_raton.ijm"), dict(entrada=base + "/p_separar", salida=base + "/f_mano", contiene="_nucleos.tif", canal=1, vistas="XY y XZ", borrar="dentro")))
    for i, f in enumerate(imagenes(d("p_separar"), "_nucleos.tif")):
        apuntar_region(d("p_mano"), clave(sin_extension(f), "_nucleos.tif"), "XY", "dentro", [[8 + i, 5], [50, 5], [52, 45], [10, 40]])
    for f in imagenes(d("p_separar"), "_nucleos.tif"):
        apuntar_region(d("p_mano"), clave(sin_extension(f), "_nucleos.tif"), "XZ", "dentro", [[5, 1], [55, 2], [50, 10]])
    correr_en_fiji(en_fiji, d())
    return d


@pytest.mark.parametrize("paso", ["separar", "juntar", "comun", "suelta", "limpiar", "limpiar_abre", "limpiar_tramos", "restar", "segmentar", "segmentar_otro", "proyectar", "media", "suma", "dibujar"])
def test_mismos_pixeles(dos, paso):
    A, B = (sorted(os.path.basename(f) for f in glob.glob(dos(lado + paso, "*.tif"))) for lado in ("f_", "p_"))
    assert A == B and A
    for f in A:
        a, b = leer(dos("f_" + paso, f)), leer(dos("p_" + paso, f))
        assert a.shape == b.shape and a.dtype == b.dtype, (f, a.shape, b.shape, a.dtype, b.dtype)
        if a.dtype.kind == "f":
            assert np.allclose(a, b, rtol=1e-5), f
        else:
            assert (a != b).sum() == 0, f"{f}: {(a != b).sum()} píxeles distintos de {a.size}"
        if paso not in ("proyectar", "media", "suma"):
            assert np.allclose(leer_escala(dos("f_" + paso, f))[:2], leer_escala(dos("p_" + paso, f))[:2], rtol=1e-4), f


@pytest.mark.parametrize("paso,tabla", [("separar", "metadatos"), ("comun", "cajas"), ("suelta", "cajas"), ("mano", "regiones"), ("escala", "escala"), ("medir", "secciones")])
def test_mismas_tablas(dos, paso, tabla):
    a, b = (pd.read_csv(dos(lado + paso, tabla + ".csv")) for lado in ("f_", "p_"))
    if "angulo" in a:                                          # 0 y 180 grados son el mismo, y en un círculo no significa nada
        giro = (a.pop("angulo") - b.pop("angulo") + 90) % 180 - 90
        assert (giro.abs()[b.A > 1.02 * b.B] < 0.1).all()
    pd.testing.assert_frame_equal(a, b, check_dtype=False, atol=1.5e-3, rtol=1e-5)
