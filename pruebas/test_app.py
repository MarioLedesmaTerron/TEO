"""La app sin navegador: formulario, permisos y un recorrido completo por HTTP."""
import glob
import json
import os
import threading
import time
import urllib.error
import urllib.request
import numpy as np
import pandas as pd
import pytest
import yaml
from teo.app import servidor as sv
from teo.app.formulario import a_config, a_formulario
from teo.imagen.abrir import guardar, leer

EJEMPLOS = glob.glob(os.path.join(os.path.dirname(__file__), "..", "ejemplos", "*.yaml"))


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(sv, "CASA", str(tmp_path / "casa"))
    s, url = sv.crear()
    threading.Thread(target=s.serve_forever, daemon=True).start()
    base, clave = url.split("/?k=")

    def pide(ruta, datos=None, k=clave, host=None):
        c = {"X-Clave": k} | ({"Host": host} if host else {})
        r = urllib.request.Request(base + ruta, data=None if datos is None else json.dumps(datos).encode(), headers=c)
        try:
            with urllib.request.urlopen(r, timeout=60) as x:
                return x.status, x.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
    pide.api = lambda accion, datos=None, **o: (lambda r: (r[0], json.loads(r[1])))(pide("/api/" + accion, datos or {}, **o))
    pide.clave = clave
    yield pide
    s.app.parar({})
    s.shutdown()
    s.server_close()


@pytest.mark.parametrize("ruta", EJEMPLOS, ids=os.path.basename)
def test_el_formulario_no_pierde_nada(ruta):
    with open(ruta, encoding="utf8") as f:
        c = yaml.safe_load(f)
    assert a_config(a_formulario(c)) == c


def test_formulario_con_imagenes_y_errores():
    c = {"tipo": "fijadas", "imagenes": {"ruta": "r", "escala_um": [0.5, 0.5, 1], "canal": 1, "radio": 6, "raro": 3, "senales": {"a": {"canal": 2, "umbral": 5}}}}
    assert a_config(a_formulario(c)) == c
    f = {"tipo": "fijadas", "fuente": "tabla", "ruta": "r", "x": "x", "y": "y", "z": "z"}
    assert a_config(f | {"escala": ["0,5", "0.5", "2"]})["escala_um"] == [0.5, 0.5, 2]
    for malo in ({"escala": ["a", 1, 1]}, {"escala": [1, "", 1]}, {"escala": [0, 1, 1]}, {"z": ""}, {"extra": "- lista"}, {"grupos": [{"nombre": "", "de": "x"}]}):
        with pytest.raises(ValueError):
            a_config(f | malo)


def test_solo_entra_quien_tiene_la_clave(app, tmp_path):
    assert app("/?k=" + app.clave)[0] == 200
    assert app("/")[0] == 403 and app("/?k=otra")[0] == 403
    assert app.api("inicio", k="otra")[0] == 403 and app.api("inicio", host="malo.example")[0] == 403
    assert app.api("__init__")[0] == 404 and app.api("archivo", {"nombre": "x.csv"})[0] == 404
    (tmp_path / "secreto.csv").write_text("a\n1\n")
    for nombre in ("..%2Fsecreto.csv", "secreto.csv", "..%5Csecreto.csv"):
        assert app(f"/archivo?k={app.clave}&nombre={nombre}")[0] == 404


def test_recorrido_completo(app):
    _, d = app.api("ejemplo", {"cual": "tabla"})
    f = d["formulario"]
    assert d["n_columnas"] == 8 and d["propuesta"]["tiempo"] == "frame"
    _, p = app.api("comprobar", f)
    assert p["condiciones"] == ["control", "tratado"] and p["muestras"] == 10 and p["cuenta"] == [[5, 5]] * 8
    salida = app.api("analizar", f)[1]["salida"]
    assert app.api("analizar", f)[0] == 400                  # de uno en uno
    fin = time.time() + 90
    while (e := app.api("estado")[1])["corriendo"] and time.time() < fin:
        time.sleep(0.2)
    assert e["ok"], e["lineas"]
    r = app.api("resultado", {"ruta": salida})[1]
    assert app.api("mirar", {"ruta": salida})[1] == {"resultado": salida}
    assert "trayectorias.png" in r["figuras"] and app(f"/archivo?k={app.clave}&nombre=trayectorias.png")[1][:4] == b"\x89PNG"
    c = pd.DataFrame(r["comparaciones"]["data"], columns=r["comparaciones"]["columns"]).set_index("medida")
    assert c.loc["n", "diferencia"] == pytest.approx(-0.10, abs=0.02)      # 0,05 por frame de 0,5 h
    assert app.api("analizar", f)[1]["salida"] == salida + "_2"                # nunca pisa un resultado
    app.api("parar")
    time.sleep(0.5)
    assert app.api("estado")[1]["parado"]


def test_los_errores_se_explican(app, tmp_path):
    (tmp_path / "corta.csv").write_text("a,b\n1,2\n")
    (tmp_path / "vacia").mkdir()
    assert app.api("carpeta", {"ruta": str(tmp_path / "no" / "existe.csv")})[1]["ruta"] == str(tmp_path)
    for accion, datos, dice in (("mirar", {"ruta": str(tmp_path / "nada.csv")}, "no hay archivos"), ("mirar", {"ruta": str(tmp_path / "corta.csv")}, "x, y, z"),
                                ("mirar", {"ruta": str(tmp_path / "vacia")}, "no hay archivos"), ("mirar", {}, "ruta"), ("resultado", {"ruta": str(tmp_path)}, "análisis terminado")):
        codigo, r = app.api(accion, datos)
        assert codigo == 400 and dice in r["error"], r


def test_funciones_sobre_una_carpeta(app, tmp_path):
    F = {f["nombre"]: f for f in app.api("funciones")[1]["funciones"]}
    assert len(F) == 11 and F["Limpiar"]["parametros"][-1]["defecto"] == 0
    g, crudas = np.random.default_rng(0), str(tmp_path / "crudas")
    os.makedirs(crudas)
    for k in (1, 2):
        img = g.integers(5, 12, (1, 2, 6, 40, 50)).astype(np.uint8)
        img[:, :, 1:5, 10:20, 10 * k:10 * k + 9] = 180
        guardar(os.path.join(crudas, f"im_{k}.tif"), img, 0.5, 2)
    a = app.api("ver", {"carpeta": crudas, "vista": "XZ", "indice": 1})[1]
    assert (a["nombre"], a["n"], a["alto"], a["ancho"], a["canales"], a["aspecto"]) == ("im_2.tif", 2, 6, 50, 2, 4)
    v = {"entrada": crudas, "salida": str(tmp_path / "limpias"), "mediana": "1,5", "saturado": 0}
    assert app.api("ensayar", {"nombre": "Limpiar", "valores": v, "ver": {"indice": 1}})[1]["nombre"] == "im_2.tif" and not os.path.exists(v["salida"])
    assert app.api("lanzar", {"nombre": "Limpiar", "valores": v})[0] == 200
    fin = time.time() + 60
    while (e := app.api("estado")[1])["corriendo"] and time.time() < fin:
        time.sleep(0.1)
    assert e["ok"] and e["lineas"][-1] == "Hecho. Limpiar: 2 imágenes" and app.api("salidas", {"carpeta": e["salida"]})[1]["imagenes"] == 2
    limpia = leer(os.path.join(v["salida"], "im_1.tif"))
    assert limpia[0, 0, 2, 15, 14] > 0 and limpia[0, 0, 2, 35, 45] == 0
    r = {"salida": str(tmp_path / "reg"), "imagen": "im_1", "vista": "XY", "borrar": "fuera", "puntos": [[1, 1], [9.6, 1], [5, 8]]}
    for _ in range(2):                                         # repetir una región la cambia, no la duplica
        app.api("region", r)
    assert app.api("regiones", {"salida": r["salida"]})[1]["hechas"] == [["im_1", "XY"]]
    assert (tmp_path / "reg" / "regiones.csv").read_text().splitlines()[1] == "im_1,XY,fuera,1 1 10 1 5 8"
    for cambio, dice in (({"mediana": "x"}, "no es un número"), ({"mediana": -1}, "de 0 en adelante"), ({"entrada": ""}, "falta"), ({"entrada": "relativa"}, "ruta completa"), ({"fondo": "otro"}, "elige entre"), ({"raro": 1}, "no tiene el parámetro")):
        codigo, e = app.api("lanzar", {"nombre": "Limpiar", "valores": v | cambio})
        assert codigo == 400 and dice in e["error"], e
    assert app.api("region", r | {"puntos": [[1, 1]]})[0] == 400 and app.api("lanzar", {"nombre": "os.system", "valores": {}})[0] == 400
