"""La app: un servidor en esta misma máquina y una página. Solo biblioteca estándar.

El análisis corre como proceso aparte con `python -m teo proyecto.yaml salida`, el mismo comando que sin app:
se puede parar, y lo que sale de la app se repite igual desde la terminal.
"""
import base64
import io
import json
import logging
import mimetypes
import os
import re
import secrets
import shutil
import string
import subprocess
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from urllib.parse import parse_qs, urlparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from .. import estilo
from ..funcion import imagenes, llamar, parametros, preparar
from ..funciones import FUNCIONES
from ..imagen.abrir import leer, leer_escala
from ..imagen.dibujar import control
from ..imagen.limpiar import limpiar
from ..imagen.proyectar import proyectar
from ..imagen.recortar import apuntar_region, clave as clave_region, leer_regiones
from ..imagen.segmentar import segmentar_cellpose, segmentar_umbral
from ..tabla import TABLAS, _columna, _formato, archivos, completar, leer_config, leer_objetos, leer_tabla, proponer, registro
from . import ejemplo
from .formulario import a_config, a_formulario

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
IMAGENES = (".tif", ".tiff")
CASA = os.environ.get("TEO_SALIDA") or os.path.join(os.path.expanduser("~"), "teo_resultados")


class App:
    def __init__(self):
        self.proceso, self.salida, self.destino, self.lineas, self.parado = None, None, None, [], False
        self.cerrojo = threading.Lock()

    # ---------- datos ----------
    def inicio(self, _):
        hechos = []
        if os.path.isdir(CASA):
            for d in os.scandir(CASA):
                f = os.path.join(d.path, "instantes.csv")
                if d.is_dir() and os.path.isfile(f):
                    hechos.append((os.path.getmtime(f), d))
        hechos = sorted(hechos, key=lambda h: -h[0])[:12]
        return {"casa": CASA, "cellpose": find_spec("cellpose") is not None,
                "hechos": [{"ruta": d.path, "nombre": d.name, "fecha": pd.Timestamp.fromtimestamp(t).strftime("%d/%m/%Y %H:%M")} for t, d in hechos]}

    def carpeta(self, p):
        ruta = p.get("ruta") or os.path.expanduser("~")
        if ruta == "/" and os.name == "nt":
            return {"ruta": "/", "padre": None, "carpetas": [f"{u}:\\" for u in string.ascii_uppercase if os.path.exists(f"{u}:\\")], "archivos": []}
        ruta = os.path.abspath(ruta)
        while not os.path.isdir(ruta):                  # un archivo, o una ruta que no existe: la carpeta real más cercana
            arriba = os.path.dirname(ruta)
            ruta = arriba if arriba != ruta else os.path.expanduser("~")
        dirs, arch = [], []
        try:
            for e in os.scandir(ruta):
                if e.name.startswith((".", "$")):
                    continue
                if e.is_dir():
                    dirs.append(e.name)
                elif e.name.lower().endswith(TABLAS + IMAGENES + (".yaml", ".yml")):
                    arch.append(e.name)
        except OSError as e:
            raise ValueError(f"no se puede abrir la carpeta: {e.strerror}") from e
        padre = os.path.dirname(ruta)
        return {"ruta": ruta, "sep": os.sep, "padre": padre if padre != ruta else ("/" if os.name == "nt" else None),
                "carpetas": sorted(dirs, key=str.lower), "archivos": sorted(arch, key=str.lower)[:2000]}

    def mirar(self, p):
        """Qué hay en una ruta: columnas con ejemplos y una propuesta, o forma de las imágenes."""
        ruta = p["ruta"]
        if ruta.lower().endswith((".yaml", ".yml")):
            f = a_formulario(leer_config(ruta))
            return {**self.mirar({"ruta": f["ruta"], "fuente": f["fuente"]}), "formulario": f}
        if all(os.path.isfile(os.path.join(ruta, f)) for f in ("proyecto.yaml", "instantes.csv")):
            return {"resultado": ruta}
        fuente = p.get("fuente")
        if not fuente:
            nombres = os.listdir(ruta) if os.path.isdir(ruta) else [ruta]
            fuente = "imagenes" if any(n.lower().endswith(IMAGENES) for n in nombres) else "tabla"
        lista = archivos(ruta, IMAGENES if fuente == "imagenes" else TABLAS)
        r = {"fuente": fuente, "ruta": ruta, "n_archivos": len(lista), "archivos": [os.path.basename(f) for f in lista[:200]]}
        if fuente == "imagenes":
            import tifffile
            with tifffile.TiffFile(lista[0]) as t:
                s = t.series[0]
                r.update(forma=list(s.shape), ejes=s.axes)
            dxy, dz, _, unidad = leer_escala(lista[0])
            r["escala"] = [round(dxy, 5), round(dxy, 5), round(dz, 5)] if unidad == "um" else None
            return r
        d = leer_tabla(lista[0], filas=200)
        if len(d.columns) < 4:
            raise ValueError("no parece una tabla de objetos: hacen falta al menos las columnas x, y, z")
        r["columnas"] = [{"nombre": str(k), "numero": bool(pd.api.types.is_numeric_dtype(d[k])), "ejemplos": [str(v) for v in d[k].dropna().unique()[:3]]} for k in d]
        r["n_columnas"] = len(pd.read_csv(lista[0], nrows=0, **_formato(lista[0])).columns) if not lista[0].lower().endswith(".xlsx") else len(d.columns)
        r["propuesta"] = proponer([k for k in d if k != "archivo"])
        return r

    # ---------- comprobar ----------
    def comprobar(self, f):
        """Lee los datos como lo hará el análisis y devuelve el diseño: cuántas muestras hay en cada condición y tiempo."""
        c = completar(a_config(f))
        avisos = _Avisos()
        registro.addHandler(avisos)
        try:
            if c.get("imagenes"):
                d = pd.DataFrame({"archivo": [os.path.splitext(os.path.basename(a))[0] for a in archivos(c["imagenes"]["ruta"], IMAGENES)]})
                n = pd.DataFrame({"muestra": _columna(d, c.get("muestra") or "archivo").astype(str)})
                t = (c.get("tiempo") or {}).get("de")
                del_nombre = t and "archivo" in (t, t.get("columna") if isinstance(t, dict) else None)
                n["t"] = (pd.to_numeric(_columna(d, t), errors="coerce") - c["tiempo"].get("cero", 0)) * c["tiempo"].get("factor", 1) if del_nombre else 0.0
                n["condicion"] = _columna(d, c["condicion"]).astype("string").fillna("sin condición") if c.get("condicion") else "todas"
                n["bloque"] = _columna(d, c["bloque"]).astype(str) if c.get("bloque") else "único"
                objetos = None
            else:
                n = leer_objetos(c)
                objetos = len(n)
        finally:
            registro.removeHandler(avisos)
        m = n.drop_duplicates(["muestra", "t"])
        tabla = m.pivot_table(index="t", columns="condicion", values="muestra", aggfunc="nunique", fill_value=0)
        return {"objetos": objetos, "muestras": int(m.muestra.nunique()), "instantes": len(m), "bloques": sorted(m.bloque.unique()), "avisos": avisos.lineas,
                "condiciones": [str(k) for k in tabla.columns], "tiempos": [float(t) for t in tabla.index], "cuenta": tabla.to_numpy().tolist(),
                "ejemplos": sorted(m.muestra.unique())[:5]}

    def probar(self, f):
        """Segmenta unos planos centrales de una imagen, para ajustar los parámetros antes de lanzarlo todo."""
        i = completar(a_config(f))["imagenes"]
        lista = archivos(i["ruta"], IMAGENES)
        k = int(f.get("cual") or 0) % len(lista)
        img = leer(lista[k], i.get("ejes"))
        if not 1 <= i.get("canal", 1) <= img.shape[1]:
            raise ValueError(f"la imagen tiene {img.shape[1]} canales, que se cuentan desde 1")
        if not i.get("escala_um"):
            raise ValueError("falta la escala: micras por píxel en x, y, z")
        vol = img[0, i.get("canal", 1) - 1]
        m = len(vol) // 2
        vol = vol[max(m - 2, 0):m + 3]
        base = limpiar(vol, i["limpiar"]) if i.get("limpiar") else vol
        E = segmentar_cellpose(base, i.get("modelo"), i.get("diametro")) if i.get("metodo") == "cellpose" else segmentar_umbral(base, i.get("radio", 6))
        por_plano = [len(np.unique(e[e > 0])) for e in E]
        areas = np.concatenate([np.bincount(e.ravel())[1:] for e in E] or [[]])
        areas = areas[areas > 0]
        with self.cerrojo, tempfile.TemporaryDirectory() as tmp:
            ruta = os.path.join(tmp, "c.png")
            control(vol, E, ruta, i["escala_um"][0], i["escala_um"][2])
            with open(ruta, "rb") as g:
                png = base64.b64encode(g.read()).decode()
        return {"imagen": png, "archivo": os.path.basename(lista[k]), "por_plano": por_plano, "de": len(lista),
                "diametro_um": round(float(2 * np.sqrt(np.median(areas) / np.pi) * i["escala_um"][0]), 2) if len(areas) else None}

    def ejemplo(self, p):
        carpeta = os.path.join(CASA, "datos_de_ejemplo")
        os.makedirs(carpeta, exist_ok=True)
        f = {"tabla": ejemplo.tabla, "imagenes": ejemplo.imagenes}[p["cual"]](carpeta)
        return {**self.mirar({"ruta": f["ruta"], "fuente": f["fuente"]}), "formulario": f}

    # ---------- funciones TEO ----------
    def funciones(self, _):
        return {"funciones": [{"nombre": n, "tipo": f.tipo, "hace": f.__doc__.split("\n")[0], "parametros": parametros(f), "ensayo": f.tipo in ("Limpiar", "Segmentar")} for n, f in FUNCIONES.items()]}

    def lanzar(self, p):
        """Una función TEO sobre una carpeta entera: el mismo comando que desde la terminal."""
        v = preparar(p["nombre"], p["valores"])
        for q in parametros(FUNCIONES[p["nombre"]]):
            if q["clase"] in ("carpeta", "archivo"):
                if not os.path.isabs(v[q["nombre"]]):
                    raise ValueError(f"{q['etiqueta']}: escribe la ruta completa")
                if q["nombre"] != "salida" and not os.path.exists(v[q["nombre"]]):
                    raise ValueError(f"{q['etiqueta']}: no existe {v[q['nombre']]}")
        with self.cerrojo:
            self._libre()
            self._lanzar([p["nombre"], *(f"{k}={x}" for k, x in v.items())], v["salida"])
        return {"salida": v["salida"]}

    def ver(self, p):
        """Una imagen de una carpeta, como PNG: un plano, o la proyección máxima XY o XZ."""
        carpeta, k, vista, contiene = p["carpeta"], int(p.get("indice") or 0), p.get("vista") or "XY", p.get("contiene") or ""
        if p.get("nombre"):
            lista = [p["nombre"]] if os.path.isfile(os.path.join(carpeta, os.path.basename(p["nombre"]))) else []
            if not lista:
                raise ValueError(f"no está {p['nombre']}")
        else:
            lista = [carpeta] if os.path.isfile(carpeta) else imagenes(carpeta, contiene)
        k = min(max(k, 0), len(lista) - 1)
        ruta = carpeta if os.path.isfile(carpeta) else os.path.join(carpeta, os.path.basename(lista[k]))
        img = leer(ruta, sin_cargar=True)
        nt, nc, nz, h, w = img.shape
        t, c = min(max(int(p.get("t") or 1), 1), nt), int(p.get("canal") or 1)
        if not 1 <= c <= nc:
            c = 1
        z = min(max(int(p.get("z") or nz // 2 + 1), 1), nz)
        vol = img[t - 1, c - 1]
        q = np.asarray(vol[z - 1] if vista == "plano" else proyectar(vol, vista), float)
        lo, hi = np.percentile(q, [0.2, 99.8])
        with io.BytesIO() as b:
            plt.imsave(b, q, cmap="gray", vmin=lo, vmax=hi if hi > lo else max(q.max(), lo + 1), format="png")
            png = base64.b64encode(b.getvalue()).decode()
        dxy, dz = leer_escala(ruta)[:2]
        nombre = os.path.basename(ruta)
        return {"imagen": png, "nombre": nombre, "clave": clave_region(os.path.splitext(nombre)[0], contiene), "indice": k, "n": len(lista), "alto": q.shape[0], "ancho": q.shape[1],
                "tiempos": nt, "canales": nc, "planos": nz, "t": t, "canal": c, "z": z, "aspecto": dz / dxy}

    def ensayar(self, p):
        """La función sobre una sola imagen, en una carpeta temporal, para ajustar los parámetros."""
        v, vista = preparar(p["nombre"], p["valores"] | {"salida": "x"}), p["ver"]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            a, b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
            os.makedirs(a)
            uno = self.ver({**vista, "carpeta": v["entrada"]})["nombre"]
            shutil.copy(os.path.join(v["entrada"], uno), a)
            llamar(p["nombre"], v | {"entrada": a, "salida": b})
            return self.ver({**vista, "carpeta": b, "nombre": os.path.splitext(uno)[0] + ".tif"})

    def regiones(self, p):
        f = os.path.join(p["salida"], "regiones.csv")
        return {"hechas": [[r[0], r[1]] for r in leer_regiones(f)] if os.path.isfile(f) else []}

    def region(self, p):
        if not os.path.isabs(p.get("salida") or ""):
            raise ValueError("Guardar regiones.csv en: escribe la ruta completa")
        return {"archivo": apuntar_region(p["salida"], p["imagen"], p["vista"], p["borrar"], p["puntos"])}

    def salidas(self, p):
        """Qué ha dejado una función en su carpeta."""
        n = sorted(os.listdir(p["carpeta"]))
        return {"tablas": [f for f in n if f.endswith(".csv")], "imagenes": sum(f.lower().endswith(IMAGENES) for f in n), "proyecciones": [f for f in n if f.startswith("proyeccion_")]}

    # ---------- analizar ----------
    def analizar(self, f):
        c = completar(a_config(f))
        with self.cerrojo:
            self._libre()
            base = f.get("salida") or os.path.join(CASA, re.sub(r"[^\w\- ]+", "", c.get("nombre", "")).strip().replace(" ", "_") or "analisis")
            salida, k = base, 2
            while os.path.isdir(salida) and os.listdir(salida):      # nunca se escribe encima de otro resultado
                salida, k = f"{base}_{k}", k + 1
            os.makedirs(salida, exist_ok=True)
            proyecto = os.path.join(salida, "proyecto.yaml")
            with open(proyecto, "w", encoding="utf8") as g:
                yaml.safe_dump(c, g, allow_unicode=True, sort_keys=False)
            self.salida = salida
            self._lanzar([proyecto, salida], salida)
        return {"salida": salida}

    def _libre(self):
        if self.proceso and self.proceso.poll() is None:
            raise ValueError("ya hay un trabajo en marcha: espera a que termine o páralo")

    def _lanzar(self, que, destino):
        self.destino, self.lineas, self.parado = destino, [], False
        self.proceso = subprocess.Popen([sys.executable, "-m", "teo", *que], cwd=RAIZ, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace",
                                        env={**os.environ, "PYTHONIOENCODING": "utf8", "PYTHONUNBUFFERED": "1"},
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._leer, args=(self.proceso, self.lineas), daemon=True).start()

    @staticmethod
    def _leer(proceso, lineas):
        for linea in proceso.stdout:
            lineas.append(linea.rstrip())

    def estado(self, _):
        codigo = self.proceso.poll() if self.proceso else None
        return {"corriendo": self.proceso is not None and codigo is None, "ok": codigo == 0, "parado": self.parado, "lineas": self.lineas[-400:], "salida": self.destino}

    def parar(self, _):
        if self.proceso and self.proceso.poll() is None:
            self.parado = True
            self.proceso.terminate()
        return {}

    # ---------- resultados ----------
    def resultado(self, p):
        carpeta = os.path.abspath(p.get("ruta") or self.salida or "")
        if not all(os.path.isfile(os.path.join(carpeta, f)) for f in ("proyecto.yaml", "instantes.csv")):
            raise ValueError("esa carpeta no tiene un análisis terminado")
        self.salida = carpeta
        with open(os.path.join(carpeta, "proyecto.yaml"), encoding="utf8") as g:
            c = yaml.safe_load(g)
        estilo.objeto = c.get("objeto", "objetos")
        lee = lambda f, **k: json.loads(pd.read_csv(os.path.join(carpeta, f), **k).to_json(orient="split", index=False)) if os.path.isfile(os.path.join(carpeta, f)) else None
        texto = {k: str for k in ("muestra", "condicion", "bloque", "referencia")}
        inst = lee("instantes.csv", dtype=texto, keep_default_na=True)
        nombres = sorted(os.listdir(carpeta))
        return {"ruta": carpeta, "proyecto": {k: c.get(k) for k in ("nombre", "tipo", "unidad_tiempo", "referencia", "objeto")}, "instantes": inst,
                "comparaciones": lee("comparaciones.csv", dtype=texto), "nombres": {k: estilo.nombre(k) for k in inst["columns"]},
                "colores": estilo.COLORES,
                "titulos": {f: "Quimógrafo: " + estilo.nombre(f[11:-4]) for f in nombres if f.startswith("quimografo_")}, "figuras": [f for f in nombres if f.endswith(".png")], "tablas": [f for f in nombres if f.endswith(".csv")]}

    def tabla(self, p):
        ruta = os.path.join(p["carpeta"], os.path.basename(p["nombre"])) if p.get("carpeta") else self.archivo(p["nombre"])
        if not ruta.endswith((".csv", ".csv.gz")):
            raise ValueError("solo se enseñan tablas .csv")
        d = pd.read_csv(ruta, nrows=300)
        return {**json.loads(d.to_json(orient="split", index=False)), "cortada": len(d) == 300}

    def archivo(self, nombre):
        """Solo archivos sueltos de la carpeta del resultado abierto."""
        if not self.salida or nombre != os.path.basename(nombre) or not nombre.endswith((".png", ".csv", ".yaml", ".csv.gz")):
            raise ValueError("archivo no disponible")
        ruta = os.path.join(self.salida, nombre)
        if not os.path.isfile(ruta):
            raise ValueError("archivo no disponible")
        return ruta

    def abrir_carpeta(self, p):
        carpeta = p.get("carpeta") or self.salida
        if not carpeta or not os.path.isdir(carpeta):
            raise ValueError("no hay ninguna carpeta que abrir")
        if os.name == "nt":
            os.startfile(carpeta)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", carpeta])
        return {}


ACCIONES = {"inicio", "carpeta", "mirar", "comprobar", "probar", "ejemplo", "analizar", "estado", "parar", "resultado", "tabla", "abrir_carpeta",
            "funciones", "lanzar", "ver", "ensayar", "regiones", "region", "salidas"}


class _Avisos(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.lineas = []

    def emit(self, r):
        self.lineas.append(r.getMessage())


def crear(puerto=0):
    """(servidor, dirección). Cada arranque tiene su clave: otra página abierta en el navegador no puede dar órdenes a la app."""
    app, clave = App(), secrets.token_urlsafe(16)

    class Peticion(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _responder(self, cuerpo, tipo="application/json; charset=utf-8", codigo=200):
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(cuerpo)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(cuerpo)

        def _json(self, d, codigo=200):
            self._responder(json.dumps(d, ensure_ascii=False).encode(), codigo=codigo)

        def _permitido(self, dada):
            p = self.server.server_address[1]
            return self.headers.get("Host") in (f"127.0.0.1:{p}", f"localhost:{p}") and secrets.compare_digest((dada or "").encode(), clave.encode())

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if not self._permitido(q.get("k")):
                return self._responder("Abre la app con la dirección que aparece en la terminal.".encode(), "text/plain; charset=utf-8", 403)
            if u.path == "/":
                with open(os.path.join(AQUI, "pagina.html"), "rb") as f:
                    return self._responder(f.read(), "text/html; charset=utf-8")
            if u.path == "/archivo":
                try:
                    with open(app.archivo(q.get("nombre", "")), "rb") as f:
                        return self._responder(f.read(), mimetypes.guess_type(q["nombre"])[0] or "application/octet-stream")
                except (ValueError, OSError):
                    pass
            self._responder(b"", "text/plain", 404)

        def do_POST(self):
            accion = self.path.removeprefix("/api/")
            if not self._permitido(self.headers.get("X-Clave")):
                return self._json({"error": "sin permiso"}, 403)
            if accion not in ACCIONES:
                return self._json({"error": "no existe"}, 404)
            try:
                p = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                self._json(getattr(app, accion)(p))
            except (ValueError, OSError, KeyError, re.error, yaml.YAMLError) as e:
                self._json({"error": f"falta el dato {e}" if isinstance(e, KeyError) else str(e)}, 400)
            except Exception as e:
                logging.getLogger("teo").exception("fallo en %s", accion)
                self._json({"error": f"fallo interno ({type(e).__name__}): {e}"}, 500)

    servidor = ThreadingHTTPServer(("127.0.0.1", puerto), Peticion)
    servidor.app = app
    return servidor, f"http://127.0.0.1:{servidor.server_address[1]}/?k={clave}"


def abrir(navegador=True):
    servidor, direccion = crear()
    print(f"TEO está abierta en {direccion}\nPara cerrarla: Ctrl+C en esta ventana.", flush=True)
    if navegador:
        webbrowser.open(direccion)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        servidor.app.parar({})
        servidor.server_close()
