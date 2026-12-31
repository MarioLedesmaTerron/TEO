"""Cómo se declara una función TEO: su tipo, el texto de cada parámetro y las comprobaciones comunes."""
import inspect
import os
from typing import Literal, NewType, get_args, get_origin

Carpeta, Archivo = NewType("Carpeta", str), NewType("Archivo", str)
FUNCIONES = {}


def funcion(tipo, **etiquetas):
    """Apunta una función con su tipo y el texto de cada parámetro. El formulario de la app sale de aquí."""
    def apunta(f):
        f.tipo, f.etiquetas = tipo, etiquetas
        FUNCIONES[f.__name__] = f
        return f
    return apunta


def parametros(f):
    """[{nombre, etiqueta, clase, opciones, defecto}] en orden; sin 'defecto' es obligatorio."""
    r = []
    for p in inspect.signature(f).parameters.values():
        a = p.annotation
        elige = get_origin(a) is Literal
        d = {"nombre": p.name, "etiqueta": f.etiquetas[p.name], "clase": "elegir" if elige else {Carpeta: "carpeta", Archivo: "archivo", int: "entero", float: "numero", bool: "si_no", str: "texto"}[a]}
        if elige:
            d["opciones"] = list(get_args(a))
        if p.default is not p.empty:
            d["defecto"] = p.default
        r.append(d)
    return r


def preparar(nombre, valores):
    """Comprueba y convierte valores de texto, como llegan de la terminal o de la app. Solo devuelve los que se han dado."""
    if nombre not in FUNCIONES:
        raise ValueError(f"no existe la función {nombre}; hay: {', '.join(FUNCIONES)}")
    listos, P = {}, parametros(FUNCIONES[nombre])
    sobran = set(valores) - {p["nombre"] for p in P}
    if sobran:
        raise ValueError(f"{nombre} no tiene el parámetro {', '.join(sorted(sobran))}")
    for p in P:
        v = valores.get(p["nombre"])
        if v is None or (str(v).strip() == "" and p["clase"] != "texto"):
            if "defecto" not in p:
                raise ValueError(f"falta: {p['etiqueta']}")
            continue
        if p["clase"] in ("entero", "numero"):
            try:
                v = float(str(v).replace(",", "."))
            except ValueError:
                raise ValueError(f"{p['etiqueta']}: '{v}' no es un número") from None
            if not 0 <= v < 1e9 or (p["clase"] == "entero" and v != int(v)):
                raise ValueError(f"{p['etiqueta']}: tiene que ser un número{' entero' if p['clase'] == 'entero' else ''} de 0 en adelante")
            v = int(v) if p["clase"] == "entero" else v
        elif p["clase"] == "si_no":
            v = v if isinstance(v, bool) else str(v).lower() in ("true", "1", "si", "sí")
        elif p["clase"] == "elegir" and v not in p["opciones"]:
            raise ValueError(f"{p['etiqueta']}: elige entre {', '.join(p['opciones'])}")
        listos[p["nombre"]] = v
    return listos


def llamar(nombre, valores):
    v = preparar(nombre, valores)
    return FUNCIONES[nombre](**v)


def imagenes(carpeta, contiene=""):
    """TIFF de una carpeta, por orden alfabético, sin las proyecciones que genera Proyectar."""
    if not os.path.isdir(carpeta):
        raise ValueError(f"no existe la carpeta {carpeta}")
    r = [f for f in sorted(os.listdir(carpeta), key=lambda f: (f.lower(), f)) if f.lower().endswith((".tif", ".tiff")) and not f.lower().startswith("proyeccion_") and contiene in f]
    if not r:
        raise ValueError(f"no hay ningún TIFF que analizar en {carpeta}")
    return r


def sin_extension(f):
    return os.path.splitext(os.path.basename(f))[0]


def destino(entrada, salida):
    """Prepara la carpeta de salida; si es la de entrada, para."""
    if os.path.normcase(os.path.realpath(entrada)) == os.path.normcase(os.path.realpath(salida)):
        raise ValueError("guarda en otra carpeta: aquí pisarías los originales")
    os.makedirs(salida, exist_ok=True)


def canal_de(img, canal, nombre):
    """Canal contado desde 1 -> índice, comprobando que existe."""
    if not 1 <= canal <= img.shape[1]:
        raise ValueError(f"{nombre} tiene {img.shape[1]} canales (se cuentan desde 1) y se pide el {canal}")
    return canal - 1
