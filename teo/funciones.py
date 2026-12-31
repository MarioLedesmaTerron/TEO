"""Las funciones TEO. Cada una está dos veces, con el mismo nombre, los mismos parámetros y el mismo resultado:

aquí, en Python, que es lo que usa la app      y en fiji/TEO/<Nombre>.ijm, para usarla en Fiji.

Todas trabajan de carpeta a carpeta y nunca escriben encima de los originales. Canales y tiempos se cuentan desde 1, como en Fiji;
las coordenadas de las tablas (x, y, z) son píxeles y planos contados desde 0.
"""
from .funcion import FUNCIONES, llamar, parametros  # noqa: F401
from .imagen import abrir, recortar, limpiar, segmentar, escala, medir, proyectar, dibujar  # noqa: F401  cada módulo apunta las suyas

globals().update(FUNCIONES)      # from teo.funciones import Limpiar
