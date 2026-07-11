# -*- coding: utf-8 -*-
"""
Genera los archivos de coordenadas TikZ/pgfplots de las figuras del ICAP del
artículo (densidad KDE vs normal, y ECDF vs CDF normal) a partir de los
datos maestros de la CNBV. Cierra la cadena de reproducibilidad: antes estos
archivos no tenían script generador.
"""

import os

import numpy as np
from scipy import stats

from datos_cnbv import cargar_datos_cnbv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
X_MIN, X_MAX, N_PUNTOS = 0.0, 300.0, 100


def _coords(xs, ys, dec_y=6):
    return ' '.join(f"({x:.2f}, {y:.{dec_y}f})" for x, y in zip(xs, ys))


def generar_tikz_icap(verbose=True, out_dir=None):
    if out_dir is None:
        out_dir = os.path.join(BASE_DIR, '..', 'mixbal')
        if not os.path.isdir(out_dir):
            out_dir = BASE_DIR

    df = cargar_datos_cnbv()
    icap = df['ICAP'].values
    media, de = np.mean(icap), np.std(icap, ddof=1)
    xs = np.linspace(X_MIN, X_MAX, N_PUNTOS)

    # --- Figura de densidades: KDE empírica vs normal teórica ---
    kde = stats.gaussian_kde(icap)
    contenido_pdf = (
        "% KDE\n"
        "\\addplot[color=blue, thick] coordinates {\n"
        f"{_coords(xs, kde(xs))} \n"
        "};\n\n"
        "% Normal PDF\n"
        "\\addplot[color=red, thick, dashed] coordinates {\n"
        f"{_coords(xs, stats.norm.pdf(xs, media, de))} \n"
        "};\n"
    )

    # --- Figura de acumuladas: CDF normal teórica vs ECDF ---
    icap_orden = np.sort(icap)
    n = len(icap_orden)
    ecdf_y = np.arange(1, n + 1) / n
    contenido_cdf = (
        "% Normal CDF\n"
        "\\addplot[color=red, thick, dashed] coordinates {\n"
        f"{_coords(xs, stats.norm.cdf(xs, media, de))} \n"
        "};\n\n"
        "% ECDF\n"
        "\\addplot[color=blue, thick, const plot] coordinates {\n"
        f"{_coords(icap_orden, ecdf_y, dec_y=4)} \n"
        "};\n"
    )

    rutas = []
    for nombre, contenido in (('tikz_icap_pdf.tex', contenido_pdf),
                              ('tikz_icap_cdf.tex', contenido_cdf)):
        ruta = os.path.join(out_dir, nombre)
        with open(ruta, 'w') as f:
            f.write(contenido)
        rutas.append(ruta)
        if verbose:
            print(f"Generado: {ruta}")

    if verbose:
        print(f"Parámetros de la normal de referencia: media={media:.2f}, DE={de:.2f} (N={n})")

    return rutas


if __name__ == '__main__':
    generar_tikz_icap(verbose=True)
