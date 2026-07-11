# -*- coding: utf-8 -*-
"""
Análisis de sensibilidad del modelo de contagio.

Varía los parámetros estructurales (k de Barabási-Albert, periodos
infecciosos T, tamaño de mercado m) y añade dos contrafactuales de
falsabilidad para la hipótesis TBTF:

- 'calibración por activos': los hubs de la red se asignan a los bancos más
  grandes por activos (mundo donde el tamaño determina la posición).
- 'transmisión por tamaño': la presión de contagio se pondera por la
  participación de activos del banco caído en lugar de su cuota de
  endeudamiento (mundo donde el daño es proporcional al tamaño). Sirve como
  chequeo de potencia: si el marco recupera TBTF cuando la transmisión es
  por tamaño, el hallazgo TCTF del modelo base no está predeterminado.

Cada configuración corre con la misma semilla canónica; los resultados se
guardan datados en datos/corridas/.
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd

from simulacion import (RUNS_DIR, SEMILLA_CANONICA, cargar_y_preparar_datos,
                        ejecutar_experimento, regresion_ols)

SIMS_SENSIBILIDAD = 2000

CONFIGS = [
    ('base (k=4, T=3, m=1)', {}),
    ('k=2', {'k': 2}),
    ('k=6', {'k': 6}),
    ('T=2', {'t_rec': 2}),
    ('T=4', {'t_rec': 4}),
    ('m=0.5', {'param_m': 0.5}),
    ('m=1.5', {'param_m': 1.5}),
    ('calibración por activos', {'col_calibracion': 'Activos'}),
    ('transmisión por tamaño (mundo TBTF)',
     {'col_cuota': 'Cuota_Activos', 'col_calibracion': 'Activos'}),
]


def ejecutar_sensibilidad(simulaciones=SIMS_SENSIBILIDAD, semilla=SEMILLA_CANONICA,
                          verbose=True, output_dir=None):
    df, N = cargar_y_preparar_datos()
    df['Cuota_Activos'] = df['Activos'] / df['Activos'].sum()

    filas = []
    for etiqueta, kwargs in CONFIGS:
        if verbose:
            print(f"\n=== Configuración: {etiqueta} ({simulaciones} simulaciones) ===")
        impactos, grados = ejecutar_experimento(
            'calibrado', df, N, simulaciones=simulaciones, semilla=semilla,
            verbose=False, **kwargs)

        res = pd.DataFrame({
            'Impacto': impactos.mean(axis=0),
            'Activos': df['Activos'].values,
            'Conexiones': grados.mean(axis=0),
        })
        modelo = regresion_ols(res['Impacto'], [res['Activos'], res['Conexiones']],
                               etiqueta, verbose=False)
        top1 = df.loc[res['Impacto'].idxmax(), 'Banco_EF']
        fila = {
            'configuracion': etiqueta,
            'coef_activos': modelo.params['Activos'],
            'p_activos': modelo.pvalues['Activos'],
            'coef_conexiones': modelo.params['Conexiones'],
            'p_conexiones': modelo.pvalues['Conexiones'],
            'R2': modelo.rsquared,
            'impacto_medio_MDP': res['Impacto'].mean(),
            'banco_top1': top1,
            'dominante': 'Conexiones' if abs(modelo.params['Conexiones']) > abs(modelo.params['Activos']) else 'Activos',
        }
        filas.append(fila)
        if verbose:
            print(f"  coef. activos = {fila['coef_activos']:+.3f} (p={fila['p_activos']:.3g}) | "
                  f"coef. conexiones = {fila['coef_conexiones']:+.3f} (p={fila['p_conexiones']:.3g}) | "
                  f"R2 = {fila['R2']:.3f} | dominante: {fila['dominante']} | top-1: {top1}")

    tabla = pd.DataFrame(filas)

    output_dir = output_dir or RUNS_DIR
    os.makedirs(output_dir, exist_ok=True)
    fecha = datetime.now().strftime('%Y-%m-%d')
    ruta = os.path.join(output_dir, f"sensibilidad_s{semilla}_n{simulaciones}_{fecha}.csv")
    tabla.to_csv(ruta, index=False)
    if verbose:
        print(f"\nTabla de sensibilidad guardada en '{ruta}'")
        print(tabla.to_string(index=False))

    return tabla


if __name__ == '__main__':
    ejecutar_sensibilidad(verbose=True)
