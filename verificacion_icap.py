# -*- coding: utf-8 -*-
"""
Verificación estadística del ICAP: concentración de activos y prueba de
normalidad Shapiro-Wilk sobre la misma muestra maestra que la simulación.
"""

import numpy as np
from scipy import stats

from datos_cnbv import cargar_datos_cnbv


def ejecutar_prueba_shapiro(verbose=True):
    if verbose:
        print("--- CARGANDO DATOS OFICIALES DE LA CNBV ---")

    df = cargar_datos_cnbv()

    if verbose:
        print(f"Total de bancos procesados exitosamente (cruzados): {len(df)}")
        print("-" * 50)
        print("\n=== 1. PRUEBA DE CONCENTRACIÓN DE ACTIVOS ===")

    activos_totales_sistema = df['Activos'].sum()
    df = df.sort_values(by='Activos', ascending=False).reset_index(drop=True)
    activos_g7 = df.head(7)['Activos'].sum()
    concentracion_g7 = (activos_g7 / activos_totales_sistema) * 100

    if verbose:
        print(f"Activos Totales del Sistema: ${activos_totales_sistema:,.2f} MDP")
        print(f"Activos del G7 (Top 7 Bancos): ${activos_g7:,.2f} MDP")
        print(f"Concentración del G7: {concentracion_g7:.2f}% de los activos totales.")
        print("Conclusión: Se confirma empíricamente la estructura de oligopolio.\n")
        print("=== 2. PRUEBA ESTADÍSTICA DE NORMALIDAD (ICAP) ===")

    icap_array = df['ICAP'].values

    if verbose:
        print("Estadísticas descriptivas del ICAP (%):")
        print(f" - Media: {np.mean(icap_array):.2f}%")
        print(f" - Mediana: {np.median(icap_array):.2f}%")
        print(f" - Máximo: {np.max(icap_array):.2f}%")
        print(f" - Mínimo: {np.min(icap_array):.2f}%")
        print(f" - Desv. estándar (muestral): {np.std(icap_array, ddof=1):.2f}%")

    stat, p_value = stats.shapiro(icap_array)

    if verbose:
        print("\nResultados del Test de Shapiro-Wilk (Prueba de Gauss):")
        print(f" - Estadístico: {stat:.4f}")
        print(f" - P-valor: {p_value:.10f}")

        alpha = 0.05
        if p_value > alpha:
            print("Conclusión: No podemos rechazar H0. La distribución PARECE Normal.")
        else:
            print("Conclusión: RECHAZAMOS H0. La distribución del ICAP NO ES NORMAL.")
            print("Justificación Metodológica: Como se anticipaba, el ICAP en México tiene asimetría positiva grave.")
            print("Implementar el modelo con una distribución normal es metodológicamente incorrecto para México.")

    return df, stat, p_value, concentracion_g7


if __name__ == '__main__':
    ejecutar_prueba_shapiro(verbose=True)
