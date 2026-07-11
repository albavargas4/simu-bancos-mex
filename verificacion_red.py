# -*- coding: utf-8 -*-
"""
Análisis del mercado interbancario (cuotas de endeudamiento e índice HHI)
sobre la misma muestra maestra que alimenta la simulación.
"""

from datos_cnbv import cargar_datos_cnbv


def ejecutar_analisis_red(verbose=True):
    df = cargar_datos_cnbv()
    n_total = len(df)

    total_mercado = df['Prestamos'].sum()
    df = df[df['Prestamos'] > 0].copy()
    df['Cuota_EXP_j'] = df['Prestamos'] / total_mercado
    df = df.sort_values(by='Cuota_EXP_j', ascending=False).reset_index(drop=True)

    hhi = (df['Cuota_EXP_j'] ** 2).sum() * 10000

    if verbose:
        print(f"Total del mercado interbancario: ${total_mercado:,.2f} MDP")
        print(f"Bancos con pasivos interbancarios: {len(df)} de {n_total}")
        print("\nTop 10 cuotas de endeudamiento interbancario (C_i):")
        for _, row in df.head(10).iterrows():
            print(f" - {row['Banco_EF']}: {row['Cuota_EXP_j'] * 100:.2f}%")
        print(f"\nÍndice HHI del mercado interbancario: {hhi:.2f}")

    return df, total_mercado, hhi


if __name__ == '__main__':
    ejecutar_analisis_red(verbose=True)
