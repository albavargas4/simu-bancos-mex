# -*- coding: utf-8 -*-
"""
Carga de datos oficiales de la CNBV (Boletín Estadístico de Banca Múltiple).

Módulo único de extracción (Single Source of Truth): todos los scripts del
repositorio obtienen la muestra maestra de bancos desde aquí, garantizando
que la simulación, las pruebas estadísticas y las verificaciones de red
operen exactamente sobre la misma población.
"""

import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_CNBV = os.path.join(BASE_DIR, 'datos', 'BE_BM_202604.xlsx')

# Las hojas 'EF Resumen' y 'Art_121' del boletín nombran distinto a cuatro
# instituciones; sin estos alias el cruce por nombre las descartaría y la
# población quedaría en 49 bancos en lugar de los 53 activos.
ALIAS_BANCOS = {
    'kapital(antesautofin)': 'kapital',
    'openbankméxico': 'openbank',
    'bancocovalto': 'covalto',
    'bancoualá': 'ualá',
}

NO_BANCOS = {'nan', 'banca múltiple', 'sistema', 'total banca múltiple'}


def normalizar_nombre(nombre):
    n = str(nombre).strip().lower().replace(' ', '')
    return ALIAS_BANCOS.get(n, n)


def cargar_datos_cnbv(file_path=ARCHIVO_CNBV):
    """Cruza las hojas 'EF Resumen' y 'Art_121' del boletín de la CNBV.

    Regresa un DataFrame con una fila por banco activo y columnas:
    Banco_EF, Banco_Norm, Activos, Prestamos (pasivos interbancarios), ICAP.
    """
    with pd.ExcelFile(file_path) as xl:
        # ICAP (hoja Art_121)
        df_icap = pd.read_excel(xl, sheet_name='Art_121', skiprows=6).iloc[:, [1, 4]]
        # Activos totales y pasivos interbancarios (hoja EF Resumen)
        df_ef = pd.read_excel(xl, sheet_name='EF Resumen', skiprows=4)

    df_icap.columns = ['Banco', 'ICAP']
    df_icap = df_icap.dropna(subset=['ICAP']).copy()
    df_icap = df_icap[df_icap['ICAP'].apply(lambda x: isinstance(x, (int, float)))]
    df_icap = df_icap[~df_icap['Banco'].str.strip().str.lower().isin(NO_BANCOS)]
    df_icap['Banco_Norm'] = df_icap['Banco'].map(normalizar_nombre)
    df_icap = df_icap[['Banco_Norm', 'ICAP']]
    nombres = df_ef.iloc[0].tolist()
    fila_activos = df_ef[df_ef.iloc[:, 1] == 'ACTIVO'].iloc[0].tolist()
    fila_prestamos = df_ef[df_ef.iloc[:, 1].str.strip() ==
                           'Préstamos Interbancarios y de Otros Organismos'].iloc[0].tolist()

    datos_ef = []
    for i in range(2, len(nombres)):
        b = str(nombres[i]).strip()
        act = fila_activos[i]
        if pd.notna(act) and isinstance(act, (int, float)) and b.lower() not in NO_BANCOS:
            prest = fila_prestamos[i]
            prest = prest if (pd.notna(prest) and isinstance(prest, (int, float))) else 0
            datos_ef.append({'Banco_EF': b, 'Banco_Norm': normalizar_nombre(b),
                             'Activos': act, 'Prestamos': prest})
    df_ef_df = pd.DataFrame(datos_ef)

    df = pd.merge(df_ef_df, df_icap, on='Banco_Norm', how='inner').reset_index(drop=True)
    df['ICAP'] = pd.to_numeric(df['ICAP'])

    # Control de integridad: ningún banco de las hojas debe quedar sin cruzar.
    sin_icap = set(df_ef_df['Banco_Norm']) - set(df['Banco_Norm'])
    sin_ef = set(df_icap['Banco_Norm']) - set(df['Banco_Norm'])
    if sin_icap or sin_ef:
        raise ValueError(
            f"Cruce incompleto de hojas CNBV; agregue alias en ALIAS_BANCOS. "
            f"Sin ICAP: {sorted(sin_icap)}; sin EF Resumen: {sorted(sin_ef)}")

    return df


if __name__ == '__main__':
    df = cargar_datos_cnbv()
    print(f"Bancos activos cruzados: {len(df)}")
    print(df[['Banco_EF', 'Activos', 'Prestamos', 'ICAP']].to_string(index=False))
