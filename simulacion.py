# -*- coding: utf-8 -*-
"""
Simulación de Contagio en Redes Financieras (Modelo SIR - Caso México)
Basado en Toivanen (2013), adaptado con datos de la CNBV (Abril 2026).

Canal de contagio (crediticio, de contraparte): la quiebra del banco deudor i
impone pérdidas a sus acreedores j en proporción a la cuota de endeudamiento
interbancario de i (C_i), replicando la construcción de exposiciones de
Toivanen con datos de claims del BIS. Todos los bancos participan como
acreedores potenciales y por tanto son susceptibles; un banco sin pasivos
interbancarios no transmite contagio al quebrar (cuota nula), pero sí puede
resultar infectado.

Reproducibilidad: toda la aleatoriedad fluye de una única semilla
(SEMILLA_CANONICA). Cada corrida escribe archivos datados —con semilla y
número de simulaciones en el nombre— más un manifiesto JSON con versiones de
librerías, de modo que corridas de prueba nunca sobrescriben los resultados
publicados. Los archivos canónicos que alimentan el artículo solo se
actualizan con publicar=True.
"""

import json
import os
import platform
import subprocess
from datetime import datetime

import numpy as np
import networkx as nx
import pandas as pd
import statsmodels
import statsmodels.api as sm

from datos_cnbv import cargar_datos_cnbv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'datos')
RUNS_DIR = os.path.join(DATA_DIR, 'corridas')

# Parámetros Globales (valores canónicos del artículo)
PARAM_M = 1.0        # Tamaño relativo del mercado; corte transversal, m=1
K_BARABASI = 4       # Enlaces por banco entrante en la red Barabási-Albert
T_RECUPERACION = 3   # Periodos infecciosos antes de la recuperación (T_i > 3)
SEMILLA_CANONICA = 20260704


def alfa_por_turno(t_rec=T_RECUPERACION):
    """Contagiosidad alfa_i por turno de infección (índice = turno).

    Rampa lineal de 0 a 1 durante los t_rec periodos infecciosos, como en
    Toivanen (2013): para t_rec=3 produce 0, 0.5, 1.0.
    """
    if t_rec == 1:
        rampa = np.array([1.0])
    else:
        rampa = np.arange(t_rec) / (t_rec - 1)
    return np.concatenate(([0.0], rampa))


ALFA_POR_TURNO = alfa_por_turno()


def cargar_y_preparar_datos():
    df = cargar_datos_cnbv()
    N = len(df)

    # Fortaleza financiera F_j: ECDF del ICAP, ec. (10) del artículo.
    # rank(method='max') implementa la indicadora {ICAP_i <= ICAP_j} ante empates.
    df['Beta'] = df['ICAP'].rank(method='max') / N

    # Cuota de endeudamiento interbancario C_i (pasivos interbancarios sobre
    # el total del mercado). Un banco sin pasivos tiene cuota exactamente 0:
    # su quiebra no inflige pérdidas crediticias a la red.
    df['Cuota_EXP'] = df['Prestamos'] / df['Prestamos'].sum()

    return df, N


def cascada_sir(A, denom, banco_inicial, N, Beta, Cuotas,
                alfa=None, t_rec=T_RECUPERACION, param_m=PARAM_M):
    """Cascada determinista de contagio sobre una red ya generada.

    El banco susceptible j (acreedor) se infecta cuando la presión del deudor
    infectado i supera su fortaleza: EXP_ij * m * alfa_i > F_j, con
    EXP_ij = C_i / sum_{v in N(j)} C_v. La comparación se hace en productos
    (presion > Beta * denom) para evitar divisiones entre cero cuando ningún
    vecino de j registra pasivos interbancarios.
    """
    if alfa is None:
        alfa = ALFA_POR_TURNO
    estados = np.zeros(N, dtype=np.int8)
    turnos = np.zeros(N, dtype=np.int16)
    estados[banco_inicial] = 1

    while (estados == 1).any():
        infectados = np.where(estados == 1)[0]
        turnos[infectados] += 1

        recuperados = infectados[turnos[infectados] > t_rec]
        estados[recuperados] = 2
        activos = infectados[turnos[infectados] <= t_rec]

        if len(activos) > 0:
            w = np.zeros(N)
            w[activos] = Cuotas[activos] * alfa[turnos[activos]]
            if w.max() > 0:
                presion = (A * w[:, None]).max(axis=0)
                nuevos = (estados == 0) & (param_m * presion > Beta * denom)
                estados[nuevos] = 1
                turnos[nuevos] = 0

    return estados


def ejecutar_experimento(mapeo, df, N, simulaciones=10000, semilla=SEMILLA_CANONICA,
                         verbose=True, k=K_BARABASI, t_rec=T_RECUPERACION,
                         param_m=PARAM_M, col_cuota='Cuota_EXP',
                         col_calibracion='Prestamos'):
    """Experimento Monte Carlo: `simulaciones` redes x N pacientes cero.

    mapeo='calibrado': los nodos de mayor grado se asignan a los bancos con
    mayor `col_calibracion`; los empates (p. ej. los bancos con pasivos cero)
    se rompen al azar en cada simulación para no heredar el orden del archivo.
    mapeo='aleatorio': asignación banco-nodo uniforme (grado exógeno).

    `col_cuota` y `col_calibracion` permiten variantes de sensibilidad
    (p. ej. transmisión o calibración por participación de activos).
    """
    rng = np.random.default_rng(semilla)
    ActivosTotales = df['Activos'].values
    Beta = df['Beta'].values
    Cuotas = df[col_cuota].values
    calibracion = df[col_calibracion].values
    alfa = alfa_por_turno(t_rec)

    impactos = np.zeros((simulaciones, N))
    grados = np.zeros((simulaciones, N))

    for sim in range(simulaciones):
        G = nx.barabasi_albert_graph(N, k, seed=int(rng.integers(2**31)))
        A_nodos = nx.to_numpy_array(G)
        grados_nodos = A_nodos.sum(axis=0)

        if mapeo == 'calibrado':
            # desempate con permutaciones de enteros (sin colisiones posibles)
            orden_nodos = np.lexsort((rng.permutation(N), -grados_nodos))
            orden_bancos = np.lexsort((rng.permutation(N), -calibracion))
            nodo_de_banco = np.empty(N, dtype=int)
            nodo_de_banco[orden_bancos] = orden_nodos
        else:
            nodo_de_banco = rng.permutation(N)

        A = A_nodos[np.ix_(nodo_de_banco, nodo_de_banco)]
        grados[sim] = A.sum(axis=0)
        denom = (A * Cuotas).sum(axis=1)

        for banco_inicial in range(N):
            estados = cascada_sir(A, denom, banco_inicial, N, Beta, Cuotas,
                                  alfa, t_rec, param_m)
            afectados = (estados > 0)
            afectados[banco_inicial] = False
            impactos[sim, banco_inicial] = ActivosTotales[afectados].sum()

        if verbose and (sim + 1) % 1000 == 0:
            print(f"  [{mapeo}] simulación {sim + 1}/{simulaciones}")

    return impactos, grados


def regresion_ols(y, X_cols, etiqueta, verbose=True, groups=None):
    """OLS sobre variables estandarizadas (media 0, varianza 1).

    Errores estándar robustos a heterocedasticidad (HC1, White) por defecto,
    como en Toivanen (2013). Si se pasa `groups` (p. ej. identificador de
    banco en datos apilados), se usan errores agrupados por conglomerado.
    """
    Z = pd.concat([y] + X_cols, axis=1)
    Z = (Z - Z.mean()) / Z.std(ddof=0)
    X = sm.add_constant(Z.iloc[:, 1:])
    ols = sm.OLS(Z.iloc[:, 0], X)
    if groups is not None:
        modelo = ols.fit(cov_type='cluster', cov_kwds={'groups': np.asarray(groups)})
    else:
        modelo = ols.fit(cov_type='HC1')
    if verbose:
        print(f"\n--- OLS ({etiqueta}) ---")
        print(f"Errores estándar: {'agrupados por banco' if groups is not None else 'robustos (HC1)'}")
        print(modelo.summary().tables[1])
        print(f"R2 = {modelo.rsquared:.3f} | R2 aj. = {modelo.rsquared_adj:.3f} | "
              f"F = {modelo.fvalue:.1f} (p = {modelo.f_pvalue:.3g})")
    return modelo


def _hash_git():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=BASE_DIR, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def _manifest(semilla, simulaciones, archivos):
    return {
        'semilla': semilla,
        'simulaciones': simulaciones,
        'fecha': datetime.now().isoformat(timespec='seconds'),
        'git_commit': _hash_git(),
        'python': platform.python_version(),
        'versiones': {
            'numpy': np.__version__,
            'networkx': nx.__version__,
            'pandas': pd.__version__,
            'statsmodels': statsmodels.__version__,
        },
        'archivos': archivos,
    }


def run_full_experiment(simulaciones=10000, semilla=SEMILLA_CANONICA, verbose=True,
                        output_dir=None, etiqueta=None, publicar=False):
    """Pipeline completo: datos -> Monte Carlo (calibrado y aleatorio) -> OLS.

    Escribe siempre resultados datados en `output_dir` (por defecto
    datos/corridas/), con la semilla y el número de simulaciones en el nombre
    de archivo, más un manifiesto JSON. Con publicar=True actualiza además
    los archivos canónicos datos/resultados_impacto.csv y
    datos/resultados_robustez.csv.gz que alimentan las figuras y tablas del
    artículo (solo debe usarse con la corrida canónica completa).
    """
    output_dir = output_dir or RUNS_DIR
    os.makedirs(output_dir, exist_ok=True)
    prefijo = f"{etiqueta}_" if etiqueta else ""
    base = f"{prefijo}s{semilla}_n{simulaciones}_{datetime.now().strftime('%Y-%m-%d')}"

    if verbose:
        print("Cargando datos empíricos de la CNBV...")
    df, N = cargar_y_preparar_datos()
    if verbose:
        print(f"Bancos procesados exitosamente: {N}")
        print(f"Bancos con pasivos interbancarios (transmisores potenciales): "
              f"{(df['Prestamos'] > 0).sum()} de {N}")
        print(f"\nIniciando {simulaciones} simulaciones Monte Carlo (mapeo calibrado)...")

    impactos_cal, grados_cal = ejecutar_experimento(
        'calibrado', df, N, simulaciones, semilla, verbose)

    df_resultados = pd.DataFrame({
        'Banco': df['Banco_EF'],
        'Impacto': impactos_cal.mean(axis=0),
        'Activos': df['Activos'].values,
        'Conexiones': grados_cal.mean(axis=0),
    })

    out_impacto = os.path.join(output_dir, f"impacto_{base}.csv")
    df_resultados.to_csv(out_impacto, index=False)
    if verbose:
        print(f"\nResultados guardados en '{out_impacto}'")

    modelo = regresion_ols(
        df_resultados['Impacto'],
        [df_resultados['Activos'], df_resultados['Conexiones']],
        'principal: impacto ~ activos + conexiones, por banco', verbose)

    # Robustez para apéndice: log(1+Y) atenúa la bimodalidad del impacto
    regresion_ols(
        np.log1p(df_resultados['Impacto']),
        [np.log1p(df_resultados['Activos']), df_resultados['Conexiones']],
        'apéndice: log(1+impacto) ~ log(1+activos) + conexiones', verbose)

    if verbose:
        print(f"\nIniciando {simulaciones} simulaciones Monte Carlo (mapeo aleatorio)...")

    impactos_rnd, grados_rnd = ejecutar_experimento(
        'aleatorio', df, N, simulaciones, semilla, verbose)

    df_pool = pd.DataFrame({
        'Impacto': impactos_rnd.ravel(),
        'Activos': np.tile(df['Activos'].values, simulaciones),
        'CuotaInterb': np.tile(df['Cuota_EXP'].values, simulaciones),
        'Grado': grados_rnd.ravel(),
    })
    banco_id = np.tile(np.arange(N), simulaciones)

    out_robustez = os.path.join(output_dir, f"robustez_{base}.csv.gz")
    df_pool.to_csv(out_robustez, index=False, compression='gzip')
    if verbose:
        print(f"Datos por (banco, simulación) guardados en '{out_robustez}'")

    modelo_rob = regresion_ols(
        df_pool['Impacto'],
        [df_pool['Activos'], df_pool['CuotaInterb'], df_pool['Grado']],
        'robustez: impacto ~ activos + cuota interbancaria + grado realizado, pooled',
        verbose, groups=banco_id)

    archivos = [os.path.basename(out_impacto), os.path.basename(out_robustez)]
    out_manifest = os.path.join(output_dir, f"manifest_{base}.json")
    with open(out_manifest, 'w') as f:
        json.dump(_manifest(semilla, simulaciones, archivos), f, indent=2)

    if publicar:
        canon_impacto = os.path.join(DATA_DIR, 'resultados_impacto.csv')
        canon_robustez = os.path.join(DATA_DIR, 'resultados_robustez.csv.gz')
        df_resultados.to_csv(canon_impacto, index=False)
        df_pool.to_csv(canon_robustez, index=False, compression='gzip')
        with open(os.path.join(DATA_DIR, 'manifest_publicado.json'), 'w') as f:
            json.dump(_manifest(semilla, simulaciones,
                                [os.path.basename(canon_impacto),
                                 os.path.basename(canon_robustez)]), f, indent=2)
        if verbose:
            print(f"\nArchivos canónicos del artículo actualizados en '{DATA_DIR}'")

    if verbose:
        impacto_promedio = df_resultados['Impacto'].values
        tam_cascada = (impactos_cal > 0).mean() * 100
        print("\n--- DIAGNÓSTICOS DEL MODELO ---")
        print(f"Cascadas con al menos un contagio (calibrado): {tam_cascada:.1f}% de las corridas")
        print(f"Impacto promedio del sistema: {impacto_promedio.mean():,.0f} MDP")
        idx_max = df_resultados['Impacto'].idxmax()
        print(f"Impacto máximo por banco: {df_resultados.loc[idx_max, 'Banco']} "
              f"({df_resultados['Impacto'].max():,.0f} MDP)")

        if abs(modelo.params['Conexiones']) > abs(modelo.params['Activos']):
            print("\nDiagnóstico: los coeficientes estimados favorecen la interconexión "
                  "sobre el tamaño de activos (consistente con la hipótesis TCTF).")
        else:
            print("\nDiagnóstico: los coeficientes estimados favorecen el tamaño de activos "
                  "sobre la interconexión (consistente con la hipótesis TBTF).")

    return df_resultados, modelo, df_pool, modelo_rob


if __name__ == '__main__':
    run_full_experiment(simulaciones=10000, verbose=True, publicar=True)
