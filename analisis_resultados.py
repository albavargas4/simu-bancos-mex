import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import networkx as nx
from sklearn.linear_model import LinearRegression
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _out_dir():
    out = os.path.join(BASE_DIR, '..', 'mixbal')
    return out if os.path.isdir(out) else BASE_DIR


def generar_figura_red(verbose=True, save_pdf=True, semilla=20260704):
    """Dibuja una realización de la red Barabási-Albert con la asignación
    calibrada real (tamaño del nodo proporcional a la cuota de endeudamiento
    interbancario). Usa la misma regla de mapeo que simulacion.py y la
    semilla canónica, por lo que la figura es reproducible."""
    from simulacion import cargar_y_preparar_datos, K_BARABASI

    df, N = cargar_y_preparar_datos()
    cuotas = df['Cuota_EXP'].values
    rng = np.random.default_rng(semilla)
    G = nx.barabasi_albert_graph(N, K_BARABASI, seed=int(rng.integers(2**31)))
    grados_nodos = np.array([G.degree(n) for n in range(N)], dtype=float)

    orden_nodos = np.lexsort((rng.permutation(N), -grados_nodos))
    orden_bancos = np.lexsort((rng.permutation(N), -cuotas))
    nodo_de_banco = np.empty(N, dtype=int)
    nodo_de_banco[orden_bancos] = orden_nodos
    banco_de_nodo = np.empty(N, dtype=int)
    banco_de_nodo[nodo_de_banco] = np.arange(N)

    cuota_nodo = cuotas[banco_de_nodo]
    top5 = set(np.argsort(-cuotas)[:5])
    color_nodo = ['#e66c2c' if banco_de_nodo[n] in top5
                  else ('#f2c14e' if df['Banco_EF'].iloc[banco_de_nodo[n]] == 'BBVA México'
                        else '#7f9db9') for n in range(N)]
    tam_nodo = 60 + cuota_nodo * 5000

    pos = nx.spring_layout(G, seed=7, k=0.32)
    fig = plt.figure(figsize=(10, 7))
    nx.draw_networkx_edges(G, pos, alpha=0.25, width=0.7)
    nx.draw_networkx_nodes(G, pos, node_size=tam_nodo, node_color=color_nodo,
                           edgecolors='black', linewidths=0.4)
    etiquetados = top5 | {int(np.where(df['Banco_EF'] == 'BBVA México')[0][0])}
    for b in etiquetados:
        x, y = pos[nodo_de_banco[b]]
        plt.text(x, y + 0.055, df['Banco_EF'].iloc[b], fontsize=9,
                 ha='center', fontweight='bold')
    plt.title('Realización de la red interbancaria calibrada '
              '(tamaño del nodo = cuota de endeudamiento)')
    plt.axis('off')
    plt.tight_layout()
    if save_pdf:
        ruta = os.path.join(_out_dir(), 'figura_red_calibrada.pdf')
        fig.savefig(ruta)
        if verbose:
            print(f"Figura de red calibrada guardada en {ruta}")
    return fig


def generar_figura_grados(verbose=True, save_pdf=True, semilla=20260704, n_redes=1000):
    """Distribución de grado observada en redes Barabási-Albert simuladas
    (N=53, k=4): número promedio de bancos por red con cada grado."""
    from simulacion import cargar_y_preparar_datos, K_BARABASI

    _, N = cargar_y_preparar_datos()
    rng = np.random.default_rng(semilla)
    grados = []
    for _ in range(n_redes):
        G = nx.barabasi_albert_graph(N, K_BARABASI, seed=int(rng.integers(2**31)))
        grados.extend(d for _, d in G.degree())
    grados = np.array(grados)

    kmax = grados.max()
    conteo = np.bincount(grados, minlength=kmax + 1)[:kmax + 1] / n_redes

    fig = plt.figure(figsize=(10, 6))
    plt.bar(np.arange(kmax + 1), conteo, width=0.85, color='#7f9db9',
            edgecolor='black', linewidth=0.4)
    plt.xlabel('Conexiones por banco (grado $k$)')
    plt.ylabel('Número promedio de bancos por red')
    plt.title(f'Distribución de grado en {n_redes:,} redes Barabási-Albert simuladas '
              f'($N={N}$, $k={K_BARABASI}$)')
    plt.xlim(0, kmax + 1)

    moda = int(np.argmax(conteo))
    plt.annotate('Periferia:\nmuchos bancos,\npocas conexiones',
                 xy=(moda + 1, conteo[moda] * 0.9), xytext=(moda + 8, conteo[moda] * 0.8),
                 fontsize=11, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='black', alpha=0.7))
    plt.annotate('Hubs sistémicos:\npocos bancos,\nhiperconectados',
                 xy=(kmax * 0.8, conteo[int(kmax * 0.8)] + 0.3), xytext=(kmax * 0.62, conteo[moda] * 0.45),
                 fontsize=11, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='black', alpha=0.7))
    plt.tight_layout()
    if save_pdf:
        ruta = os.path.join(_out_dir(), 'figura_distribucion_grados.pdf')
        fig.savefig(ruta)
        if verbose:
            print(f"Figura de distribución de grados guardada en {ruta}")
    return fig

def generar_figuras(verbose=True, save_pdf=True):
    path_csv = os.path.join(BASE_DIR, 'datos', 'resultados_impacto.csv')
    if not os.path.exists(path_csv):
        if verbose:
            print(f"Error: No se encuentra {path_csv}. Corra simulacion.py primero.")
        return
        
    df = pd.read_csv(path_csv)

    OUT_DIR = os.path.join(BASE_DIR, '..', 'mixbal')
    if not os.path.isdir(OUT_DIR):
        OUT_DIR = BASE_DIR

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.size'] = 12

    # Figura A: Histograma de Impacto
    fig1 = plt.figure(figsize=(10, 6))
    sns.histplot(df['Impacto'], bins=15, kde=True, color='blue', alpha=0.6)
    plt.title('Distribución del Impacto Sistémico Promedio ($Y_b$)')
    plt.xlabel('Impacto Promedio (Millones de Pesos)')
    plt.ylabel('Frecuencia (Número de Bancos)')
    plt.tight_layout()
    if save_pdf:
        fig1.savefig(os.path.join(OUT_DIR, 'figura_impacto_hist.pdf'))

    # Figura B: Scatter Plot Conexiones vs Impacto
    fig2 = plt.figure(figsize=(10, 6))
    sns.scatterplot(x='Conexiones', y='Impacto', size='Activos', sizes=(50, 500), alpha=0.7, data=df, hue='Activos', palette='viridis')

    X = df[['Conexiones']]
    y = df['Impacto']
    reg = LinearRegression().fit(X, y)
    plt.plot(df['Conexiones'], reg.predict(X), color='red', linestyle='--', linewidth=2, label='Tendencia (OLS)')

    plt.title('Impacto Sistémico vs. Conexiones (Tamaño de burbuja = Activos Totales)')
    plt.xlabel('Conexiones Promedio en la Red (k)')
    plt.ylabel('Impacto Promedio (Millones de Pesos)')
    plt.legend()
    plt.tight_layout()
    
    if save_pdf:
        fig2.savefig(os.path.join(OUT_DIR, 'figura_conexiones_impacto.pdf'))

    if verbose and save_pdf:
        print(f"Figures generated successfully in {OUT_DIR} directory.")
        
    return fig1, fig2

if __name__ == '__main__':
    generar_figuras(verbose=True, save_pdf=True)
    generar_figura_red(verbose=True, save_pdf=True)
    generar_figura_grados(verbose=True, save_pdf=True)
