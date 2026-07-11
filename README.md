# Simulación Estocástica de Contagio en Redes Financieras
## Implementación del Modelo SIR en Redes de Escala Libre (Caso México)

**Autores:** Alba Tamara Vargas González, Ismael Ariel Robles Martínez, Guillermo Chacón Acosta  
**Institución:** Universidad Autónoma Metropolitana, Unidad Cuajimalpa  
**Contacto:** alba.vargas@cua.uam.mx

---

## Descripción

Este repositorio contiene el código fuente modular y los datos necesarios para reproducir íntegramente los resultados del artículo *"Simulación Estocástica de Contagio en Redes Financieras: Implementación del Modelo SIR en Redes de Escala Libre"*, publicado en la revista Mixba'al.

El modelo adapta el enfoque de contagio interbancario de Toivanen (2013) al sistema bancario mexicano, incorporando:
- **Canal de contagio crediticio (de contraparte):** la quiebra del banco deudor $i$ impone pérdidas a sus acreedores $j$ en proporción a la cuota de endeudamiento interbancario de $i$, replicando la dirección de riesgo de las acreencias (claims) del BIS en Toivanen. Todos los bancos son susceptibles como acreedores potenciales; los bancos sin pasivos interbancarios tienen cuota nula y no transmiten contagio.
- Una corrección no paramétrica (ECDF) para la distribución del ICAP.
- Topología de red de Barabási-Albert con N=53 bancos (población completa de la banca múltiple; el cruce entre hojas del boletín CNBV usa un diccionario de alias para no excluir instituciones con nombres inconsistentes) y mapeo banco→nodo calibrado: los nodos de mayor grado se asignan a los bancos con mayores pasivos interbancarios, con empates resueltos al azar en cada simulación.
- Exposición interbancaria relativa EXP_ij repartida entre los vecinos de red en proporción a la cuota de endeudamiento de cada uno.
- Simulación Monte Carlo (10,000 iteraciones × 53 pacientes cero) con semilla fija (20260704).
- Verificación de robustez con asignación banco→nodo aleatoria (grado exógeno) y regresión a nivel (banco, simulación) con errores estándar agrupados por banco.
- Análisis de sensibilidad (k, T, m) y dos contrafactuales de falsabilidad TBTF, incluyendo un chequeo de potencia que verifica que el marco recupera la hipótesis del tamaño cuando la transmisión depende del tamaño.

## Reproducibilidad

- **Semilla fija:** toda la aleatoriedad fluye de la semilla canónica `20260704`. Ejecutar `python simulacion.py` regenera exactamente los resultados publicados.
- **Archivos datados:** cada corrida escribe sus resultados en `datos/corridas/` con la semilla, el número de simulaciones y la fecha en el nombre (p. ej. `impacto_s20260704_n10000_2026-07-04.csv`), junto con un manifiesto JSON que registra las versiones de las librerías y el commit de git. Las corridas de prueba y las demos **nunca sobrescriben** los resultados publicados.
- **Archivos canónicos:** `datos/resultados_impacto.csv` y `datos/resultados_robustez.csv.gz` (los que alimentan las figuras y tablas del artículo) solo se actualizan con `publicar=True`, que es lo que hace `python simulacion.py`. El manifiesto de la corrida publicada queda en `datos/manifest_publicado.json`.
- **Versiones fijadas:** `requirements.txt` fija versiones exactas porque la generación de redes Barabási-Albert depende de la implementación interna de networkx.

## Estructura del Repositorio (Modular - DRY)

Los scripts en Python actúan como el motor matemático central (Single Source of Truth); la libreta interactiva se limita a importar y orquestar la ejecución gráfica y pedagógica.

```text
reproducibilidad/
├── README.md                  ← Este archivo
├── requirements.txt           ← Dependencias con versiones exactas
├── LICENSE                    ← MIT (código) + CC-BY-4.0 (datos)
├── Reproducibilidad_Contagio_Bancario.ipynb  ← Libreta interactiva (demo pedagógica)
├── datos_cnbv.py              ← Cargador único de datos CNBV (cruce con alias, N=53)
├── simulacion.py              ← Simulador Monte Carlo, regresiones y publicación de resultados
├── sensibilidad.py            ← Sensibilidad (k, T, m) y contrafactuales TBTF
├── verificacion_icap.py       ← Prueba de normalidad Shapiro-Wilk y concentración G7
├── verificacion_red.py        ← Cuotas de endeudamiento e índice HHI
├── analisis_resultados.py     ← Figuras del artículo (matplotlib/seaborn)
├── genera_tabla_top10.py      ← Exportador de la tabla Top-10 a LaTeX
├── genera_tikz_icap.py        ← Generador de las figuras TikZ del ICAP (KDE/ECDF vs normal)
├── test_reproducibilidad.py   ← Suite de pruebas (valores publicados fijados)
└── datos/
    ├── BE_BM_202604.xlsx      ← Datos oficiales de la CNBV (Abril 2026)
    ├── fuentes_reales.txt     ← URLs y referencias de las fuentes
    ├── resultados_impacto.csv ← Resultados canónicos publicados (corrida con semilla fija)
    ├── resultados_robustez.csv.gz ← Datos (banco, simulación) del ejercicio de robustez
    ├── manifest_publicado.json    ← Manifiesto de la corrida publicada
    └── corridas/              ← Corridas datadas (auditoría; no versionadas)
```

## Requisitos

- Python 3.9 o superior
- Instalación de dependencias (se recomienda un entorno virtual):

```bash
pip install -r requirements.txt
```

## Ejecución

### Opción 1: Interfaz Interactiva
Para una exploración secuencial y gráfica (demo de 100 simulaciones que no toca los resultados publicados):
```bash
jupyter notebook Reproducibilidad_Contagio_Bancario.ipynb
```

### Opción 2: Regeneración completa de los resultados publicados
```bash
# Simulación completa (10,000 iteraciones, semilla canónica) + actualización de canónicos
python simulacion.py

# Análisis de sensibilidad y contrafactuales TBTF
python sensibilidad.py

# Figuras del artículo (PDF) y archivos TikZ
python analisis_resultados.py
python genera_tikz_icap.py

# Tabla Top-10 en LaTeX
python genera_tabla_top10.py
```
> **Nota:** La simulación completa puede tardar varios minutos dependiendo del hardware.

## Verificación de Regresión (Pruebas Unitarias)

La suite fija los valores publicados (N=53, W de Shapiro-Wilk, cuotas de mercado, HHI, ordenamiento TCTF) y verifica que las corridas de prueba no alteren los archivos canónicos:

```bash
python -m unittest test_reproducibilidad.py
```

## Fuente de Datos

Los datos provienen del **Portafolio de Información de Banca Múltiple** de la Comisión Nacional Bancaria y de Valores (CNBV), correspondientes al Boletín Estadístico de abril de 2026. Los archivos originales son de acceso público en:

https://www.cnbv.gob.mx/Paginas/PortafolioDeInformacion.aspx

## Licencias Académicas

- **Código fuente e Implementación Matemática:** [MIT License](https://opensource.org/licenses/MIT)
- **Datos Estructurados y Documentación:** [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
