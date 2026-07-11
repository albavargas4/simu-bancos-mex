# -*- coding: utf-8 -*-
"""
Suite de pruebas de regresión: fija los valores publicados en el artículo y
verifica que el pipeline no altere ni la muestra ni la metodología. Las
corridas de prueba escriben en directorios temporales, por lo que nunca
tocan los archivos canónicos de datos/.
"""

import hashlib
import os
import sys
import tempfile
import unittest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from datos_cnbv import cargar_datos_cnbv
from simulacion import cargar_y_preparar_datos, run_full_experiment
from verificacion_icap import ejecutar_prueba_shapiro
from verificacion_red import ejecutar_analisis_red


def _md5(path):
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


class TestReproducibilidad(unittest.TestCase):

    def test_poblacion_completa(self):
        """La población es la banca múltiple completa: 53 instituciones."""
        df = cargar_datos_cnbv()
        self.assertEqual(len(df), 53)
        # 36 bancos reportan pasivos interbancarios; 17 no (cuota cero)
        self.assertEqual((df['Prestamos'] > 0).sum(), 36)
        # los cuatro bancos con alias entre hojas deben estar presentes
        presentes = set(df['Banco_Norm'])
        for banco in ('kapital', 'openbank', 'covalto', 'ualá'):
            self.assertIn(banco, presentes)

    def test_cargar_y_preparar_datos(self):
        df, N = cargar_y_preparar_datos()
        self.assertEqual(N, 53)
        # ECDF bien definida: F_j en (0, 1] y el banco más capitalizado en 1
        self.assertTrue((df['Beta'] > 0).all() and (df['Beta'] <= 1).all())
        self.assertAlmostEqual(df['Beta'].max(), 1.0)
        # cuotas de endeudamiento: suman 1 y los bancos sin pasivos valen 0
        self.assertAlmostEqual(df['Cuota_EXP'].sum(), 1.0, places=8)
        self.assertEqual((df['Cuota_EXP'] == 0).sum(), 17)

    def test_shapiro_wilk(self):
        """Valores publicados: W = 0.556, p < 0.001; G7 = 70.6% (N = 53)."""
        df, stat, p_value, concentracion_g7 = ejecutar_prueba_shapiro(verbose=False)
        self.assertEqual(len(df), 53)
        self.assertAlmostEqual(stat, 0.5563, places=3)
        self.assertLess(p_value, 0.001)
        self.assertAlmostEqual(concentracion_g7, 70.55, places=1)

    def test_analisis_red(self):
        """Cuotas publicadas: Sabadell 15.29%, HHI = 847 (mercado completo)."""
        df_red, total_mercado, hhi = ejecutar_analisis_red(verbose=False)
        self.assertEqual(len(df_red), 36)
        self.assertAlmostEqual(total_mercado, 402106.29, delta=1.0)
        self.assertAlmostEqual(hhi, 847.1, delta=0.5)
        top = df_red.iloc[0]
        self.assertEqual(top['Banco_EF'], 'Sabadell')
        self.assertAlmostEqual(top['Cuota_EXP_j'] * 100, 15.29, places=1)

    def test_simulacion_montecarlo(self):
        """El pipeline corre íntegro, con las dimensiones correctas, y sin
        tocar los archivos canónicos del artículo."""
        canonicos = [os.path.join(BASE_DIR, 'datos', f)
                     for f in ('resultados_impacto.csv', 'resultados_robustez.csv.gz')]
        hashes_previos = {p: _md5(p) for p in canonicos if os.path.exists(p)}

        with tempfile.TemporaryDirectory() as tmp:
            df_resultados, modelo, df_pool, modelo_rob = run_full_experiment(
                simulaciones=10, verbose=False, output_dir=tmp, etiqueta='test')

            self.assertEqual(len(df_resultados), 53)
            self.assertEqual(len(df_pool), 530)
            # ordenamiento TCTF: la interconexión domina al tamaño de activos
            self.assertGreater(abs(modelo.params['Conexiones']),
                               abs(modelo.params['Activos']))
            # la corrida de prueba queda datada dentro del directorio temporal
            archivos = os.listdir(tmp)
            self.assertTrue(any(a.startswith('impacto_test_s') for a in archivos))
            self.assertTrue(any(a.startswith('manifest_test_s') for a in archivos))

        for p, h in hashes_previos.items():
            self.assertEqual(_md5(p), h,
                             f"La corrida de prueba modificó el archivo canónico {p}")


if __name__ == '__main__':
    unittest.main()
