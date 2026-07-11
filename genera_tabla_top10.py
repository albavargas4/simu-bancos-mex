import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def imprimir_tabla_latex(verbose=True):
    path_csv = os.path.join(BASE_DIR, 'datos', 'resultados_impacto.csv')
    if not os.path.exists(path_csv):
        if verbose:
            print(f"Error: No se encuentra {path_csv}. Corra simulacion.py primero.")
        return None
        
    df = pd.read_csv(path_csv)
    df = df.sort_values(by='Impacto', ascending=False).head(10)

    latex_str = []
    latex_str.append("\\begin{table}[htbp]")
    latex_str.append("\\centering")
    latex_str.append("\\caption{Top-10 bancos con mayor capacidad de propagación de contagio ($Y_b$).}")
    latex_str.append("\\label{tab:top10}")
    latex_str.append("\\begin{tabular}{lrrr}")
    latex_str.append("\\toprule")
    latex_str.append("\\textbf{Banco} & \\textbf{Activos (MDP)} & \\textbf{Conexiones Promedio} & \\textbf{Impacto (MDP)} \\\\")
    latex_str.append("\\midrule")
    
    for _, row in df.iterrows():
        banco = row['Banco']
        activos = f"{int(row['Activos']):,}"
        conex = f"{row['Conexiones']:.1f}"
        impacto = f"{int(row['Impacto']):,}"
        latex_str.append(f"{banco} & {activos} & {conex} & {impacto} \\\\")
        
    latex_str.append("\\bottomrule")
    latex_str.append("\\end{tabular}")
    latex_str.append("")
    latex_str.append("\\vspace{0.2cm}")
    latex_str.append("\\small Fuente: Elaboración propia con resultados de las $10{,}000$ simulaciones Monte Carlo.")
    latex_str.append("\\end{table}")
    
    resultado = "\n".join(latex_str)
    
    if verbose:
        print(resultado)
        
    return resultado

if __name__ == '__main__':
    imprimir_tabla_latex(verbose=True)
