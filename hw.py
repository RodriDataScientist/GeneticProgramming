import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
from GeneticProgramming import GeneticProgramming

# ============================================================
# 🔹 1. Simulación del mecanismo de 4 eslabones (física más exacta)
# ============================================================

def simular_mecanismo_4_eslabones_fisico(num_pasos=200, perturb=True):
    l1, l2, l3 = 0.1, 0.3, 0.2
    t = np.linspace(0, 2*np.pi, num_pasos)
    teta1 = np.sin(t) + 0.3*np.sin(3*t) + 0.1*np.sin(5*t)
    teta1_dot = np.gradient(teta1, t)
    teta2 = np.zeros(num_pasos)
    teta2_dot = np.zeros(num_pasos)
    px = np.zeros(num_pasos)
    py = np.zeros(num_pasos)

    for i, th1 in enumerate(teta1):
        dx = 0.0
        dy = 0.0
        A = l1 * np.cos(th1) - dx
        B = l1 * np.sin(th1) - dy
        D = (1/(2*l2)) * (l3**2 - l1**2 - l2**2 - A**2 - B**2 + dx**2 * np.sin(th1)**2 + dy**2 * np.cos(th1)**2)
        t2 = np.arctan2(B, A) + np.sqrt(np.maximum(A**2 + B**2 - D**2, 0))
        teta2[i] = t2
        PX = np.array([[-np.sin(th1)*l1, -np.sin(t2)*l2],
                       [ np.cos(th1)*l1,  np.cos(t2)*l2]])
        velocidades = np.array([teta1_dot[i], 0.0])
        pos = PX @ velocidades
        px[i] = pos[0]
        py[i] = pos[1]

        if perturb:
            px[i] += 0.02*np.sin(2*th1*t2)
            py[i] += 0.015*np.cos(th1 + 3*t2)

        if i > 0:
            teta2_dot[i] = (teta2[i] - teta2[i-1]) / (t[i] - t[i-1])
    
    df = pd.DataFrame({
        "t": t,
        "teta1": teta1,
        "teta1_dot": teta1_dot,
        "teta2": teta2,
        "teta2_dot": teta2_dot,
        "px": px,
        "py": py
    })
    return df

# ============================================================
# 🔹 2. Generar dataset
# ============================================================

df = simular_mecanismo_4_eslabones_fisico(200, perturb=True)

# ============================================================
# 🔹 3. Configuración GP
# ============================================================

terminal_set = ["teta1", "teta1_dot", "teta2", "teta2_dot", 0.0, 1.0, -1.0]
function_set = ['+', '-', '*', '/']
arity = {'+':2, '-':2, '*':2, '/':2}
extra_params = {
    "arity": arity,
    "type": "linear_decay",
    "start_rate": 0.3,
    "end_rate": 0.05,
    "max_evaluations": 50000,
    "crossover": "subtree",
}

# ============================================================
# 🔹 4. Decode extendido
# ============================================================

def decode_extended(gp, tree, variables=None):
    if variables is None:
        variables = {}
    if not tree.children:
        return variables.get(tree.symbol, tree.symbol)
    arity = gp.extra_params['arity'].get(tree.symbol, 2)
    args = [decode_extended(gp, ch, variables) for ch in tree.children]
    try:
        if tree.symbol == '+': return args[0] + args[1]
        if tree.symbol == '-': return args[0] - args[1]
        if tree.symbol == '*': return args[0] * args[1]
        if tree.symbol == '/': return args[0] / args[1] if args[1] != 0 else 1
    except Exception:
        return 0
    return 0

# ============================================================
# 🔹 5. Función objetivo unificada
# ============================================================

def objective_px_py(tree):
    preds_px, preds_py = [], []
    trues_px, trues_py = [], []
    for _, row in df.iterrows():
        vars = {k: row[k] for k in ["teta1","teta1_dot","teta2","teta2_dot"]}
        pred = decode_extended(gp, tree, vars)
        preds_px.append(pred)
        preds_py.append(pred)
        trues_px.append(row["px"])
        trues_py.append(row["py"])
    return np.mean((np.array(preds_px)-np.array(trues_px))**2 + 
                   (np.array(preds_py)-np.array(trues_py))**2)

# ============================================================
# 🔹 6. Ejecutar GP
# ============================================================

gp = GeneticProgramming(
    objective_fn=objective_px_py,
    population_size=150,
    max_generations=40,
    maximize=False,
    selection_method="tournament",
    crossover_rate=0.9,
    mutation_rate=0.1,
    terminal_set=terminal_set,
    function_set=function_set,
    max_tree_depth=5,
    extra_params=extra_params,
    rng_seed=None
)

print("\n=== Entrenando GP combinado (Px y Py) ===")
result_comb = gp.run()
print(f"Mejor fitness combinado: {result_comb['best_fitness']:.6f}")

# ============================================================
# 🔹 7. Guardar árbol GP
# ============================================================

best_tree = result_comb["best_tree"]

# Opción 1: usando repr(recursivo)
tree_str = repr(best_tree)

# Opción 2: opcionalmente, usando print_tree y capturando la salida
import io, sys

buffer = io.StringIO()
sys_stdout = sys.stdout  # guardar stdout original
sys.stdout = buffer      # redirigir

gp.print_tree(best_tree, prefix="", is_last=True)

sys.stdout = sys_stdout  # restaurar stdout
tree_str = buffer.getvalue()

# Guardar en archivo
with open("arbol_gp.txt", "w", encoding="utf-8") as f:
    f.write(tree_str)
print("Árbol GP guardado en 'arbol_gp.txt'")

# ============================================================
# 🔹 8. Guardar historia del fitness como figura
# ============================================================

fig_hist = gp.plot_history("Evolución del fitness combinado (Px + Py)", save_path="historia_fitness.png")
print("Gráfica de evolución del fitness guardada como 'historia_fitness.png'")

# ============================================================
# 🔹 9. Visualización de resultados
# ============================================================
pred_px, pred_py = [], []
for _, row in df.iterrows():
    vars = {k: row[k] for k in ["teta1","teta1_dot","teta2","teta2_dot"]}
    pred = decode_extended(gp, result_comb["best_tree"], vars)
    pred_px.append(pred)  # ya es px estimado
    pred_py.append(pred)  # ya es py estimado

plt.figure(figsize=(6,6))
plt.plot(df["px"], df["py"], 'b-', label="Trayectoria real")
plt.plot(pred_px, pred_py, 'r--', label="Predicción GP")
plt.xlabel("px [m]")
plt.ylabel("py [m]")
plt.title("Movimiento del mecanismo de 4 eslabones (modelo físico)")
plt.legend()
plt.axis("equal")
plt.grid(True)
plt.savefig("trayectoria_gp.png")  # <-- Guardar figura
plt.show()
print("Figura de trayectoria guardada como 'trayectoria_gp.png'")

# ============================================================
# 🔹 10. Guardar resultados
# ============================================================

df.to_csv("simulacion_4_eslabones_fisico.csv", index=False)
print("\nDatos guardados en 'simulacion_4_eslabones_fisico.csv'")