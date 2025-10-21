from typing import Any, Callable, Dict, List, Optional, Tuple
import random as rd
import copy
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field

# Alias de tipos
ProgramTree = Any
Solution = Any
Fitness = float
ObjectiveFn = Callable[[Solution], float]
StopConditionFn = Callable[["GeneticProgramming"], bool]
CallbackFn = Callable[["GeneticProgramming", int], None]

# -----------------------------
# Nodo para árboles GP
# -----------------------------
@dataclass
class Node:
    symbol: Any
    children: List["Node"] = field(default_factory=list)

    def copy(self) -> "Node":
        return copy.deepcopy(self)

    def get_all_nodes(self) -> List["Node"]:
        nodes = [self]
        for c in self.children:
            nodes.extend(c.get_all_nodes())
        return nodes

    def replace(self, new_subtree: "Node") -> None:
        """Reemplaza el contenido actual por otro subárbol."""
        self.symbol = new_subtree.symbol
        self.children = [c.copy() for c in new_subtree.children]

    def __repr__(self) -> str:
        if not self.children:
            return f"{self.symbol}"
        return f"{self.symbol}({', '.join(map(repr, self.children))})"

class GeneticProgramming:
    def __init__(
        self,
        objective_fn: ObjectiveFn,
        population_size: int = 200,
        max_generations: int = 100,
        maximize: bool = True,
        selection_method: str = "tournament",
        crossover_rate: float = 0.9,
        mutation_rate: float = 0.1,
        terminal_set: Optional[List[Any]] = None,
        function_set: Optional[List[Any]] = None,
        max_tree_depth: int = 6,
        stop_condition: Optional[StopConditionFn] = None,
        rng_seed: Optional[int] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Constructor principal.
        Inicializa parámetros, estado y RNG.
        Responsable general: equipo (coordinado).
        """
        self.objective_fn = objective_fn
        self.population_size = population_size
        self.max_generations = max_generations
        self.maximize = maximize
        self.selection_method = selection_method
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.terminal_set = terminal_set or []
        self.function_set = function_set or []
        self.max_tree_depth = max_tree_depth
        self.stop_condition = stop_condition
        self.extra_params = extra_params or {}

        # Estado evolutivo
        self.population: List[ProgramTree] = []
        self.fitnesses: List[Fitness] = []
        self.generation: int = 0
        self.history: List[Dict[str, Any]] = []
        self.evaluations = 0

        # RNG
        self.rng = rd.Random(rng_seed)

        self._stopped = False
        self.generation_callbacks: List[CallbackFn] = []

    def run(self) -> Dict[str, Any]:
        """
        Ejecuta el bucle principal del GP:
        - Inicializa población si no existe.
        - Evalúa población inicial.
        - Itera generaciones llamando a `step`.
        - Aplica callbacks de generación si existen.
        - Guarda historia.
        - Retorna diccionario con mejor individuo y la historia completa.
        """
        if not self.population:
            self.initialize_population()
            self.evaluate_population()
            self.record_history()

        while not self.check_stop_condition():
            self.step()
            for callback in self.generation_callbacks:
                callback(self, self.generation)

        best_solution, best_fitness, best_tree = self.get_best()
        return {
            "best_solution": best_solution,
            "best_fitness": best_fitness,
            "best_tree": best_tree,
            "history": self.history
        }

    def step(self) -> None:
        """
        Ejecuta una sola generación:
        1. Selección de padres.
        2. Cruce con probabilidad crossover_rate.
        3. Mutación con probabilidad adaptativa.
        4. Reemplazo de la población.
        5. Evaluación de la nueva población.
        6. Registro de historia y avance de generación.
        """
        new_population: List[ProgramTree] = []

        # Selección
        while len(new_population) < self.population_size:
            parents = self.select(2)

            # Cruce
            if self.rng.random() < self.crossover_rate:
                offspring_a, offspring_b = self.crossover(parents)
            else:
                offspring_a, offspring_b = parents[0].copy(), parents[1].copy()

            new_population.extend([offspring_a, offspring_b])

        # Truncar si excede el tamaño
        new_population = new_population[:self.population_size]

        # Mutación con tasa adaptativa
        adaptive_rate = self.adaptive_mutation_rate(self.generation, self.history)
        new_population = self.mutate(new_population, mutation_rate=adaptive_rate)

        # Reemplazo
        self.population = new_population

        # Evaluación
        self.evaluate_population()

        # Historial
        self.generation += 1
        self.record_history()

    def stop(self) -> None:
        """
        Señala parada forzada del algoritmo.
        """
        self._stopped = True

    def initialize_population(self) -> List[ProgramTree]:
        """
        Genera la población inicial de árboles GP.
        Usa el método 'ramped half-and-half' (mitad full, mitad grow),
        garantizando que los árboles sean binarios y con profundidad ≤ max_tree_depth.
        """
        population = []
        depths = list(range(2, self.max_tree_depth + 1))
        n_half = self.population_size // 2

        # Mitad con 'full'
        for _ in range(n_half):
            depth = self.rng.choice(depths)
            tree = self.generate_full(depth)
            population.append(tree)

        # Mitad con 'grow'
        for _ in range(self.population_size - n_half):
            depth = self.rng.choice(depths)
            tree = self.generate_grow(depth)
            population.append(tree)

        self.population = population
        return population


    def generate_full(self, max_depth: int) -> ProgramTree:
        """
        Genera un árbol 'full': todos los niveles hasta max_depth-1 son funciones binarias,
        las hojas son terminales.
        """
        if max_depth <= 1:
            terminal = self.rng.choice(self.terminal_set)
            return Node(terminal)

        func = self.rng.choice([f for f in self.function_set
                                if self.extra_params['arity'].get(f, 2) == 2])
        left_child = self.generate_full(max_depth - 1)
        right_child = self.generate_full(max_depth - 1)
        return Node(func, [left_child, right_child])

    def generate_grow(self, max_depth: int) -> ProgramTree:
        """
        Genera un árbol 'grow': mezcla funciones y terminales.
        Si ambos hijos son terminales, el nodo se considera completo.
        """
        # Caso base: profundidad máxima o decisión aleatoria -> terminal
        if max_depth <= 1 or (self.rng.random() < 0.3):
            terminal = self.rng.choice(self.terminal_set)
            return Node(terminal)

        func = self.rng.choice([f for f in self.function_set
                                if self.extra_params['arity'].get(f, 2) == 2])

        # Generar hijos recursivamente
        left_child = self.generate_grow(max_depth - 1)
        right_child = self.generate_grow(max_depth - 1)

        # Si ambos hijos son terminales, ya no expandir más (parada natural)
        if not left_child.children and not right_child.children:
            return Node(func, [left_child, right_child])

        return Node(func, [left_child, right_child])

    def generate_random_subtree(self, max_depth: int, method: str = "grow") -> ProgramTree:
        """
        Genera un subárbol válido binario.
        - method ∈ {'grow', 'full', 'ramped'}
        - Usa self.function_set, self.terminal_set, y self.extra_params['arity']
        """
        method = method.lower()
        if method not in {"grow", "full", "ramped"}:
            raise ValueError(f"Método de generación inválido: {method}")

        # Si se pide ramped, elige aleatoriamente entre grow y full
        if method == "ramped":
            method = self.rng.choice(["grow", "full"])

        if method == "grow":
            return self.generate_grow(max_depth)
        else:
            return self.generate_full(max_depth)

    def simplify(self, tree: ProgramTree) -> ProgramTree:
        """
        Simplifica el árbol eliminando operaciones triviales o redundantes.
        Ejemplo:
            (+ x 0) → x
            (* x 1) → x
            (* x 0) → 0
        """
        if not tree.children:
            return tree

        # Simplificar recursivamente los hijos
        left = self.simplify(tree.children[0])
        right = self.simplify(tree.children[1])
        symbol = tree.symbol

        # Reglas básicas para simplificación algebraica
        if symbol == '+':
            if left.symbol == 0:
                return right
            if right.symbol == 0:
                return left
        elif symbol == '*':
            if left.symbol == 1:
                return right
            if right.symbol == 1:
                return left
            if left.symbol == 0 or right.symbol == 0:
                return Node(0)
        elif symbol == '-':
            if right.symbol == 0:
                return left
        elif symbol == '/':
            if right.symbol == 1:
                return left

        return Node(symbol, [left, right])
    
    def encode(self, program: ProgramTree) -> ProgramTree:
        """
        En GP la representación suele ser el árbol mismo; encoder placeholder.
        """
        return program

    def decode(self, tree: Node, variables: Dict[str, float] = None) -> float:
        """Evalúa el árbol recursivamente en un entorno dado."""
        if variables is None:
            variables = {}
        if not tree.children:  # terminal
            return variables.get(tree.symbol, tree.symbol)
        a = self.decode(tree.children[0], variables)
        b = self.decode(tree.children[1], variables)
        try:
            if tree.symbol == '+': return a + b
            if tree.symbol == '-': return a - b
            if tree.symbol == '*': return a * b
            if tree.symbol == '/': return a / b if b != 0 else 1
        except Exception:
            return 0
        return 0
    
    def evaluate_individual(self, tree: "ProgramTree") -> float:
        """Evalúa un individuo (ejecuta árbol y calcula fitness)."""
        fitness = self.objective_fn(tree)
        self.evaluations += 1
        return fitness

    def evaluate_population(self) -> List[Tuple["ProgramTree", float]]:
        """
        Evalúa toda la población y actualiza los valores de fitness.
        """
        self.fitnesses = [self.evaluate_individual(ind) for ind in self.population]
        return list(zip(self.population, self.fitnesses))

    # ==========================================================
    # Selección (dispatcher)
    # ==========================================================
    def select(self, k: int) -> List["ProgramTree"]:
        """
        Dispatcher de selección. Métodos disponibles:
        'tournament', 'roulette'.
        """
        method = self.selection_method.lower()

        if method == "tournament":
            return self.tournament_select(k)
        elif method == "roulette":
            return self.roulette_select(k)
        else:
            raise ValueError(f"Método de selección desconocido: {self.selection_method}")

    # ==========================================================
    # Métodos de selección
    # ==========================================================
    def tournament_select(self, k: int, t: int = 3) -> List["ProgramTree"]:
        """
        Selección por torneo (t participantes).
        """
        selected = []
        for _ in range(k):
            participants = rd.sample(list(zip(self.population, self.fitnesses)), t)

            if self.maximize:
                winner = max(participants, key=lambda x: x[1])[0]
            else:
                winner = min(participants, key=lambda x: x[1])[0]
            selected.append(winner)
        return selected

    def roulette_select(self, k: int, scaling: str = "linear") -> List["ProgramTree"]:
        """
        Selección por ruleta:
        - k: número de individuos a seleccionar
        - scaling: tipo de escalado ['none', 'linear', 'power']
        """
        fitness_array = np.array(self.fitnesses, dtype=float)

        # Ajuste para minimizar o maximizar
        if self.maximize:
            fitness_array = fitness_array - np.min(fitness_array) + 1e-8
        else:
            fitness_array = np.max(fitness_array) - fitness_array + 1e-8

        # Aplicar escalado
        if scaling == "linear":
            # opcional: lineal para aumentar presión selectiva
            fitness_array = fitness_array / np.sum(fitness_array)
        elif scaling == "power":
            # potencia para enfatizar diferencias
            fitness_array = fitness_array ** 2
            fitness_array = fitness_array / np.sum(fitness_array)
        else:
            # sin escalado
            fitness_array = fitness_array / np.sum(fitness_array)

        # Comprobación: si todos los valores son casi iguales, seleccionar aleatoriamente
        if np.allclose(fitness_array, 1.0 / len(fitness_array)):
            chosen_idx = np.random.choice(len(self.population), size=k, replace=True)
        else:
            chosen_idx = np.random.choice(len(self.population), size=k, replace=True, p=fitness_array)

        return [self.population[i] for i in chosen_idx]

    def crossover(self, parents: List['ProgramTree']) -> List['ProgramTree']:
            """
            Dispatcher de operadores de cruce.
            Lee self.extra_params.get('crossover') para decidir el operador.
            """
            operador = self.extra_params.get('crossover', 'subtree')  # valor por defecto

            if operador == 'subtree':
                return self.subtree_crossover(parents[0], parents[1])
            else:
                raise ValueError(f"Operador de cruce desconocido: {operador}")
    
    def subtree_crossover(self, a: ProgramTree, b: ProgramTree) -> Tuple[ProgramTree, ProgramTree]:
        # Primero hacemos una copia de los padres originales para no alterarlos
        a_copy, b_copy = self.deepcopy_tree(a), self.deepcopy_tree(b)

        # Después seleccionamos un nodo de manera aleatoria
        node_a = rd.choice(a_copy.get_all_nodes())
        node_b = rd.choice(b_copy.get_all_nodes())

        # Intercambiar subarboles
        subtree_a = node_a.copy()
        subtree_b = node_b.copy()

        node_a.replace(subtree_b)
        node_b.replace(subtree_a)

        return a_copy, b_copy

    def mutate(self, offspring: List["ProgramTree"], mutation_rate: Optional[float] = None) -> List["ProgramTree"]:
        """
        Mutación adaptativa híbrida:
        - Al inicio se favorece mutación por subárbol (exploración abrupta).
        - Al final se favorece mutación puntual (intensificación).
        """
        mr = self.mutation_rate if mutation_rate is None else mutation_rate
        new_off = []

        # Proporción de avance generacional [0, 1]
        progress = self.generation / max(1, self.max_generations - 1)
        # Probabilidad de usar mutación suave (point) en vez de abrupta (subtree)
        p_soft = progress  # lineal: 0 al inicio → 1 al final

        for ind in offspring:
            if self.rng.random() < mr:
                # Elegir tipo de mutación adaptativamente
                if self.rng.random() < p_soft:
                    # Mutación leve (exploit)
                    new_ind = self.point_mutation(copy.deepcopy(ind), node_prob=0.2)
                else:
                    # Mutación abrupta (explore)
                    new_ind = self.subtree_mutation(copy.deepcopy(ind), max_depth=self.max_tree_depth)
                new_off.append(new_ind)
            else:
                new_off.append(copy.deepcopy(ind))
        return new_off

    def subtree_mutation(self, tree: "ProgramTree", max_depth: Optional[int] = None) -> "ProgramTree":
        """
        Selecciona un nodo aleatorio en 'tree' y lo reemplaza por un subárbol generado.
        """
        if max_depth is None:
            max_depth = self.max_tree_depth
        if not isinstance(tree, Node):
            return copy.deepcopy(tree)

        nodes_with_paths: List[Tuple[Node, List[int], int]] = []
        def _collect(node: Node, path: List[int], depth: int):
            nodes_with_paths.append((node, path.copy(), depth))
            for i, ch in enumerate(node.children):
                _collect(ch, path + [i], depth + 1)
        _collect(tree, [], 1)

        if not nodes_with_paths:
            return tree.copy()

        node_idx = self.rng.randrange(len(nodes_with_paths))
        _, path, node_depth = nodes_with_paths[node_idx]

        depth_to_parent = len(path)
        allowed_subtree_depth = max(1, max_depth - depth_to_parent)
        new_sub = self.generate_random_subtree(allowed_subtree_depth, method=self.extra_params.get("mutation_subtree_method", "grow"))

        new_tree = tree.copy()

        if not path:
            return new_sub
        parent = new_tree
        for idx in path[:-1]:
            parent = parent.children[idx]
        parent.children[path[-1]] = new_sub
        return new_tree

    def point_mutation(self, tree: ProgramTree, node_prob: float = 0.1) -> ProgramTree:
        """
        Recorre todos los nodos del árbol y, con probabilidad node_prob,
        reemplaza el símbolo por otro compatible (misma aridad).
        """
        def mutate_node(node: Node) -> Node:
            new_node = Node(node.symbol, [mutate_node(c) for c in node.children])
            
            if self.rng.random() < node_prob:
                arity = len(node.children)
                if arity == 0:  # terminal
                    new_node.symbol = self.rng.choice(self.terminal_set)
                else:  # función
                    # seleccionar función de misma aridad
                    funcs_same_arity = [f for f in self.function_set if self.extra_params['arity'][f] == arity]
                    if funcs_same_arity:
                        new_node.symbol = self.rng.choice(funcs_same_arity)
            return new_node

        return mutate_node(tree)

    def shrink_mutation(self, tree: ProgramTree) -> ProgramTree:
        """
        Reemplaza un subárbol por uno de menor tamaño.
        Selecciona un nodo aleatorio y lo sustituye por uno de sus hijos
        o por un terminal si es necesario.
        """
        node, path = self.select_random_node(tree, method='uniform')
        
        if len(node.children) > 0:
            # reemplaza el subárbol por un hijo aleatorio
            child_to_promote = self.rng.choice(node.children)
            parent = tree
            for i in path[:-1]:
                parent = parent.children[i]
            parent.children[path[-1]] = self.deepcopy_tree(child_to_promote)
        else:
            # nodo hoja: reemplazar por otro terminal
            node.symbol = self.rng.choice(self.terminal_set)

        return tree

    def adaptive_mutation_rate(self, generation: int, fitness_history: Optional[List[Dict[str, Any]]] = None) -> float:
        """
        Calcula una tasa de mutación adaptativa basada en el tipo definido en self.extra_params['type'].
        
        Tipos soportados:
        - 'linear_decay'       : tasa decrece linealmente con las generaciones.
        - 'linear_increase'    : tasa aumenta linealmente con las generaciones.
        - 'exp_decay'          : tasa decae exponencialmente con las generaciones.
        - 'adaptive_diversity' : ajusta la tasa según la varianza de fitness y/o estancamiento.

        Parámetros esperados en self.extra_params:
        - start_rate, end_rate, min_rate, max_rate
        - decay_start, decay_end (opcional)
        - diversity_threshold (solo para 'adaptive_diversity')
        - stagnation_window (solo para 'adaptive_diversity')

        Retorna:
            float : nueva tasa de mutación adaptada.
        """
        params = self.extra_params
        mode = params.get("type", "linear_decay").lower()

        start_rate = params.get("start_rate", self.mutation_rate)
        end_rate = params.get("end_rate", 0.01)
        min_rate = params.get("min_rate", 0.001)
        max_rate = params.get("max_rate", 0.5)
        decay_start = params.get("decay_start", 0)
        decay_end = params.get("decay_end", self.max_generations)

        # Evita divisiones por cero
        total_span = max(1, decay_end - decay_start)
        gen_clamped = max(decay_start, min(generation, decay_end))

        if mode == "linear_decay":
            # Tasa disminuye linealmente
            rate = start_rate - (start_rate - end_rate) * ((gen_clamped - decay_start) / total_span)

        elif mode == "linear_increase":
            # Tasa aumenta linealmente
            rate = start_rate + (end_rate - start_rate) * ((gen_clamped - decay_start) / total_span)

        elif mode == "exp_decay":
            # Tasa decae exponencialmente
            decay_factor = params.get("decay_factor", 5.0)
            progress = (gen_clamped - decay_start) / total_span
            rate = end_rate + (start_rate - end_rate) * np.exp(-decay_factor * progress)

        elif mode == "adaptive_diversity":
            # Ajusta la tasa de mutación con base en la diversidad de fitness y estancamiento
            rate = start_rate
            if fitness_history and len(fitness_history) > 2:
                fitness_values = fitness_history[-1].get("fitnesses", [])
                if len(fitness_values) > 1:
                    variance = np.var(fitness_values)
                    mean_fit = np.mean(fitness_values)

                    # Ajuste por diversidad
                    diversity_threshold = params.get("diversity_threshold", 1e-3)
                    if variance < diversity_threshold:
                        rate *= 1.5  # Incrementa mutación si hay baja diversidad
                    else:
                        rate *= 0.9  # Reduce si la diversidad es alta

                # Detección de estancamiento
                stagnation_window = params.get("stagnation_window", 5)
                if len(fitness_history) >= stagnation_window:
                    recent_best = [h.get("best_fitness", 0) for h in fitness_history[-stagnation_window:]]
                    if np.std(recent_best) < 1e-6:  # sin mejora significativa
                        rate *= 1.3  # aumenta mutación para escapar del estancamiento

        else:
            # Si el tipo no es reconocido, se mantiene la tasa base
            rate = self.mutation_rate

        # Clampea el resultado final
        rate = float(np.clip(rate, min_rate, max_rate))
        return rate
    
    def _collect_nodes(self, node: Node, path: List[int], out: List[Tuple[Node, List[int]]]) -> None:
        """Recorre el árbol y guarda cada nodo junto con su ruta."""
        out.append((node, path.copy()))
        for i, child in enumerate(node.children):
            self._collect_nodes(child, path + [i], out)
    
    def select_random_node(self, tree: 'ProgramTree', method: str = "uniform") -> Tuple['Node', List[int]]:
        """
        Selecciona un nodo aleatorio de un árbol de programa.
        Devuelve (nodo, path) donde path es la lista de índices para llegar al nodo.
        Métodos:
            - 'uniform': todos los nodos tienen la misma probabilidad.
            - 'depth_biased': favorece nodos más profundos.
            - 'size_biased': favorece nodos con más descendientes.
        """
        # Recolectar todos los nodos y sus rutas
        nodes_with_paths = []
        self._collect_nodes(tree, [], nodes_with_paths)

        # Selección según método
        if method == "uniform":
            node, path = rd.choice(nodes_with_paths)
        else:
            raise ValueError(f"Método desconocido: {method}")

        return node, path

    def check_stop_condition(self) -> bool:
        """
        Comprueba condiciones de parada:
        - Parada forzada (self._stopped)
        - Límite de generaciones alcanzado
        - stop_condition externa (función)
        - Límite de evaluaciones (self.extra_params['max_evaluations'])
        - Fitness perfecto (self.extra_params['perfect_fitness_score'])
        """
        # 1. Parada manual
        if self._stopped:
            return True

        # 2. Límite de generaciones
        if self.generation >= self.max_generations:
            return True

        # 3. Límite de evaluaciones
        max_evals = self.extra_params.get("max_evaluations", None)
        if max_evals is not None and self.evaluations >= max_evals:
            return True

        # 4. Condición de fitness perfecto
        perfect_score = self.extra_params.get("perfect_fitness_score", None)
        if perfect_score is not None and len(self.fitnesses) > 0:
            best_fit = max(self.fitnesses) if self.maximize else min(self.fitnesses)
            if np.isclose(best_fit, perfect_score, rtol=1e-8, atol=1e-8):
                return True

        # 5. stop_condition externa (función definida por el usuario)
        if self.stop_condition is not None:
            try:
                if self.stop_condition(self):
                    return True
            except Exception as e:
                print(f"[Advertencia] Error en stop_condition externa: {e}")

        return False

    def get_best(self) -> Tuple[Optional[Any], Optional[float], Optional["ProgramTree"]]:
        """
        Devuelve una tupla con el mejor individuo de la población:
            (mejor_solution, mejor_fitness, mejor_tree)
        """
        if not self.population or not self.fitnesses:
            return None, None, None

        # Seleccionar mejor índice según modo (max/min)
        if self.maximize:
            best_idx = int(np.argmax(self.fitnesses))
        else:
            best_idx = int(np.argmin(self.fitnesses))

        best_tree = self.population[best_idx]
        best_fitness = self.fitnesses[best_idx]

        try:
            best_solution = best_tree.decode()
        except Exception:
            # Si no se puede decodificar (por estructura del árbol), se devuelve el árbol directamente
            best_solution = None

        return best_solution, best_fitness, best_tree

    def record_history(self) -> None:
        """
        Registra estadísticas por generación:
        Incluye best, worst, mean, median, std, min, max, generación actual y evaluaciones.
        """
        if not self.fitnesses:
            return

        stats = {
            "generation": self.generation,
            "evaluations": self.evaluations,
            "best_fitness": float(max(self.fitnesses) if self.maximize else min(self.fitnesses)),
            "worst_fitness": float(min(self.fitnesses) if self.maximize else max(self.fitnesses)),
            "mean_fitness": float(np.mean(self.fitnesses)),
            "median_fitness": float(np.median(self.fitnesses)),
            "std_fitness": float(np.std(self.fitnesses)),
            "min_fitness": float(np.min(self.fitnesses)),
            "max_fitness": float(np.max(self.fitnesses)),
        }

        # Guarda también el árbol y solución del mejor individuo (referencia)
        _, best_fit, best_tree = self.get_best()
        stats["best_tree"] = best_tree
        stats["best_fit"] = best_fit

        self.history.append(stats)

    def plot_history(self, title: str = "Evolución del fitness", save_path: str = None) -> None:
        """
        Dibuja la evolución del fitness a lo largo de las generaciones.
        Muestra media, mejor y peor fitness en cada generación.
        Si save_path se proporciona, guarda la figura en disco.
        """
        if not self.history:
            print("No hay datos de historia para graficar.")
            return

        gens = [h["generation"] for h in self.history]
        best = [h["best_fitness"] for h in self.history]
        mean = [h["mean_fitness"] for h in self.history]
        worst = [h["worst_fitness"] for h in self.history]

        plt.figure(figsize=(8, 5))
        plt.plot(gens, best, label="Mejor fitness", linewidth=2)
        plt.plot(gens, mean, label="Fitness medio", linestyle="--")
        plt.plot(gens, worst, label="Peor fitness", linestyle=":")
        plt.xlabel("Generación")
        plt.ylabel("Fitness")
        plt.title(title)
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path, dpi=300)
            print(f"Historial de fitness guardado en '{save_path}'")

        plt.show()

    def deepcopy_tree(self, tree: ProgramTree) -> ProgramTree:
        """
        Copia profunda del árbol (helper local).
        """
        return copy.deepcopy(tree)
    
    def print_tree(self, node: 'Node', prefix: str = "", is_last: bool = True, depth: int = 0) -> None:
        """
        🧩 Imprime el árbol de programación genética en formato textual (ASCII tree).

        Parámetros
        ----------
        node : Node
            Nodo raíz o subnodo a imprimir.
        prefix : str
            Prefijo usado para las ramas (se maneja automáticamente en la recursión).
        is_last : bool
            Indica si el nodo es el último hijo del padre.
        depth : int
            Profundidad actual (solo informativa).
        """
        branch = "└── " if is_last else "├── "
        print(prefix + branch + f"{node.symbol}")

        # Calcular nuevo prefijo para los hijos
        new_prefix = prefix + ("    " if is_last else "│   ")

        # Recorrer hijos (si existen)
        for i, child in enumerate(node.children):
            is_last_child = (i == len(node.children) - 1)
            self.print_tree(child, new_prefix, is_last_child,depth+1)