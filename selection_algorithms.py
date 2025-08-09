"""
Selection Algorithms for 37-Dimensional Joke Evolution
Tournament selection and mate selection in high-dimensional fitness space with diversity bonus.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass
from enum import Enum
import random
from abc import ABC, abstractmethod

from phenotype_genome_encoder import JokeGenome
from fitness_evaluator_37d import FitnessMetrics


class SelectionMethod(Enum):
    """Types of selection methods"""
    TOURNAMENT = "tournament"
    ROULETTE = "roulette"  
    RANK = "rank"
    ELITIST = "elitist"
    CROWDING_DISTANCE = "crowding_distance"
    NSGA2 = "nsga2"
    SPEA2 = "spea2"


@dataclass
class SelectionConfig:
    """Configuration for selection parameters"""
    tournament_size: int = 5
    diversity_bonus_weight: float = 0.1
    crowding_distance_weight: float = 0.2
    elitism_ratio: float = 0.1
    rank_selection_pressure: float = 1.5
    multi_objective_weights: Optional[Dict[str, float]] = None


class Individual:
    """Individual wrapper for selection algorithms"""
    def __init__(self, genome: JokeGenome, fitness_metrics: FitnessMetrics, individual_id: str = ""):
        self.genome = genome
        self.fitness_metrics = fitness_metrics
        self.id = individual_id
        
        # Selection-specific attributes
        self.crowding_distance = 0.0
        self.rank = 0
        self.domination_count = 0
        self.dominated_solutions = []
        
    @property
    def fitness(self) -> float:
        return self.fitness_metrics.overall_fitness
    
    @property
    def fitness_vector(self) -> np.ndarray:
        return self.fitness_metrics.fitness_vector


class SelectionAlgorithm(ABC):
    """Abstract base class for selection algorithms"""
    
    def __init__(self, config: SelectionConfig):
        self.config = config
    
    @abstractmethod
    def select_individual(self, population: List[Individual]) -> Individual:
        """Select a single individual from population"""
        pass
    
    @abstractmethod
    def select_population(self, population: List[Individual], n: int) -> List[Individual]:
        """Select n individuals from population"""
        pass


class TournamentSelector37D(SelectionAlgorithm):
    """Tournament selection optimized for 37-dimensional fitness space"""
    
    def __init__(self, tournament_size: int = 5, diversity_bonus_weight: float = 0.1):
        config = SelectionConfig(
            tournament_size=tournament_size,
            diversity_bonus_weight=diversity_bonus_weight
        )
        super().__init__(config)
        
        # Track selection history for adaptive diversity
        self.selection_history = []
        self.population_center = None
        
    def select_individual(self, population: List[Individual]) -> Individual:
        """Select individual using 37D tournament selection"""
        if len(population) < self.config.tournament_size:
            return random.choice(population)
        
        # Select tournament participants
        tournament = random.sample(population, self.config.tournament_size)
        
        # Calculate fitness with diversity bonus
        enhanced_fitnesses = []
        for individual in tournament:
            base_fitness = individual.fitness
            diversity_bonus = self._calculate_diversity_bonus(individual, population)
            enhanced_fitness = base_fitness + self.config.diversity_bonus_weight * diversity_bonus
            enhanced_fitnesses.append(enhanced_fitness)
        
        # Select winner
        winner_idx = np.argmax(enhanced_fitnesses)
        winner = tournament[winner_idx]
        
        # Track selection
        self._track_selection(winner, population)
        
        return winner
    
    def select_population(self, population: List[Individual], n: int) -> List[Individual]:
        """Select n individuals using tournament selection"""
        selected = []
        for _ in range(n):
            individual = self.select_individual(population)
            selected.append(individual)
        return selected
    
    def _calculate_diversity_bonus(self, individual: Individual, population: List[Individual]) -> float:
        """Calculate diversity bonus based on distance from population center"""
        if self.population_center is None:
            self._update_population_center(population)
        
        # Calculate Euclidean distance from population center in 37D space
        distance = np.linalg.norm(individual.fitness_vector - self.population_center)
        
        # Normalize distance to 0-1 range
        max_possible_distance = np.sqrt(37)  # Maximum possible distance in 37D unit hypercube
        normalized_distance = distance / max_possible_distance
        
        return normalized_distance
    
    def _update_population_center(self, population: List[Individual]):
        """Update the population center in 37D fitness space"""
        if not population:
            self.population_center = np.zeros(37)
            return
        
        fitness_matrix = np.array([ind.fitness_vector for ind in population])
        self.population_center = np.mean(fitness_matrix, axis=0)
    
    def _track_selection(self, selected_individual: Individual, population: List[Individual]):
        """Track selection for adaptive diversity management"""
        selection_record = {
            'individual_id': selected_individual.id,
            'fitness': selected_individual.fitness,
            'diversity_score': self._calculate_diversity_bonus(selected_individual, population)
        }
        self.selection_history.append(selection_record)
        
        # Keep history bounded
        if len(self.selection_history) > 1000:
            self.selection_history = self.selection_history[-800:]
    
    def adaptive_tournament_size(self, generation: int, population_diversity: float) -> int:
        """Adapt tournament size based on population state"""
        base_size = self.config.tournament_size
        
        # Increase tournament size (selection pressure) for low diversity
        diversity_factor = max(0.5, 1.0 - population_diversity)
        
        # Decrease tournament size over time (cooling)
        cooling_factor = max(0.5, 1.0 - generation / 1000.0)
        
        adaptive_size = int(base_size * diversity_factor * cooling_factor)
        return max(2, min(adaptive_size, len(self.selection_history)))
    
    def multi_objective_tournament(self, population: List[Individual], objectives: List[str]) -> Individual:
        """Tournament selection considering multiple fitness objectives"""
        if len(population) < self.config.tournament_size:
            return random.choice(population)
        
        tournament = random.sample(population, self.config.tournament_size)
        
        # Calculate weighted multi-objective fitness
        weights = self.config.multi_objective_weights or {}
        default_weight = 1.0 / len(objectives)
        
        best_individual = None
        best_score = float('-inf')
        
        for individual in tournament:
            category_scores = individual.fitness_metrics.category_scores
            weighted_score = 0.0
            
            for objective in objectives:
                weight = weights.get(objective, default_weight)
                score = category_scores.get(objective, 0.0)
                weighted_score += weight * score
            
            # Add diversity bonus
            diversity_bonus = self._calculate_diversity_bonus(individual, population)
            final_score = weighted_score + self.config.diversity_bonus_weight * diversity_bonus
            
            if final_score > best_score:
                best_score = final_score
                best_individual = individual
        
        return best_individual or tournament[0]


class RouletteWheelSelector(SelectionAlgorithm):
    """Roulette wheel selection for 37D fitness space"""
    
    def select_individual(self, population: List[Individual]) -> Individual:
        """Select individual using fitness-proportionate selection"""
        if not population:
            raise ValueError("Cannot select from empty population")
        
        # Get fitness values and handle negative fitness
        fitnesses = np.array([ind.fitness for ind in population])
        min_fitness = np.min(fitnesses)
        
        # Shift fitnesses to be non-negative
        if min_fitness < 0:
            fitnesses = fitnesses - min_fitness + 0.1
        
        # Calculate selection probabilities
        total_fitness = np.sum(fitnesses)
        if total_fitness == 0:
            return random.choice(population)
        
        probabilities = fitnesses / total_fitness
        
        # Roulette wheel selection
        r = np.random.random()
        cumulative_prob = 0.0
        
        for i, individual in enumerate(population):
            cumulative_prob += probabilities[i]
            if r <= cumulative_prob:
                return individual
        
        return population[-1]  # Fallback
    
    def select_population(self, population: List[Individual], n: int) -> List[Individual]:
        """Select n individuals using roulette wheel selection"""
        return [self.select_individual(population) for _ in range(n)]


class RankBasedSelector(SelectionAlgorithm):
    """Rank-based selection to handle negative fitness values"""
    
    def select_individual(self, population: List[Individual]) -> Individual:
        """Select individual using rank-based selection"""
        if not population:
            raise ValueError("Cannot select from empty population")
        
        # Sort population by fitness (ascending)
        sorted_population = sorted(population, key=lambda x: x.fitness)
        
        # Assign ranks (1 = worst, n = best)
        n = len(sorted_population)
        selection_pressure = self.config.rank_selection_pressure
        
        # Calculate rank-based probabilities
        probabilities = []
        for rank in range(1, n + 1):
            prob = (2 - selection_pressure + 2 * (selection_pressure - 1) * (rank - 1) / (n - 1)) / n
            probabilities.append(prob)
        
        # Select based on probabilities
        r = np.random.random()
        cumulative_prob = 0.0
        
        for i, prob in enumerate(probabilities):
            cumulative_prob += prob
            if r <= cumulative_prob:
                return sorted_population[i]
        
        return sorted_population[-1]
    
    def select_population(self, population: List[Individual], n: int) -> List[Individual]:
        """Select n individuals using rank-based selection"""
        return [self.select_individual(population) for _ in range(n)]


class NSGA2Selector(SelectionAlgorithm):
    """NSGA-II selection for multi-objective optimization in 37D space"""
    
    def __init__(self, config: SelectionConfig):
        super().__init__(config)
        self.objective_functions = self._define_objective_functions()
    
    def _define_objective_functions(self) -> List[Callable]:
        """Define objective functions for multi-objective optimization"""
        return [
            lambda ind: ind.fitness_metrics.category_scores['humor_effectiveness'],
            lambda ind: ind.fitness_metrics.category_scores['audience_appeal'],
            lambda ind: ind.fitness_metrics.category_scores['technical_quality'],
            lambda ind: ind.fitness_metrics.category_scores['artistic_merit'],
            lambda ind: ind.fitness_metrics.category_scores['ethical_social']
        ]
    
    def select_population(self, population: List[Individual], n: int) -> List[Individual]:
        """Select population using NSGA-II algorithm"""
        # Perform non-dominated sorting
        fronts = self._fast_non_dominated_sort(population)
        
        # Calculate crowding distance for each front
        for front in fronts:
            self._calculate_crowding_distance(front)
        
        # Select individuals
        selected = []
        front_idx = 0
        
        while len(selected) < n and front_idx < len(fronts):
            front = fronts[front_idx]
            
            if len(selected) + len(front) <= n:
                # Add entire front
                selected.extend(front)
            else:
                # Add best individuals from front based on crowding distance
                remaining = n - len(selected)
                front_sorted = sorted(front, key=lambda x: x.crowding_distance, reverse=True)
                selected.extend(front_sorted[:remaining])
            
            front_idx += 1
        
        return selected
    
    def select_individual(self, population: List[Individual]) -> Individual:
        """Select individual using NSGA-II tournament"""
        if len(population) < 2:
            return random.choice(population) if population else None
        
        # Select two random individuals
        ind1, ind2 = random.sample(population, 2)
        
        # Tournament based on dominance and crowding distance
        if self._dominates(ind1, ind2):
            return ind1
        elif self._dominates(ind2, ind1):
            return ind2
        else:
            # Same front - select based on crowding distance
            return ind1 if ind1.crowding_distance > ind2.crowding_distance else ind2
    
    def _fast_non_dominated_sort(self, population: List[Individual]) -> List[List[Individual]]:
        """Fast non-dominated sorting algorithm"""
        for individual in population:
            individual.domination_count = 0
            individual.dominated_solutions = []
        
        fronts = [[]]
        
        for i, individual_p in enumerate(population):
            for j, individual_q in enumerate(population):
                if i != j:
                    if self._dominates(individual_p, individual_q):
                        individual_p.dominated_solutions.append(individual_q)
                    elif self._dominates(individual_q, individual_p):
                        individual_p.domination_count += 1
            
            if individual_p.domination_count == 0:
                individual_p.rank = 0
                fronts[0].append(individual_p)
        
        front_idx = 0
        while fronts[front_idx]:
            next_front = []
            for individual_p in fronts[front_idx]:
                for individual_q in individual_p.dominated_solutions:
                    individual_q.domination_count -= 1
                    if individual_q.domination_count == 0:
                        individual_q.rank = front_idx + 1
                        next_front.append(individual_q)
            
            front_idx += 1
            fronts.append(next_front)
        
        return fronts[:-1]  # Remove last empty front
    
    def _dominates(self, individual_a: Individual, individual_b: Individual) -> bool:
        """Check if individual_a dominates individual_b"""
        objectives_a = [f(individual_a) for f in self.objective_functions]
        objectives_b = [f(individual_b) for f in self.objective_functions]
        
        # A dominates B if A is better in at least one objective and not worse in any
        better_in_any = False
        worse_in_any = False
        
        for a_val, b_val in zip(objectives_a, objectives_b):
            if a_val > b_val:
                better_in_any = True
            elif a_val < b_val:
                worse_in_any = True
        
        return better_in_any and not worse_in_any
    
    def _calculate_crowding_distance(self, front: List[Individual]):
        """Calculate crowding distance for individuals in a front"""
        if len(front) == 0:
            return
        
        # Initialize crowding distances
        for individual in front:
            individual.crowding_distance = 0.0
        
        # Calculate for each objective
        for obj_idx, objective_func in enumerate(self.objective_functions):
            # Sort front by current objective
            front.sort(key=objective_func)
            
            # Set boundary points to infinite distance
            front[0].crowding_distance = float('inf')
            front[-1].crowding_distance = float('inf')
            
            # Calculate distances for intermediate points
            if len(front) > 2:
                obj_min = objective_func(front[0])
                obj_max = objective_func(front[-1])
                obj_range = obj_max - obj_min
                
                if obj_range > 0:
                    for i in range(1, len(front) - 1):
                        distance = (objective_func(front[i + 1]) - objective_func(front[i - 1])) / obj_range
                        front[i].crowding_distance += distance


class MateSelector:
    """Specialized selection for mate pairing in 37D space"""
    
    def __init__(self, diversity_bonus_weight: float = 0.1):
        self.diversity_bonus_weight = diversity_bonus_weight
    
    def select_mate_pair(self, population: List[Individual], selection_method: str = "distance_based") -> Tuple[Individual, Individual]:
        """Select a pair of mates for reproduction"""
        if len(population) < 2:
            raise ValueError("Need at least 2 individuals for mate selection")
        
        if selection_method == "distance_based":
            return self._distance_based_selection(population)
        elif selection_method == "fitness_complementary":
            return self._fitness_complementary_selection(population)
        elif selection_method == "tournament_pair":
            return self._tournament_pair_selection(population)
        else:
            # Random selection fallback
            return tuple(random.sample(population, 2))
    
    def _distance_based_selection(self, population: List[Individual]) -> Tuple[Individual, Individual]:
        """Select mates based on Euclidean distance in 37D space"""
        # Select first parent using tournament
        tournament_selector = TournamentSelector37D()
        parent1 = tournament_selector.select_individual(population)
        
        # Select second parent based on distance from first
        distances = []
        for individual in population:
            if individual.id != parent1.id:
                distance = np.linalg.norm(individual.fitness_vector - parent1.fitness_vector)
                distances.append((individual, distance))
        
        # Balance between distance and fitness
        if distances:
            # Sort by distance (descending) for diversity
            distances.sort(key=lambda x: x[1], reverse=True)
            
            # Select from top distant candidates with fitness bias
            top_candidates = distances[:min(5, len(distances))]
            weights = [ind.fitness + self.diversity_bonus_weight * dist for ind, dist in top_candidates]
            
            # Weighted selection
            total_weight = sum(weights)
            if total_weight > 0:
                probabilities = [w / total_weight for w in weights]
                parent2 = np.random.choice([ind for ind, _ in top_candidates], p=probabilities)
            else:
                parent2 = top_candidates[0][0]
        else:
            parent2 = random.choice(population)
        
        return parent1, parent2
    
    def _fitness_complementary_selection(self, population: List[Individual]) -> Tuple[Individual, Individual]:
        """Select mates with complementary fitness profiles"""
        # Select first parent
        parent1 = max(population, key=lambda x: x.fitness)
        
        # Find individual with most complementary fitness vector
        complementary_scores = []
        for individual in population:
            if individual.id != parent1.id:
                # Calculate complementarity (negative correlation)
                correlation = np.corrcoef(parent1.fitness_vector, individual.fitness_vector)[0, 1]
                complementarity = 1.0 - abs(correlation)  # Higher score for less correlation
                combined_score = individual.fitness + self.diversity_bonus_weight * complementarity
                complementary_scores.append((individual, combined_score))
        
        if complementary_scores:
            parent2 = max(complementary_scores, key=lambda x: x[1])[0]
        else:
            parent2 = random.choice(population)
        
        return parent1, parent2
    
    def _tournament_pair_selection(self, population: List[Individual]) -> Tuple[Individual, Individual]:
        """Select both parents using tournament selection"""
        tournament_selector = TournamentSelector37D()
        
        parent1 = tournament_selector.select_individual(population)
        
        # Create temporary population without first parent for second selection
        remaining_population = [ind for ind in population if ind.id != parent1.id]
        
        if remaining_population:
            parent2 = tournament_selector.select_individual(remaining_population)
        else:
            parent2 = parent1  # Fallback (shouldn't happen with population > 1)
        
        return parent1, parent2


class AdaptiveSelectionManager:
    """Manages adaptive selection strategies during evolution"""
    
    def __init__(self):
        self.selection_history = []
        self.method_performance = {}
        self.current_method = SelectionMethod.TOURNAMENT
        
    def select_method(self, generation: int, population_diversity: float, convergence_rate: float) -> SelectionMethod:
        """Adaptively select best selection method"""
        # Early generations - use tournament for exploration
        if generation < 50:
            return SelectionMethod.TOURNAMENT
        
        # Low diversity - use methods that promote diversity
        if population_diversity < 0.3:
            return SelectionMethod.NSGA2
        
        # High convergence rate - use exploitative methods
        if convergence_rate > 0.8:
            return SelectionMethod.ELITIST
        
        # Default to tournament with adaptive parameters
        return SelectionMethod.TOURNAMENT
    
    def get_selector(self, method: SelectionMethod, config: SelectionConfig) -> SelectionAlgorithm:
        """Get selector instance for specified method"""
        if method == SelectionMethod.TOURNAMENT:
            return TournamentSelector37D(config.tournament_size, config.diversity_bonus_weight)
        elif method == SelectionMethod.ROULETTE:
            return RouletteWheelSelector(config)
        elif method == SelectionMethod.RANK:
            return RankBasedSelector(config)
        elif method == SelectionMethod.NSGA2:
            return NSGA2Selector(config)
        else:
            return TournamentSelector37D(config.tournament_size, config.diversity_bonus_weight)
    
    def update_performance(self, method: SelectionMethod, fitness_improvement: float):
        """Update performance tracking for selection methods"""
        if method not in self.method_performance:
            self.method_performance[method] = []
        
        self.method_performance[method].append(fitness_improvement)
        
        # Keep history bounded
        if len(self.method_performance[method]) > 100:
            self.method_performance[method] = self.method_performance[method][-80:]


if __name__ == "__main__":
    # Example usage and testing
    from phenotype_genome_encoder import PhenotypeGenomeEncoder, JokeGenome
    from fitness_evaluator_37d import FitnessEvaluator37D
    
    print("Testing selection algorithms...")
    
    # Create test population
    encoder = PhenotypeGenomeEncoder()
    evaluator = FitnessEvaluator37D()
    
    test_jokes = [
        "Why don't scientists trust atoms? Because they make up everything!",
        "I told my wife she was drawing her eyebrows too high. She looked surprised.",
        "Why don't eggs tell jokes? They'd crack each other up!",
        "I invented a new word: Plagiarism!",
        "Why did the scarecrow win an award? He was outstanding in his field!"
    ]
    
    # Create population
    population = []
    for i, joke in enumerate(test_jokes):
        genome = encoder.encode_joke_text(joke)
        fitness_metrics = evaluator.evaluate_genome(genome)
        individual = Individual(genome, fitness_metrics, f"joke_{i}")
        population.append(individual)
    
    print(f"Created test population of {len(population)} individuals")
    
    # Test tournament selection
    tournament_selector = TournamentSelector37D(tournament_size=3, diversity_bonus_weight=0.1)
    selected_individual = tournament_selector.select_individual(population)
    print(f"\nTournament selection result:")
    print(f"  Selected individual: {selected_individual.id}")
    print(f"  Fitness: {selected_individual.fitness:.4f}")
    
    # Test population selection
    selected_pop = tournament_selector.select_population(population, 3)
    print(f"\nSelected population (n=3):")
    for ind in selected_pop:
        print(f"  {ind.id}: {ind.fitness:.4f}")
    
    # Test NSGA-II selection
    nsga2_selector = NSGA2Selector(SelectionConfig())
    nsga2_selected = nsga2_selector.select_population(population, 3)
    print(f"\nNSGA-II selection (n=3):")
    for ind in nsga2_selected:
        print(f"  {ind.id}: {ind.fitness:.4f}, Rank: {ind.rank}, Crowding: {ind.crowding_distance:.3f}")
    
    # Test mate selection
    mate_selector = MateSelector(diversity_bonus_weight=0.1)
    parent1, parent2 = mate_selector.select_mate_pair(population, "distance_based")
    print(f"\nMate selection result:")
    print(f"  Parent 1: {parent1.id} (fitness: {parent1.fitness:.4f})")
    print(f"  Parent 2: {parent2.id} (fitness: {parent2.fitness:.4f})")
    
    distance = np.linalg.norm(parent1.fitness_vector - parent2.fitness_vector)
    print(f"  37D distance: {distance:.4f}")
    
    print("\nSelection algorithms testing completed!")