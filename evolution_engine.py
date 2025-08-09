"""
High-Dimensional Evolution Engine for Genetic Programming of Jokes
Main evolutionary algorithm with population management, parallel evolution, and checkpointing.
"""

import numpy as np
import json
import pickle
import os
import time
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass, asdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import threading
import logging
from enum import Enum

from phenotype_genome_encoder import JokeGenome, PhenotypeGenomeEncoder
from fitness_evaluator_37d import FitnessEvaluator37D, FitnessMetrics


class EvolutionState(Enum):
    """Evolution process states"""
    INITIALIZING = "initializing"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class EvolutionConfig:
    """Configuration for evolution parameters"""
    population_size: int = 1000
    max_generations: int = 1000
    tournament_size: int = 5
    crossover_probability: float = 0.7
    uniform_crossover_probability: float = 0.3
    base_mutation_rate: float = 0.02
    hypermutation_rate: float = 0.15
    hypermutation_threshold: float = 0.1  # Fitness threshold for hypermutation
    diversity_bonus_weight: float = 0.1
    elite_size: int = 50  # Top individuals preserved each generation
    parallel_processes: int = 4
    checkpoint_interval: int = 10  # Save every N generations
    convergence_threshold: float = 0.001  # Stop if improvement < threshold for 50 generations
    convergence_patience: int = 50


@dataclass
class Individual:
    """Individual in the population"""
    genome: JokeGenome
    fitness_metrics: Optional[FitnessMetrics] = None
    age: int = 0  # Generations since creation
    parent_ids: Optional[Tuple[str, str]] = None
    mutation_history: List[str] = None
    
    def __post_init__(self):
        if self.mutation_history is None:
            self.mutation_history = []
        # Generate unique ID based on genome
        import hashlib
        genome_str = str(self.genome.full_genome.tolist())
        self.id = hashlib.md5(genome_str.encode()).hexdigest()[:16]
    
    @property
    def fitness(self) -> float:
        """Overall fitness score"""
        return self.fitness_metrics.overall_fitness if self.fitness_metrics else 0.0
    
    @property
    def fitness_vector(self) -> np.ndarray:
        """37D fitness vector"""
        return self.fitness_metrics.fitness_vector if self.fitness_metrics else np.zeros(37)


@dataclass 
class Population:
    """Population container with statistics"""
    individuals: List[Individual]
    generation: int = 0
    
    @property
    def size(self) -> int:
        return len(self.individuals)
    
    @property
    def fitness_stats(self) -> Dict[str, float]:
        """Population fitness statistics"""
        if not self.individuals or not self.individuals[0].fitness_metrics:
            return {'mean': 0.0, 'std': 0.0, 'max': 0.0, 'min': 0.0}
        
        fitnesses = [ind.fitness for ind in self.individuals]
        return {
            'mean': np.mean(fitnesses),
            'std': np.std(fitnesses),
            'max': np.max(fitnesses),
            'min': np.min(fitnesses)
        }
    
    @property
    def diversity_score(self) -> float:
        """Population diversity in 37D space"""
        if len(self.individuals) < 2:
            return 0.0
        
        fitness_vectors = np.array([ind.fitness_vector for ind in self.individuals])
        # Calculate mean pairwise Euclidean distance
        distances = []
        for i in range(len(fitness_vectors)):
            for j in range(i + 1, len(fitness_vectors)):
                dist = np.linalg.norm(fitness_vectors[i] - fitness_vectors[j])
                distances.append(dist)
        
        return np.mean(distances) if distances else 0.0
    
    def get_elite(self, n: int) -> List[Individual]:
        """Get top N individuals by fitness"""
        return sorted(self.individuals, key=lambda x: x.fitness, reverse=True)[:n]
    
    def add_individual(self, individual: Individual):
        """Add individual to population"""
        self.individuals.append(individual)
    
    def remove_individual(self, individual_id: str):
        """Remove individual by ID"""
        self.individuals = [ind for ind in self.individuals if ind.id != individual_id]


@dataclass
class GenerationStats:
    """Statistics for a single generation"""
    generation: int
    population_size: int
    fitness_stats: Dict[str, float]
    diversity_score: float
    best_individual_id: str
    mutation_rates: Dict[str, float]
    selection_pressure: float
    convergence_metric: float
    timestamp: float
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EvolutionEngine:
    """High-dimensional evolution engine for joke genetic programming"""
    
    def __init__(self, config: EvolutionConfig, save_dir: str = "./evolution_checkpoints"):
        self.config = config
        self.save_dir = save_dir
        self.state = EvolutionState.INITIALIZING
        
        # Initialize components
        self.encoder = PhenotypeGenomeEncoder()
        self.evaluator = FitnessEvaluator37D(enable_caching=True)
        
        # Evolution tracking
        self.current_generation = 0
        self.population: Optional[Population] = None
        self.generation_stats: List[GenerationStats] = []
        self.best_individual: Optional[Individual] = None
        self.convergence_counter = 0
        
        # Adaptive parameters
        self.current_mutation_rate = config.base_mutation_rate
        self.selection_pressure = 1.0
        
        # Parallel processing
        self.executor: Optional[ProcessPoolExecutor] = None
        
        # Setup logging
        self._setup_logging()
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
    
    def _setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(self.save_dir, 'evolution.log')),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger('EvolutionEngine')
    
    def initialize_population(self, seed_jokes: Optional[List[str]] = None) -> Population:
        """Initialize population with random or seeded genomes"""
        self.logger.info(f"Initializing population of size {self.config.population_size}")
        
        individuals = []
        
        # Add seed jokes if provided
        if seed_jokes:
            for joke in seed_jokes[:self.config.population_size // 2]:
                genome = self.encoder.encode_joke_text(joke)
                individual = Individual(genome=genome)
                individuals.append(individual)
        
        # Fill rest with random genomes
        while len(individuals) < self.config.population_size:
            genome = self.encoder.generate_random_genome()
            individual = Individual(genome=genome)
            individuals.append(individual)
        
        population = Population(individuals=individuals, generation=0)
        
        # Evaluate initial population
        self._evaluate_population(population)
        
        self.population = population
        self.state = EvolutionState.RUNNING
        
        self.logger.info(f"Population initialized. Fitness stats: {population.fitness_stats}")
        return population
    
    def _evaluate_population(self, population: Population, parallel: bool = True):
        """Evaluate fitness for all individuals in population"""
        if parallel and self.config.parallel_processes > 1:
            self._evaluate_population_parallel(population)
        else:
            self._evaluate_population_sequential(population)
    
    def _evaluate_population_sequential(self, population: Population):
        """Sequential fitness evaluation"""
        for individual in population.individuals:
            if individual.fitness_metrics is None:
                individual.fitness_metrics = self.evaluator.evaluate_genome(individual.genome)
    
    def _evaluate_population_parallel(self, population: Population):
        """Parallel fitness evaluation"""
        # Find individuals that need evaluation
        unevaluated = [ind for ind in population.individuals if ind.fitness_metrics is None]
        
        if not unevaluated:
            return
        
        # Create process pool
        with ProcessPoolExecutor(max_workers=self.config.parallel_processes) as executor:
            # Submit evaluation jobs
            future_to_individual = {
                executor.submit(self._evaluate_individual_worker, ind.genome): ind
                for ind in unevaluated
            }
            
            # Collect results
            for future in as_completed(future_to_individual):
                individual = future_to_individual[future]
                try:
                    fitness_metrics = future.result()
                    individual.fitness_metrics = fitness_metrics
                except Exception as e:
                    self.logger.error(f"Error evaluating individual {individual.id}: {e}")
                    # Assign minimal fitness
                    individual.fitness_metrics = FitnessMetrics(
                        fitness_vector=np.zeros(37),
                        sub_scores={},
                        confidence_scores=np.zeros(37),
                        evaluation_metadata={'error': str(e)}
                    )
    
    @staticmethod
    def _evaluate_individual_worker(genome: JokeGenome) -> FitnessMetrics:
        """Worker function for parallel evaluation"""
        evaluator = FitnessEvaluator37D(enable_caching=False)  # No shared cache in workers
        return evaluator.evaluate_genome(genome)
    
    def evolve(self, generations: Optional[int] = None) -> Population:
        """Run evolution for specified generations"""
        if not self.population:
            raise ValueError("Population not initialized. Call initialize_population() first.")
        
        max_gens = generations or self.config.max_generations
        self.logger.info(f"Starting evolution for {max_gens} generations")
        
        try:
            while self.current_generation < max_gens and not self._should_stop():
                self._evolve_generation()
                
                # Update best individual
                best_in_generation = max(self.population.individuals, key=lambda x: x.fitness)
                if not self.best_individual or best_in_generation.fitness > self.best_individual.fitness:
                    self.best_individual = best_in_generation
                    self.convergence_counter = 0
                else:
                    self.convergence_counter += 1
                
                # Log progress
                stats = self.population.fitness_stats
                self.logger.info(
                    f"Generation {self.current_generation}: "
                    f"Best={stats['max']:.4f}, Mean={stats['mean']:.4f}, "
                    f"Diversity={self.population.diversity_score:.4f}"
                )
                
                # Record generation statistics
                self._record_generation_stats()
                
                # Checkpoint
                if self.current_generation % self.config.checkpoint_interval == 0:
                    self.save_checkpoint()
                
                self.current_generation += 1
            
            self.state = EvolutionState.COMPLETED
            self.logger.info(f"Evolution completed after {self.current_generation} generations")
            
        except Exception as e:
            self.state = EvolutionState.ERROR
            self.logger.error(f"Evolution failed: {e}")
            raise
        
        return self.population
    
    def _evolve_generation(self):
        """Evolve population for one generation"""
        # Import here to avoid circular imports
        from selection_algorithms import TournamentSelector37D
        from mutation_operators import MutationOperator
        
        # Create new generation
        new_individuals = []
        
        # Preserve elite
        elite = self.population.get_elite(self.config.elite_size)
        for individual in elite:
            # Age elite individuals
            new_individual = Individual(
                genome=individual.genome,
                fitness_metrics=individual.fitness_metrics,
                age=individual.age + 1,
                parent_ids=individual.parent_ids,
                mutation_history=individual.mutation_history.copy()
            )
            new_individuals.append(new_individual)
        
        # Create selector and mutator
        selector = TournamentSelector37D(
            tournament_size=self.config.tournament_size,
            diversity_bonus_weight=self.config.diversity_bonus_weight
        )
        
        mutator = MutationOperator(
            base_mutation_rate=self.current_mutation_rate,
            hypermutation_rate=self.config.hypermutation_rate
        )
        
        # Generate offspring to fill population
        while len(new_individuals) < self.config.population_size:
            # Selection
            parent1 = selector.select_individual(self.population.individuals)
            parent2 = selector.select_individual(self.population.individuals)
            
            # Crossover
            child1_genome, child2_genome = self._crossover(parent1.genome, parent2.genome)
            
            # Mutation
            should_hypermutate1 = parent1.fitness < self.config.hypermutation_threshold
            should_hypermutate2 = parent2.fitness < self.config.hypermutation_threshold
            
            mutated_genome1 = mutator.mutate_genome(child1_genome, hypermutation=should_hypermutate1)
            mutated_genome2 = mutator.mutate_genome(child2_genome, hypermutation=should_hypermutate2)
            
            # Create offspring
            child1 = Individual(
                genome=mutated_genome1,
                parent_ids=(parent1.id, parent2.id),
                mutation_history=[]
            )
            child2 = Individual(
                genome=mutated_genome2,
                parent_ids=(parent1.id, parent2.id),
                mutation_history=[]
            )
            
            new_individuals.extend([child1, child2])
        
        # Trim to exact population size
        new_individuals = new_individuals[:self.config.population_size]
        
        # Create new population
        new_population = Population(individuals=new_individuals, generation=self.current_generation + 1)
        
        # Evaluate new individuals
        self._evaluate_population(new_population)
        
        # Update population
        self.population = new_population
        
        # Adapt parameters
        self._adapt_parameters()
    
    def _crossover(self, parent1: JokeGenome, parent2: JokeGenome) -> Tuple[JokeGenome, JokeGenome]:
        """Perform crossover between two genomes"""
        if np.random.random() < self.config.crossover_probability:
            # Weighted chromosome exchange
            return self._weighted_chromosome_crossover(parent1, parent2)
        elif np.random.random() < self.config.uniform_crossover_probability:
            # Uniform gene crossover
            return self._uniform_gene_crossover(parent1, parent2)
        else:
            # No crossover - return copies
            return parent1, parent2
    
    def _weighted_chromosome_crossover(self, parent1: JokeGenome, parent2: JokeGenome) -> Tuple[JokeGenome, JokeGenome]:
        """Weighted chromosome exchange crossover"""
        # Calculate fitness weights
        fitness1 = parent1.fitness_vector.sum() if parent1.fitness_vector is not None else 0
        fitness2 = parent2.fitness_vector.sum() if parent2.fitness_vector is not None else 0
        total_fitness = fitness1 + fitness2
        
        if total_fitness > 0:
            weight1 = fitness1 / total_fitness
            weight2 = fitness2 / total_fitness
        else:
            weight1 = weight2 = 0.5
        
        # Choose crossover points for each chromosome type
        structure_crossover = np.random.randint(1, len(parent1.structure_genes))
        content_crossover = np.random.randint(1, len(parent1.content_genes))
        style_crossover = np.random.randint(1, len(parent1.style_genes))
        
        # Create offspring chromosomes
        child1_structure = np.concatenate([
            parent1.structure_genes[:structure_crossover],
            parent2.structure_genes[structure_crossover:]
        ])
        child1_content = np.concatenate([
            parent1.content_genes[:content_crossover],
            parent2.content_genes[content_crossover:]
        ])
        child1_style = np.concatenate([
            parent1.style_genes[:style_crossover],
            parent2.style_genes[style_crossover:]
        ])
        
        child2_structure = np.concatenate([
            parent2.structure_genes[:structure_crossover],
            parent1.structure_genes[structure_crossover:]
        ])
        child2_content = np.concatenate([
            parent2.content_genes[:content_crossover],
            parent1.content_genes[content_crossover:]
        ])
        child2_style = np.concatenate([
            parent2.style_genes[:style_crossover],
            parent1.style_genes[style_crossover:]
        ])
        
        child1 = JokeGenome(
            structure_genes=child1_structure,
            content_genes=child1_content,
            style_genes=child1_style
        )
        
        child2 = JokeGenome(
            structure_genes=child2_structure,
            content_genes=child2_content,
            style_genes=child2_style
        )
        
        return child1, child2
    
    def _uniform_gene_crossover(self, parent1: JokeGenome, parent2: JokeGenome) -> Tuple[JokeGenome, JokeGenome]:
        """Uniform gene-level crossover"""
        # Create masks for each chromosome type
        structure_mask = np.random.random(len(parent1.structure_genes)) < 0.5
        content_mask = np.random.random(len(parent1.content_genes)) < 0.5
        style_mask = np.random.random(len(parent1.style_genes)) < 0.5
        
        # Apply masks
        child1_structure = np.where(structure_mask, parent1.structure_genes, parent2.structure_genes)
        child1_content = np.where(content_mask, parent1.content_genes, parent2.content_genes)
        child1_style = np.where(style_mask, parent1.style_genes, parent2.style_genes)
        
        child2_structure = np.where(structure_mask, parent2.structure_genes, parent1.structure_genes)
        child2_content = np.where(content_mask, parent2.content_genes, parent1.content_genes)
        child2_style = np.where(style_mask, parent2.style_genes, parent1.style_genes)
        
        child1 = JokeGenome(
            structure_genes=child1_structure,
            content_genes=child1_content,
            style_genes=child1_style
        )
        
        child2 = JokeGenome(
            structure_genes=child2_structure,
            content_genes=child2_content,
            style_genes=child2_style
        )
        
        return child1, child2
    
    def _adapt_parameters(self):
        """Adapt evolution parameters based on population performance"""
        # Adapt mutation rate based on diversity
        diversity = self.population.diversity_score
        target_diversity = 0.5  # Target diversity level
        
        if diversity < target_diversity * 0.5:
            # Low diversity - increase mutation
            self.current_mutation_rate = min(
                self.current_mutation_rate * 1.1, 
                self.config.hypermutation_rate
            )
        elif diversity > target_diversity * 1.5:
            # High diversity - decrease mutation
            self.current_mutation_rate = max(
                self.current_mutation_rate * 0.9,
                self.config.base_mutation_rate * 0.5
            )
        
        # Adapt selection pressure based on convergence
        if self.convergence_counter > 20:
            self.selection_pressure = min(self.selection_pressure * 1.05, 2.0)
        else:
            self.selection_pressure = max(self.selection_pressure * 0.98, 0.5)
    
    def _should_stop(self) -> bool:
        """Check if evolution should stop early"""
        # Convergence check
        if self.convergence_counter >= self.config.convergence_patience:
            self.logger.info(f"Early stopping: convergence after {self.convergence_counter} generations")
            return True
        
        # Check if fitness is good enough (optional - could add threshold)
        if self.best_individual and self.best_individual.fitness > 0.95:
            self.logger.info("Early stopping: high fitness achieved")
            return True
        
        return False
    
    def _record_generation_stats(self):
        """Record statistics for current generation"""
        stats = GenerationStats(
            generation=self.current_generation,
            population_size=self.population.size,
            fitness_stats=self.population.fitness_stats,
            diversity_score=self.population.diversity_score,
            best_individual_id=self.best_individual.id if self.best_individual else "",
            mutation_rates={'current': self.current_mutation_rate},
            selection_pressure=self.selection_pressure,
            convergence_metric=self.convergence_counter,
            timestamp=time.time()
        )
        self.generation_stats.append(stats)
    
    def save_checkpoint(self, filename: Optional[str] = None):
        """Save evolution checkpoint"""
        if not filename:
            filename = f"checkpoint_gen_{self.current_generation}.pkl"
        
        filepath = os.path.join(self.save_dir, filename)
        
        checkpoint_data = {
            'config': self.config,
            'current_generation': self.current_generation,
            'population': self.population,
            'generation_stats': self.generation_stats,
            'best_individual': self.best_individual,
            'convergence_counter': self.convergence_counter,
            'current_mutation_rate': self.current_mutation_rate,
            'selection_pressure': self.selection_pressure,
            'state': self.state
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(checkpoint_data, f)
        
        # Also save human-readable summary
        summary_filepath = filepath.replace('.pkl', '_summary.json')
        summary = {
            'generation': self.current_generation,
            'population_size': self.population.size if self.population else 0,
            'best_fitness': self.best_individual.fitness if self.best_individual else 0,
            'fitness_stats': self.population.fitness_stats if self.population else {},
            'diversity_score': self.population.diversity_score if self.population else 0,
            'mutation_rate': self.current_mutation_rate,
            'convergence_counter': self.convergence_counter
        }
        
        with open(summary_filepath, 'w') as f:
            json.dump(summary, f, indent=2)
        
        self.logger.info(f"Checkpoint saved: {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load evolution checkpoint"""
        with open(filepath, 'rb') as f:
            checkpoint_data = pickle.load(f)
        
        self.config = checkpoint_data['config']
        self.current_generation = checkpoint_data['current_generation']
        self.population = checkpoint_data['population']
        self.generation_stats = checkpoint_data['generation_stats']
        self.best_individual = checkpoint_data['best_individual']
        self.convergence_counter = checkpoint_data['convergence_counter']
        self.current_mutation_rate = checkpoint_data['current_mutation_rate']
        self.selection_pressure = checkpoint_data['selection_pressure']
        self.state = checkpoint_data['state']
        
        self.logger.info(f"Checkpoint loaded: {filepath}")
        self.logger.info(f"Resumed at generation {self.current_generation}")
    
    def get_evolution_summary(self) -> Dict[str, Any]:
        """Get comprehensive evolution summary"""
        return {
            'config': asdict(self.config),
            'current_generation': self.current_generation,
            'state': self.state.value,
            'population_stats': self.population.fitness_stats if self.population else {},
            'best_individual': {
                'id': self.best_individual.id,
                'fitness': self.best_individual.fitness,
                'age': self.best_individual.age,
                'category_scores': self.best_individual.fitness_metrics.category_scores
            } if self.best_individual else None,
            'diversity_score': self.population.diversity_score if self.population else 0,
            'convergence_counter': self.convergence_counter,
            'adaptive_parameters': {
                'mutation_rate': self.current_mutation_rate,
                'selection_pressure': self.selection_pressure
            },
            'generation_history': [stats.to_dict() for stats in self.generation_stats[-10:]]  # Last 10 generations
        }
    
    def get_best_jokes_analysis(self, n: int = 10) -> List[Dict[str, Any]]:
        """Get analysis of top N jokes"""
        if not self.population:
            return []
        
        top_individuals = self.population.get_elite(n)
        analyses = []
        
        for individual in top_individuals:
            features = self.encoder.decode_genome_to_joke_features(individual.genome)
            analysis = {
                'individual_id': individual.id,
                'fitness': individual.fitness,
                'age': individual.age,
                'fitness_vector': individual.fitness_vector.tolist(),
                'category_scores': individual.fitness_metrics.category_scores,
                'top_dimensions': individual.fitness_metrics.get_top_dimensions(5),
                'genome_features': features,
                'parent_ids': individual.parent_ids,
                'mutation_count': len(individual.mutation_history)
            }
            analyses.append(analysis)
        
        return analyses
    
    def pause_evolution(self):
        """Pause the evolution process"""
        if self.state == EvolutionState.RUNNING:
            self.state = EvolutionState.PAUSED
            self.logger.info("Evolution paused")
    
    def resume_evolution(self):
        """Resume the evolution process"""
        if self.state == EvolutionState.PAUSED:
            self.state = EvolutionState.RUNNING
            self.logger.info("Evolution resumed")
    
    def stop_evolution(self):
        """Stop the evolution process"""
        self.state = EvolutionState.COMPLETED
        if self.executor:
            self.executor.shutdown(wait=False)
        self.logger.info("Evolution stopped")


# Utility functions for running evolution experiments

def run_evolution_experiment(
    config: EvolutionConfig,
    seed_jokes: Optional[List[str]] = None,
    experiment_name: str = "joke_evolution",
    save_dir: str = "./evolution_experiments"
) -> EvolutionEngine:
    """Run a complete evolution experiment"""
    
    experiment_dir = os.path.join(save_dir, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Create engine
    engine = EvolutionEngine(config, save_dir=experiment_dir)
    
    # Initialize population
    engine.initialize_population(seed_jokes)
    
    # Run evolution
    final_population = engine.evolve()
    
    # Save final results
    engine.save_checkpoint("final_checkpoint.pkl")
    
    # Save experiment summary
    summary = engine.get_evolution_summary()
    with open(os.path.join(experiment_dir, "experiment_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)
    
    return engine


def compare_evolution_experiments(experiment_dirs: List[str]) -> Dict[str, Any]:
    """Compare results from multiple evolution experiments"""
    comparison = {
        'experiments': {},
        'best_overall': None,
        'convergence_comparison': {},
        'diversity_comparison': {}
    }
    
    for exp_dir in experiment_dirs:
        summary_path = os.path.join(exp_dir, "experiment_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, 'r') as f:
                summary = json.load(f)
            
            exp_name = os.path.basename(exp_dir)
            comparison['experiments'][exp_name] = summary
            
            # Track best overall
            if summary.get('best_individual'):
                best_fitness = summary['best_individual']['fitness']
                if not comparison['best_overall'] or best_fitness > comparison['best_overall']['fitness']:
                    comparison['best_overall'] = {
                        'experiment': exp_name,
                        'fitness': best_fitness,
                        'generation': summary['current_generation']
                    }
    
    return comparison


if __name__ == "__main__":
    # Example usage
    config = EvolutionConfig(
        population_size=100,  # Smaller for testing
        max_generations=50,
        tournament_size=3,
        parallel_processes=2
    )
    
    seed_jokes = [
        "Why don't scientists trust atoms? Because they make up everything!",
        "I told my wife she was drawing her eyebrows too high. She looked surprised.",
        "Why don't eggs tell jokes? They'd crack each other up!"
    ]
    
    # Run experiment
    engine = run_evolution_experiment(
        config=config,
        seed_jokes=seed_jokes,
        experiment_name="test_evolution"
    )
    
    print("Evolution completed!")
    print(f"Best fitness: {engine.best_individual.fitness:.4f}")
    print(f"Generations: {engine.current_generation}")
    
    # Get analysis of best jokes
    top_analyses = engine.get_best_jokes_analysis(5)
    print(f"\nTop 5 individuals:")
    for i, analysis in enumerate(top_analyses):
        print(f"{i+1}. Fitness: {analysis['fitness']:.4f}, Age: {analysis['age']}")