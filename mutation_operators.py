"""
Mutation Operators for High-Dimensional Joke Evolution
Dimension-specific mutations with adaptive rates for genetic programming of jokes.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass
from enum import Enum
import random

from phenotype_genome_encoder import JokeGenome


class MutationType(Enum):
    """Types of mutations available"""
    GAUSSIAN = "gaussian"
    UNIFORM = "uniform"
    BIT_FLIP = "bit_flip"
    SWAP = "swap"
    CREEP = "creep"
    POLYNOMIAL = "polynomial"
    ADAPTIVE = "adaptive"
    DIMENSIONAL = "dimensional"


@dataclass
class MutationConfig:
    """Configuration for mutation parameters"""
    base_mutation_rate: float = 0.02
    hypermutation_rate: float = 0.15
    gaussian_sigma: float = 0.1
    uniform_range: float = 0.2
    creep_step: float = 0.05
    polynomial_eta: float = 20.0
    adaptive_window: int = 10
    dimension_weights: Optional[Dict[int, float]] = None


class DimensionSpecificMutator:
    """Handles mutations specific to genome dimensions"""
    
    def __init__(self, config: MutationConfig):
        self.config = config
        self.mutation_history = []
        self.success_rates = {}  # Track mutation success by type and dimension
        
        # Initialize dimension-specific mutation strategies
        self.dimension_strategies = self._initialize_dimension_strategies()
        
        # Track performance for adaptive mutation
        self.performance_window = []
    
    def _initialize_dimension_strategies(self) -> Dict[int, Dict[str, Any]]:
        """Initialize mutation strategies for each genome dimension"""
        strategies = {}
        
        # Structure genes (0-11) - discrete and ratio-based features
        for dim in range(12):
            if dim in [3, 4, 5, 6, 10]:  # Boolean-like features
                strategies[dim] = {
                    'primary': MutationType.BIT_FLIP,
                    'secondary': MutationType.UNIFORM,
                    'constraints': (0.0, 1.0),
                    'discrete': True
                }
            elif dim in [0, 1, 2, 7, 8, 9, 11]:  # Ratio and continuous features
                strategies[dim] = {
                    'primary': MutationType.GAUSSIAN,
                    'secondary': MutationType.CREEP,
                    'constraints': (0.0, 1.0),
                    'discrete': False
                }
        
        # Content genes (12-26) - semantic and linguistic features
        for dim in range(12, 27):
            actual_dim = dim - 12
            if actual_dim == 5:  # Emotional valence (-1 to 1)
                strategies[dim] = {
                    'primary': MutationType.GAUSSIAN,
                    'secondary': MutationType.POLYNOMIAL,
                    'constraints': (-1.0, 1.0),
                    'discrete': False
                }
            else:  # Most content features (0 to 1)
                strategies[dim] = {
                    'primary': MutationType.GAUSSIAN,
                    'secondary': MutationType.ADAPTIVE,
                    'constraints': (0.0, 1.0),
                    'discrete': False
                }
        
        # Style genes (27-36) - style and delivery features  
        for dim in range(27, 37):
            actual_dim = dim - 27
            if actual_dim in [0, 4]:  # Formality and timing (-1 to 1)
                strategies[dim] = {
                    'primary': MutationType.GAUSSIAN,
                    'secondary': MutationType.POLYNOMIAL,
                    'constraints': (-1.0, 1.0),
                    'discrete': False
                }
            else:  # Other style features (0 to 1)
                strategies[dim] = {
                    'primary': MutationType.GAUSSIAN,
                    'secondary': MutationType.CREEP,
                    'constraints': (0.0, 1.0),
                    'discrete': False
                }
        
        return strategies
    
    def mutate_dimension(self, value: float, dimension: int, mutation_strength: float = 1.0) -> float:
        """Mutate a single dimension value"""
        if dimension not in self.dimension_strategies:
            return value
        
        strategy = self.dimension_strategies[dimension]
        mutation_type = strategy['primary']
        constraints = strategy['constraints']
        
        # Apply mutation based on type
        if mutation_type == MutationType.GAUSSIAN:
            mutated = self._gaussian_mutation(value, mutation_strength)
        elif mutation_type == MutationType.UNIFORM:
            mutated = self._uniform_mutation(value, mutation_strength)
        elif mutation_type == MutationType.BIT_FLIP:
            mutated = self._bit_flip_mutation(value)
        elif mutation_type == MutationType.CREEP:
            mutated = self._creep_mutation(value, mutation_strength)
        elif mutation_type == MutationType.POLYNOMIAL:
            mutated = self._polynomial_mutation(value, constraints, mutation_strength)
        elif mutation_type == MutationType.ADAPTIVE:
            mutated = self._adaptive_mutation(value, dimension, mutation_strength)
        else:
            mutated = value
        
        # Apply constraints
        mutated = np.clip(mutated, constraints[0], constraints[1])
        
        # Track mutation for adaptive learning
        self._track_mutation(dimension, mutation_type, value, mutated)
        
        return mutated
    
    def _gaussian_mutation(self, value: float, strength: float) -> float:
        """Gaussian (normal) distribution mutation"""
        sigma = self.config.gaussian_sigma * strength
        return value + np.random.normal(0, sigma)
    
    def _uniform_mutation(self, value: float, strength: float) -> float:
        """Uniform distribution mutation"""
        range_size = self.config.uniform_range * strength
        return value + np.random.uniform(-range_size, range_size)
    
    def _bit_flip_mutation(self, value: float) -> float:
        """Bit flip mutation for binary-like values"""
        threshold = 0.5
        if value < threshold:
            return np.random.uniform(0.7, 1.0)  # Flip to "true"
        else:
            return np.random.uniform(0.0, 0.3)  # Flip to "false"
    
    def _creep_mutation(self, value: float, strength: float) -> float:
        """Small step creep mutation"""
        step = self.config.creep_step * strength
        direction = np.random.choice([-1, 1])
        return value + direction * step
    
    def _polynomial_mutation(self, value: float, constraints: Tuple[float, float], strength: float) -> float:
        """Polynomial mutation (good for bounded variables)"""
        eta = self.config.polynomial_eta / strength  # Inverse relationship with strength
        min_val, max_val = constraints
        
        if np.random.random() < 0.5:
            # Lower bound mutation
            delta_q = (2 * np.random.random()) ** (1.0 / (eta + 1)) - 1
            mutated = value + delta_q * (value - min_val)
        else:
            # Upper bound mutation  
            delta_q = 1 - (2 * (1 - np.random.random())) ** (1.0 / (eta + 1))
            mutated = value + delta_q * (max_val - value)
        
        return mutated
    
    def _adaptive_mutation(self, value: float, dimension: int, strength: float) -> float:
        """Adaptive mutation based on historical success"""
        # Get historical success rates for this dimension
        success_rate = self.success_rates.get((dimension, 'adaptive'), 0.5)
        
        # Adjust mutation strength based on success rate
        adaptive_strength = strength * (1.0 + success_rate)
        
        # Use Gaussian mutation with adaptive strength
        return self._gaussian_mutation(value, adaptive_strength)
    
    def _track_mutation(self, dimension: int, mutation_type: MutationType, original: float, mutated: float):
        """Track mutation for adaptive learning"""
        mutation_record = {
            'dimension': dimension,
            'type': mutation_type,
            'original': original,
            'mutated': mutated,
            'change': abs(mutated - original)
        }
        self.mutation_history.append(mutation_record)
        
        # Keep history bounded
        if len(self.mutation_history) > 1000:
            self.mutation_history = self.mutation_history[-800:]
    
    def update_success_rates(self, fitness_improvements: Dict[int, float]):
        """Update mutation success rates based on fitness improvements"""
        for dimension, improvement in fitness_improvements.items():
            # Find recent mutations for this dimension
            recent_mutations = [
                m for m in self.mutation_history[-self.config.adaptive_window:]
                if m['dimension'] == dimension
            ]
            
            for mutation in recent_mutations:
                key = (dimension, mutation['type'].value)
                current_rate = self.success_rates.get(key, 0.5)
                
                # Update based on improvement (simple learning rate)
                learning_rate = 0.1
                if improvement > 0:
                    new_rate = current_rate + learning_rate * (1.0 - current_rate)
                else:
                    new_rate = current_rate - learning_rate * current_rate
                
                self.success_rates[key] = np.clip(new_rate, 0.1, 0.9)


class MutationOperator:
    """Main mutation operator for joke genomes"""
    
    def __init__(self, base_mutation_rate: float = 0.02, hypermutation_rate: float = 0.15):
        self.base_mutation_rate = base_mutation_rate
        self.hypermutation_rate = hypermutation_rate
        
        # Initialize mutation configuration
        self.config = MutationConfig(
            base_mutation_rate=base_mutation_rate,
            hypermutation_rate=hypermutation_rate
        )
        
        # Initialize dimension-specific mutators
        self.structure_mutator = DimensionSpecificMutator(self.config)
        self.content_mutator = DimensionSpecificMutator(self.config)
        self.style_mutator = DimensionSpecificMutator(self.config)
        
        # Track global mutation statistics
        self.total_mutations = 0
        self.successful_mutations = 0
        self.mutation_impact_history = []
    
    def mutate_genome(self, genome: JokeGenome, hypermutation: bool = False) -> JokeGenome:
        """Mutate a complete genome"""
        mutation_rate = self.hypermutation_rate if hypermutation else self.base_mutation_rate
        
        # Create copy of genome for mutation
        mutated_genome = JokeGenome(
            structure_genes=genome.structure_genes.copy(),
            content_genes=genome.content_genes.copy(),
            style_genes=genome.style_genes.copy(),
            fitness_vector=genome.fitness_vector.copy() if genome.fitness_vector is not None else None
        )
        
        mutations_applied = []
        
        # Mutate structure genes (12 dimensions)
        for i in range(len(mutated_genome.structure_genes)):
            if np.random.random() < mutation_rate:
                original_value = mutated_genome.structure_genes[i]
                strength = 2.0 if hypermutation else 1.0
                
                mutated_value = self.structure_mutator.mutate_dimension(
                    original_value, i, strength
                )
                mutated_genome.structure_genes[i] = mutated_value
                
                mutations_applied.append(('structure', i, original_value, mutated_value))
        
        # Mutate content genes (15 dimensions)
        for i in range(len(mutated_genome.content_genes)):
            if np.random.random() < mutation_rate:
                original_value = mutated_genome.content_genes[i]
                strength = 2.0 if hypermutation else 1.0
                
                mutated_value = self.content_mutator.mutate_dimension(
                    original_value, i + 12, strength  # Offset for dimension indexing
                )
                mutated_genome.content_genes[i] = mutated_value
                
                mutations_applied.append(('content', i, original_value, mutated_value))
        
        # Mutate style genes (10 dimensions)  
        for i in range(len(mutated_genome.style_genes)):
            if np.random.random() < mutation_rate:
                original_value = mutated_genome.style_genes[i]
                strength = 2.0 if hypermutation else 1.0
                
                mutated_value = self.style_mutator.mutate_dimension(
                    original_value, i + 27, strength  # Offset for dimension indexing
                )
                mutated_genome.style_genes[i] = mutated_value
                
                mutations_applied.append(('style', i, original_value, mutated_value))
        
        # Track mutations
        self.total_mutations += len(mutations_applied)
        
        # Reset fitness vector (needs re-evaluation)
        mutated_genome.fitness_vector = None
        
        return mutated_genome
    
    def catastrophic_mutation(self, genome: JokeGenome, intensity: float = 0.5) -> JokeGenome:
        """Apply catastrophic mutation for major genetic diversity"""
        mutated_genome = JokeGenome(
            structure_genes=genome.structure_genes.copy(),
            content_genes=genome.content_genes.copy(),
            style_genes=genome.style_genes.copy()
        )
        
        # Randomly select portion of genome for catastrophic change
        total_genes = len(mutated_genome.full_genome)
        genes_to_mutate = int(total_genes * intensity)
        mutation_indices = np.random.choice(total_genes, genes_to_mutate, replace=False)
        
        for idx in mutation_indices:
            if idx < 12:  # Structure genes
                # Replace with random value in valid range
                constraints = self.structure_mutator.dimension_strategies[idx]['constraints']
                mutated_genome.structure_genes[idx] = np.random.uniform(constraints[0], constraints[1])
            elif idx < 27:  # Content genes
                content_idx = idx - 12
                dim_idx = idx
                constraints = self.content_mutator.dimension_strategies[dim_idx]['constraints']
                mutated_genome.content_genes[content_idx] = np.random.uniform(constraints[0], constraints[1])
            else:  # Style genes
                style_idx = idx - 27
                dim_idx = idx
                constraints = self.style_mutator.dimension_strategies[dim_idx]['constraints']
                mutated_genome.style_genes[style_idx] = np.random.uniform(constraints[0], constraints[1])
        
        mutated_genome.fitness_vector = None
        return mutated_genome
    
    def directed_mutation(self, genome: JokeGenome, target_dimensions: List[int], intensity: float = 1.5) -> JokeGenome:
        """Apply directed mutation to specific dimensions"""
        mutated_genome = JokeGenome(
            structure_genes=genome.structure_genes.copy(),
            content_genes=genome.content_genes.copy(),  
            style_genes=genome.style_genes.copy()
        )
        
        for dim in target_dimensions:
            if dim < 12:  # Structure dimension
                original_value = mutated_genome.structure_genes[dim]
                mutated_value = self.structure_mutator.mutate_dimension(
                    original_value, dim, intensity
                )
                mutated_genome.structure_genes[dim] = mutated_value
            elif dim < 27:  # Content dimension
                content_idx = dim - 12
                original_value = mutated_genome.content_genes[content_idx]
                mutated_value = self.content_mutator.mutate_dimension(
                    original_value, dim, intensity
                )
                mutated_genome.content_genes[content_idx] = mutated_value
            elif dim < 37:  # Style dimension
                style_idx = dim - 27
                original_value = mutated_genome.style_genes[style_idx]
                mutated_value = self.style_mutator.mutate_dimension(
                    original_value, dim, intensity
                )
                mutated_genome.style_genes[style_idx] = mutated_value
        
        mutated_genome.fitness_vector = None
        return mutated_genome
    
    def adaptive_mutation_rate(self, population_diversity: float, generation: int) -> float:
        """Calculate adaptive mutation rate based on population state"""
        base_rate = self.base_mutation_rate
        
        # Increase mutation rate for low diversity
        diversity_factor = max(0.5, 1.0 - population_diversity)
        
        # Decrease mutation rate over time (cooling schedule)
        cooling_factor = max(0.5, 1.0 - generation / 1000.0)
        
        # Consider success rate
        success_rate = self.successful_mutations / max(self.total_mutations, 1)
        success_factor = 0.5 + success_rate  # 0.5 to 1.5 range
        
        adaptive_rate = base_rate * diversity_factor * cooling_factor * success_factor
        return np.clip(adaptive_rate, base_rate * 0.1, self.hypermutation_rate)
    
    def fitness_guided_mutation(self, genome: JokeGenome, fitness_gradients: Optional[np.ndarray] = None) -> JokeGenome:
        """Mutation guided by fitness landscape information"""
        if fitness_gradients is None:
            # Fallback to regular mutation
            return self.mutate_genome(genome)
        
        mutated_genome = JokeGenome(
            structure_genes=genome.structure_genes.copy(),
            content_genes=genome.content_genes.copy(),
            style_genes=genome.style_genes.copy()
        )
        
        # Normalize gradients to probabilities
        abs_gradients = np.abs(fitness_gradients)
        if abs_gradients.sum() > 0:
            mutation_probs = abs_gradients / abs_gradients.sum()
        else:
            mutation_probs = np.ones(37) / 37
        
        # Apply mutations based on gradient information
        for dim in range(37):
            if np.random.random() < mutation_probs[dim] * 10:  # Scale up probability
                if dim < 12:  # Structure
                    original = mutated_genome.structure_genes[dim]
                    # Mutate in direction of gradient
                    direction = 1 if fitness_gradients[dim] > 0 else -1
                    strength = abs(fitness_gradients[dim]) * 2
                    mutated = self.structure_mutator.mutate_dimension(original, dim, strength)
                    # Bias toward gradient direction
                    if direction > 0:
                        mutated = max(mutated, original + 0.01)
                    else:
                        mutated = min(mutated, original - 0.01)
                    mutated_genome.structure_genes[dim] = mutated
                
                elif dim < 27:  # Content
                    content_idx = dim - 12
                    original = mutated_genome.content_genes[content_idx]
                    direction = 1 if fitness_gradients[dim] > 0 else -1
                    strength = abs(fitness_gradients[dim]) * 2
                    mutated = self.content_mutator.mutate_dimension(original, dim, strength)
                    if direction > 0:
                        mutated = max(mutated, original + 0.01)
                    else:
                        mutated = min(mutated, original - 0.01)
                    mutated_genome.content_genes[content_idx] = mutated
                
                else:  # Style
                    style_idx = dim - 27
                    original = mutated_genome.style_genes[style_idx]
                    direction = 1 if fitness_gradients[dim] > 0 else -1
                    strength = abs(fitness_gradients[dim]) * 2
                    mutated = self.style_mutator.mutate_dimension(original, dim, strength)
                    if direction > 0:
                        mutated = max(mutated, original + 0.01)
                    else:
                        mutated = min(mutated, original - 0.01)
                    mutated_genome.style_genes[style_idx] = mutated
        
        mutated_genome.fitness_vector = None
        return mutated_genome
    
    def update_mutation_success(self, original_fitness: float, new_fitness: float):
        """Update mutation success tracking"""
        if new_fitness > original_fitness:
            self.successful_mutations += 1
        
        # Track impact
        impact = abs(new_fitness - original_fitness)
        self.mutation_impact_history.append(impact)
        
        # Keep history bounded
        if len(self.mutation_impact_history) > 1000:
            self.mutation_impact_history = self.mutation_impact_history[-800:]
    
    def get_mutation_statistics(self) -> Dict[str, Any]:
        """Get comprehensive mutation statistics"""
        success_rate = self.successful_mutations / max(self.total_mutations, 1)
        avg_impact = np.mean(self.mutation_impact_history) if self.mutation_impact_history else 0
        
        return {
            'total_mutations': self.total_mutations,
            'successful_mutations': self.successful_mutations,
            'success_rate': success_rate,
            'average_impact': avg_impact,
            'base_mutation_rate': self.base_mutation_rate,
            'hypermutation_rate': self.hypermutation_rate,
            'dimension_success_rates': {
                'structure': dict(self.structure_mutator.success_rates),
                'content': dict(self.content_mutator.success_rates),
                'style': dict(self.style_mutator.success_rates)
            }
        }
    
    def optimize_mutation_parameters(self, fitness_history: List[float]):
        """Optimize mutation parameters based on fitness history"""
        if len(fitness_history) < 10:
            return
        
        # Calculate improvement trend
        recent_improvements = []
        for i in range(1, min(10, len(fitness_history))):
            improvement = fitness_history[-i] - fitness_history[-i-1]
            recent_improvements.append(improvement)
        
        avg_improvement = np.mean(recent_improvements)
        
        # Adjust base mutation rate
        if avg_improvement < 0.001:  # Stagnation
            self.base_mutation_rate = min(self.base_mutation_rate * 1.1, 0.1)
        elif avg_improvement > 0.01:  # Good progress
            self.base_mutation_rate = max(self.base_mutation_rate * 0.95, 0.005)


# Specialized mutation strategies

def crossover_guided_mutation(genome1: JokeGenome, genome2: JokeGenome, mutation_operator: MutationOperator) -> Tuple[JokeGenome, JokeGenome]:
    """Mutation that considers crossover patterns"""
    # Find dimensions where parents differ significantly
    full_genome1 = genome1.full_genome
    full_genome2 = genome2.full_genome
    
    differences = np.abs(full_genome1 - full_genome2)
    high_diff_dims = np.where(differences > 0.3)[0]
    
    # Apply directed mutation to high-difference dimensions
    mutated1 = mutation_operator.directed_mutation(genome1, high_diff_dims.tolist(), intensity=0.8)
    mutated2 = mutation_operator.directed_mutation(genome2, high_diff_dims.tolist(), intensity=0.8)
    
    return mutated1, mutated2


def diversity_preserving_mutation(genome: JokeGenome, population_center: np.ndarray, mutation_operator: MutationOperator) -> JokeGenome:
    """Mutation that preserves population diversity"""
    current_genome = genome.full_genome
    distance_from_center = np.abs(current_genome - population_center)
    
    # Mutate dimensions that are close to population center (low diversity)
    low_diversity_dims = np.where(distance_from_center < 0.2)[0]
    
    return mutation_operator.directed_mutation(genome, low_diversity_dims.tolist(), intensity=1.5)


def co_evolutionary_mutation(genome: JokeGenome, competitor_genomes: List[JokeGenome], mutation_operator: MutationOperator) -> JokeGenome:
    """Mutation based on competitive co-evolution"""
    if not competitor_genomes:
        return mutation_operator.mutate_genome(genome)
    
    # Find dimensions where this genome is inferior to competitors
    current_genome = genome.full_genome
    competitor_matrices = np.array([comp.full_genome for comp in competitor_genomes])
    competitor_mean = np.mean(competitor_matrices, axis=0)
    
    # Focus mutation on dimensions where we're below average
    inferior_dims = np.where(current_genome < competitor_mean)[0]
    
    return mutation_operator.directed_mutation(genome, inferior_dims.tolist(), intensity=1.2)


if __name__ == "__main__":
    # Example usage and testing
    from phenotype_genome_encoder import PhenotypeGenomeEncoder
    
    encoder = PhenotypeGenomeEncoder()
    mutator = MutationOperator()
    
    # Create test genome
    test_joke = "Why don't scientists trust atoms? Because they make up everything!"
    original_genome = encoder.encode_joke_text(test_joke)
    
    print("Testing mutation operators...")
    print(f"Original genome structure shape: {original_genome.structure_genes.shape}")
    print(f"Original genome content shape: {original_genome.content_genes.shape}")  
    print(f"Original genome style shape: {original_genome.style_genes.shape}")
    
    # Test regular mutation
    mutated1 = mutator.mutate_genome(original_genome)
    print(f"\nRegular mutation - changes in structure genes:")
    structure_changes = np.abs(mutated1.structure_genes - original_genome.structure_genes)
    print(f"  Max change: {np.max(structure_changes):.4f}")
    print(f"  Mean change: {np.mean(structure_changes):.4f}")
    print(f"  Changed dimensions: {np.sum(structure_changes > 0.001)}")
    
    # Test hypermutation
    mutated2 = mutator.mutate_genome(original_genome, hypermutation=True)
    print(f"\nHypermutation - changes in content genes:")
    content_changes = np.abs(mutated2.content_genes - original_genome.content_genes)
    print(f"  Max change: {np.max(content_changes):.4f}")
    print(f"  Mean change: {np.mean(content_changes):.4f}")
    print(f"  Changed dimensions: {np.sum(content_changes > 0.001)}")
    
    # Test catastrophic mutation
    mutated3 = mutator.catastrophic_mutation(original_genome, intensity=0.3)
    print(f"\nCatastrophic mutation - changes in style genes:")
    style_changes = np.abs(mutated3.style_genes - original_genome.style_genes)
    print(f"  Max change: {np.max(style_changes):.4f}")
    print(f"  Mean change: {np.mean(style_changes):.4f}")
    print(f"  Changed dimensions: {np.sum(style_changes > 0.001)}")
    
    # Test directed mutation
    target_dims = [0, 5, 12, 20, 30]  # Sample dimensions from each category
    mutated4 = mutator.directed_mutation(original_genome, target_dims, intensity=2.0)
    print(f"\nDirected mutation on dimensions {target_dims}:")
    full_changes = np.abs(mutated4.full_genome - original_genome.full_genome)
    for dim in target_dims:
        print(f"  Dimension {dim}: {full_changes[dim]:.4f}")
    
    # Show mutation statistics
    print(f"\nMutation Statistics:")
    stats = mutator.get_mutation_statistics()
    print(f"  Total mutations: {stats['total_mutations']}")
    print(f"  Success rate: {stats['success_rate']:.3f}")
    print(f"  Average impact: {stats['average_impact']:.4f}")
    
    print("\nMutation operators testing completed!")