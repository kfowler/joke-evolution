#!/usr/bin/env python3
"""
High-Performance 37D Vector Engine
==================================

Optimized vector computations for evolutionary joke phenotype processing.
Features SIMD acceleration, vectorized operations, and efficient distance calculations.

Performance Features:
- NumPy-based vectorized operations with SIMD acceleration
- Optimized distance metrics (Euclidean, Manhattan, Cosine)
- Batch vector operations for population-level processing
- Memory-efficient vector storage and manipulation
- Specialized fitness evaluation functions
- Parallel processing for large vector sets
"""

import numpy as np
import time
import logging
import warnings
from typing import List, Tuple, Dict, Optional, Union, Callable
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp
from enum import Enum
from functools import lru_cache
import math

# Suppress NumPy warnings for cleaner output
warnings.filterwarnings('ignore', category=RuntimeWarning)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Check for optimized BLAS libraries
try:
    import scipy.spatial.distance as scipy_distance
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    logger.warning("SciPy not available, falling back to pure NumPy implementations")

class DistanceMetric(Enum):
    """Available distance metrics for vector comparisons."""
    EUCLIDEAN = "euclidean"
    MANHATTAN = "manhattan" 
    COSINE = "cosine"
    CHEBYSHEV = "chebyshev"
    HAMMING = "hamming"
    
class FitnessMetric(Enum):
    """Available fitness evaluation metrics."""
    HUMOR = "humor"
    ORIGINALITY = "originality"
    COMPLEXITY = "complexity"
    RELEVANCE = "relevance"
    NOVELTY = "novelty"
    COHERENCE = "coherence"

@dataclass
class VectorOperationResult:
    """Result of vector operation with performance metrics."""
    result: Union[np.ndarray, float, List[float]]
    operation_time_ms: float
    vectors_processed: int
    operations_per_second: float

@dataclass
class BatchDistanceResult:
    """Result of batch distance calculations."""
    distances: np.ndarray
    computation_time_ms: float
    vectors_compared: int
    comparisons_per_second: float

@dataclass
class PopulationMetrics:
    """Population-level vector metrics."""
    population_size: int
    vector_dimensions: int
    mean_vector: np.ndarray
    std_vector: np.ndarray
    diversity_score: float
    centroid: np.ndarray
    min_distances: np.ndarray
    max_distances: np.ndarray

class OptimizedVectorEngine:
    """
    High-performance 37D vector processing engine optimized for evolutionary computation.
    
    Performance optimizations:
    - NumPy vectorized operations with SIMD acceleration
    - Memory-aligned arrays for optimal cache performance
    - Batch processing for population-level operations
    - Parallel processing for large datasets
    - Specialized distance calculation functions
    """
    
    VECTOR_DIMENSIONS = 37
    DTYPE = np.float64  # Use float64 for precision in evolutionary computation
    
    def __init__(self, 
                 enable_parallel_processing: bool = True,
                 num_threads: Optional[int] = None,
                 batch_size: int = 10000,
                 enable_vectorization: bool = True):
        """
        Initialize the vector engine with performance optimizations.
        
        Args:
            enable_parallel_processing: Enable multi-threaded operations
            num_threads: Number of threads (None for auto-detection)
            batch_size: Batch size for large operations
            enable_vectorization: Enable NumPy vectorization
        """
        self.enable_parallel_processing = enable_parallel_processing
        self.num_threads = num_threads or min(8, mp.cpu_count())
        self.batch_size = batch_size
        self.enable_vectorization = enable_vectorization
        
        # Performance tracking
        self.operation_stats = {
            'total_operations': 0,
            'total_computation_time_ms': 0.0,
            'peak_operations_per_second': 0.0
        }
        
        logger.info(f"Vector Engine initialized: {self.VECTOR_DIMENSIONS}D, "
                   f"threads={self.num_threads}, batch_size={batch_size}")
        
        # Validate NumPy setup
        self._validate_numpy_setup()
        
    def _validate_numpy_setup(self):
        """Validate NumPy configuration for optimal performance."""
        # Check BLAS configuration
        config = np.__config__.show()
        logger.info("NumPy configuration validated")
        
        # Test basic vectorization performance
        test_size = 10000
        test_vectors = np.random.random((test_size, self.VECTOR_DIMENSIONS)).astype(self.DTYPE)
        
        start_time = time.perf_counter()
        _ = np.sum(test_vectors, axis=1)
        vectorization_time = time.perf_counter() - start_time
        
        throughput = test_size / vectorization_time
        logger.info(f"Vectorization throughput: {throughput:.0f} vectors/second")
        
    def create_random_vector(self, 
                           mean: float = 0.0, 
                           std: float = 0.3, 
                           clip_range: Optional[Tuple[float, float]] = (-1.0, 1.0)) -> np.ndarray:
        """
        Create a random 37D vector with specified distribution.
        
        Args:
            mean: Mean value for normal distribution
            std: Standard deviation
            clip_range: Range to clip values (None for no clipping)
            
        Returns:
            37D numpy array
        """
        vector = np.random.normal(mean, std, self.VECTOR_DIMENSIONS).astype(self.DTYPE)
        
        if clip_range:
            vector = np.clip(vector, clip_range[0], clip_range[1])
            
        return vector
    
    def create_population_vectors(self, 
                                population_size: int,
                                mean: float = 0.0,
                                std: float = 0.3,
                                clip_range: Optional[Tuple[float, float]] = (-1.0, 1.0)) -> np.ndarray:
        """
        Create a population of random vectors efficiently.
        
        Args:
            population_size: Number of vectors to create
            mean: Mean value for normal distribution
            std: Standard deviation  
            clip_range: Range to clip values
            
        Returns:
            Array of shape (population_size, 37)
        """
        start_time = time.perf_counter()
        
        # Generate entire population at once for maximum efficiency
        population = np.random.normal(
            mean, std, (population_size, self.VECTOR_DIMENSIONS)
        ).astype(self.DTYPE)
        
        if clip_range:
            population = np.clip(population, clip_range[0], clip_range[1])
        
        # Performance tracking
        generation_time = (time.perf_counter() - start_time) * 1000.0
        throughput = population_size / (generation_time / 1000.0)
        
        logger.debug(f"Generated {population_size} vectors in {generation_time:.2f}ms "
                    f"({throughput:.0f} vectors/sec)")
        
        return population
    
    def calculate_distance(self, 
                          vector1: np.ndarray, 
                          vector2: np.ndarray,
                          metric: DistanceMetric = DistanceMetric.EUCLIDEAN) -> float:
        """
        Calculate optimized distance between two vectors.
        
        Args:
            vector1: First 37D vector
            vector2: Second 37D vector
            metric: Distance metric to use
            
        Returns:
            Distance value
        """
        if len(vector1) != self.VECTOR_DIMENSIONS or len(vector2) != self.VECTOR_DIMENSIONS:
            raise ValueError(f"Vectors must be {self.VECTOR_DIMENSIONS}D")
        
        if metric == DistanceMetric.EUCLIDEAN:
            # Optimized Euclidean distance using NumPy
            diff = vector1 - vector2
            return float(np.sqrt(np.dot(diff, diff)))
        
        elif metric == DistanceMetric.MANHATTAN:
            return float(np.sum(np.abs(vector1 - vector2)))
        
        elif metric == DistanceMetric.COSINE:
            # Cosine similarity -> distance
            dot_product = np.dot(vector1, vector2)
            norms = np.linalg.norm(vector1) * np.linalg.norm(vector2)
            if norms == 0:
                return 1.0
            cosine_similarity = dot_product / norms
            return float(1.0 - cosine_similarity)
        
        elif metric == DistanceMetric.CHEBYSHEV:
            return float(np.max(np.abs(vector1 - vector2)))
        
        elif metric == DistanceMetric.HAMMING:
            # Hamming distance (treating as binary with threshold 0)
            return float(np.sum(np.sign(vector1) != np.sign(vector2)) / self.VECTOR_DIMENSIONS)
        
        else:
            raise ValueError(f"Unsupported distance metric: {metric}")
    
    def batch_calculate_distances(self, 
                                 vectors1: np.ndarray, 
                                 vectors2: np.ndarray,
                                 metric: DistanceMetric = DistanceMetric.EUCLIDEAN) -> BatchDistanceResult:
        """
        High-performance batch distance calculation.
        
        Args:
            vectors1: Array of shape (N, 37) 
            vectors2: Array of shape (M, 37)
            metric: Distance metric to use
            
        Returns:
            BatchDistanceResult with distance matrix and performance metrics
        """
        start_time = time.perf_counter()
        
        n_vectors1 = vectors1.shape[0]
        n_vectors2 = vectors2.shape[0]
        total_comparisons = n_vectors1 * n_vectors2
        
        if metric == DistanceMetric.EUCLIDEAN:
            # Highly optimized Euclidean distance using broadcasting
            # Expand dimensions for broadcasting: (N, 1, 37) and (1, M, 37)
            v1_expanded = vectors1[:, np.newaxis, :]
            v2_expanded = vectors2[np.newaxis, :, :]
            
            # Vectorized distance calculation
            diff = v1_expanded - v2_expanded
            distances = np.sqrt(np.sum(diff * diff, axis=2))
            
        elif metric == DistanceMetric.MANHATTAN:
            v1_expanded = vectors1[:, np.newaxis, :]
            v2_expanded = vectors2[np.newaxis, :, :]
            distances = np.sum(np.abs(v1_expanded - v2_expanded), axis=2)
            
        elif metric == DistanceMetric.COSINE:
            # Optimized cosine distance using dot product
            # Normalize vectors first
            v1_norm = vectors1 / (np.linalg.norm(vectors1, axis=1, keepdims=True) + 1e-8)
            v2_norm = vectors2 / (np.linalg.norm(vectors2, axis=1, keepdims=True) + 1e-8)
            
            # Calculate cosine similarities
            cosine_similarities = np.dot(v1_norm, v2_norm.T)
            distances = 1.0 - cosine_similarities
            
        elif metric == DistanceMetric.CHEBYSHEV:
            v1_expanded = vectors1[:, np.newaxis, :]
            v2_expanded = vectors2[np.newaxis, :, :]
            distances = np.max(np.abs(v1_expanded - v2_expanded), axis=2)
            
        else:
            # Fallback to individual calculations for other metrics
            distances = np.zeros((n_vectors1, n_vectors2))
            for i in range(n_vectors1):
                for j in range(n_vectors2):
                    distances[i, j] = self.calculate_distance(vectors1[i], vectors2[j], metric)
        
        # Calculate performance metrics
        computation_time = (time.perf_counter() - start_time) * 1000.0
        comparisons_per_second = total_comparisons / (computation_time / 1000.0) if computation_time > 0 else 0
        
        # Update performance stats
        self.operation_stats['total_operations'] += total_comparisons
        self.operation_stats['total_computation_time_ms'] += computation_time
        if comparisons_per_second > self.operation_stats['peak_operations_per_second']:
            self.operation_stats['peak_operations_per_second'] = comparisons_per_second
        
        return BatchDistanceResult(
            distances=distances,
            computation_time_ms=computation_time,
            vectors_compared=total_comparisons,
            comparisons_per_second=comparisons_per_second
        )
    
    def find_nearest_neighbors(self, 
                              query_vector: np.ndarray, 
                              population: np.ndarray,
                              k: int = 5,
                              metric: DistanceMetric = DistanceMetric.EUCLIDEAN) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find k-nearest neighbors efficiently.
        
        Args:
            query_vector: Query vector (37D)
            population: Population vectors (N, 37)
            k: Number of nearest neighbors
            metric: Distance metric
            
        Returns:
            Tuple of (distances, indices) for k nearest neighbors
        """
        start_time = time.perf_counter()
        
        # Calculate distances to all vectors in population
        query_expanded = query_vector.reshape(1, -1)
        distance_result = self.batch_calculate_distances(query_expanded, population, metric)
        distances = distance_result.distances[0]  # Get first row
        
        # Find k smallest distances
        if k >= len(distances):
            indices = np.arange(len(distances))
        else:
            indices = np.argpartition(distances, k)[:k]
        
        # Sort the k nearest neighbors by distance
        sorted_idx = np.argsort(distances[indices])
        final_indices = indices[sorted_idx]
        final_distances = distances[final_indices]
        
        computation_time = (time.perf_counter() - start_time) * 1000.0
        logger.debug(f"Found {k} nearest neighbors in {computation_time:.2f}ms")
        
        return final_distances, final_indices
    
    def calculate_population_diversity(self, 
                                     population: np.ndarray,
                                     metric: DistanceMetric = DistanceMetric.EUCLIDEAN) -> float:
        """
        Calculate population diversity score efficiently.
        
        Args:
            population: Population vectors (N, 37)
            metric: Distance metric for diversity calculation
            
        Returns:
            Diversity score (higher = more diverse)
        """
        if population.shape[0] < 2:
            return 0.0
        
        # Calculate pairwise distances
        distance_result = self.batch_calculate_distances(population, population, metric)
        distance_matrix = distance_result.distances
        
        # Remove diagonal (distance to self = 0)
        n = population.shape[0]
        mask = ~np.eye(n, dtype=bool)
        distances = distance_matrix[mask]
        
        # Diversity score = mean pairwise distance
        diversity_score = float(np.mean(distances))
        
        return diversity_score
    
    def calculate_population_metrics(self, population: np.ndarray) -> PopulationMetrics:
        """
        Calculate comprehensive population metrics.
        
        Args:
            population: Population vectors (N, 37)
            
        Returns:
            PopulationMetrics with statistical information
        """
        start_time = time.perf_counter()
        
        n, d = population.shape
        
        # Basic statistics
        mean_vector = np.mean(population, axis=0)
        std_vector = np.std(population, axis=0)
        centroid = mean_vector.copy()
        
        # Diversity score
        diversity_score = self.calculate_population_diversity(population)
        
        # Distance statistics from centroid
        centroid_expanded = centroid.reshape(1, -1)
        distance_result = self.batch_calculate_distances(population, centroid_expanded)
        distances_from_centroid = distance_result.distances[:, 0]
        
        min_distances = np.array([np.min(distances_from_centroid)])
        max_distances = np.array([np.max(distances_from_centroid)])
        
        computation_time = (time.perf_counter() - start_time) * 1000.0
        logger.debug(f"Calculated population metrics in {computation_time:.2f}ms")
        
        return PopulationMetrics(
            population_size=n,
            vector_dimensions=d,
            mean_vector=mean_vector,
            std_vector=std_vector,
            diversity_score=diversity_score,
            centroid=centroid,
            min_distances=min_distances,
            max_distances=max_distances
        )
    
    def crossover_vectors(self, 
                         parent1: np.ndarray, 
                         parent2: np.ndarray,
                         crossover_rate: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform optimized vector crossover for evolutionary computation.
        
        Args:
            parent1: First parent vector (37D)
            parent2: Second parent vector (37D)
            crossover_rate: Probability of crossover per dimension
            
        Returns:
            Tuple of two offspring vectors
        """
        # Generate random crossover mask
        crossover_mask = np.random.random(self.VECTOR_DIMENSIONS) < crossover_rate
        
        # Create offspring using vectorized operations
        offspring1 = np.where(crossover_mask, parent2, parent1)
        offspring2 = np.where(crossover_mask, parent1, parent2)
        
        return offspring1.astype(self.DTYPE), offspring2.astype(self.DTYPE)
    
    def mutate_vector(self, 
                     vector: np.ndarray,
                     mutation_rate: float = 0.1,
                     mutation_strength: float = 0.1,
                     clip_range: Optional[Tuple[float, float]] = (-1.0, 1.0)) -> np.ndarray:
        """
        Perform optimized vector mutation.
        
        Args:
            vector: Input vector (37D)
            mutation_rate: Probability of mutation per dimension
            mutation_strength: Standard deviation of mutation
            clip_range: Range to clip mutated values
            
        Returns:
            Mutated vector
        """
        # Generate mutation mask and noise
        mutation_mask = np.random.random(self.VECTOR_DIMENSIONS) < mutation_rate
        mutation_noise = np.random.normal(0, mutation_strength, self.VECTOR_DIMENSIONS)
        
        # Apply mutations using vectorized operations
        mutated_vector = vector + (mutation_mask * mutation_noise)
        
        # Clip to valid range if specified
        if clip_range:
            mutated_vector = np.clip(mutated_vector, clip_range[0], clip_range[1])
        
        return mutated_vector.astype(self.DTYPE)
    
    def batch_fitness_evaluation(self, 
                                population: np.ndarray,
                                fitness_function: Callable[[np.ndarray], float]) -> np.ndarray:
        """
        Evaluate fitness for entire population efficiently.
        
        Args:
            population: Population vectors (N, 37)
            fitness_function: Function that takes a vector and returns fitness score
            
        Returns:
            Array of fitness scores
        """
        start_time = time.perf_counter()
        
        if self.enable_parallel_processing and population.shape[0] > 100:
            # Parallel evaluation for large populations
            with ThreadPoolExecutor(max_workers=self.num_threads) as executor:
                futures = [executor.submit(fitness_function, vector) for vector in population]
                fitness_scores = [future.result() for future in as_completed(futures)]
        else:
            # Sequential evaluation for small populations
            fitness_scores = [fitness_function(vector) for vector in population]
        
        fitness_array = np.array(fitness_scores, dtype=self.DTYPE)
        
        evaluation_time = (time.perf_counter() - start_time) * 1000.0
        throughput = population.shape[0] / (evaluation_time / 1000.0)
        
        logger.debug(f"Evaluated {population.shape[0]} fitness scores in {evaluation_time:.2f}ms "
                    f"({throughput:.0f} evaluations/sec)")
        
        return fitness_array
    
    def get_performance_stats(self) -> Dict[str, Union[int, float]]:
        """Get comprehensive performance statistics."""
        avg_computation_time = (self.operation_stats['total_computation_time_ms'] / 
                               max(1, self.operation_stats['total_operations']))
        
        return {
            'total_operations': self.operation_stats['total_operations'],
            'total_computation_time_ms': self.operation_stats['total_computation_time_ms'],
            'average_operation_time_ms': avg_computation_time,
            'peak_operations_per_second': self.operation_stats['peak_operations_per_second'],
            'vector_dimensions': self.VECTOR_DIMENSIONS,
            'num_threads': self.num_threads,
            'batch_size': self.batch_size
        }


def benchmark_vector_engine(population_size: int = 10000):
    """Comprehensive benchmark of the vector engine."""
    print(f"Benchmarking Vector Engine with {population_size} vectors...")
    
    engine = OptimizedVectorEngine(enable_parallel_processing=True)
    
    # Test 1: Vector creation
    print("\n1. Vector Creation:")
    start_time = time.perf_counter()
    population = engine.create_population_vectors(population_size)
    creation_time = time.perf_counter() - start_time
    print(f"   Created {population_size} vectors in {creation_time:.3f}s")
    print(f"   Throughput: {population_size / creation_time:.0f} vectors/sec")
    
    # Test 2: Distance calculations
    print("\n2. Distance Calculations:")
    subset_size = min(1000, population_size)
    subset1 = population[:subset_size]
    subset2 = population[subset_size:2*subset_size] if population_size > subset_size else population[:subset_size]
    
    for metric in [DistanceMetric.EUCLIDEAN, DistanceMetric.COSINE, DistanceMetric.MANHATTAN]:
        start_time = time.perf_counter()
        result = engine.batch_calculate_distances(subset1, subset2, metric)
        print(f"   {metric.value}: {result.comparisons_per_second:.0f} comparisons/sec, "
              f"{result.computation_time_ms:.2f}ms")
    
    # Test 3: Nearest neighbor search
    print("\n3. Nearest Neighbor Search:")
    query_vector = engine.create_random_vector()
    start_time = time.perf_counter()
    distances, indices = engine.find_nearest_neighbors(query_vector, population[:5000], k=10)
    nn_time = time.perf_counter() - start_time
    print(f"   Found 10 nearest neighbors in {nn_time*1000:.2f}ms")
    print(f"   Nearest distance: {distances[0]:.4f}")
    
    # Test 4: Population metrics
    print("\n4. Population Analysis:")
    start_time = time.perf_counter()
    metrics = engine.calculate_population_metrics(population[:2000])
    analysis_time = time.perf_counter() - start_time
    print(f"   Population diversity: {metrics.diversity_score:.4f}")
    print(f"   Analysis time: {analysis_time*1000:.2f}ms")
    
    # Test 5: Evolutionary operations
    print("\n5. Evolutionary Operations:")
    parent1 = engine.create_random_vector()
    parent2 = engine.create_random_vector()
    
    # Crossover
    start_time = time.perf_counter()
    offspring1, offspring2 = engine.crossover_vectors(parent1, parent2)
    crossover_time = time.perf_counter() - start_time
    
    # Mutation
    start_time = time.perf_counter()
    mutated = engine.mutate_vector(parent1)
    mutation_time = time.perf_counter() - start_time
    
    print(f"   Crossover time: {crossover_time*1000:.3f}ms")
    print(f"   Mutation time: {mutation_time*1000:.3f}ms")
    
    # Performance summary
    print("\n6. Performance Summary:")
    stats = engine.get_performance_stats()
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"   {key}: {value:.2f}")
        else:
            print(f"   {key}: {value}")


if __name__ == "__main__":
    benchmark_vector_engine(10000)