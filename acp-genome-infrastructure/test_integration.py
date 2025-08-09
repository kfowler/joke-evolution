#!/usr/bin/env python3
"""
Comprehensive Integration Tests and Benchmarks
==============================================

Complete testing suite for the high-performance ACP genome infrastructure,
including performance benchmarks, correctness tests, and system integration validation.

Features:
- Component integration testing
- Performance benchmarking with statistical analysis
- Memory leak detection
- Concurrency testing
- Stress testing with large datasets
- Regression testing framework
"""

import unittest
import time
import logging
import tempfile
import os
import sys
import json
import numpy as np
import multiprocessing as mp
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import gc
import psutil
import statistics
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass

# Import our infrastructure components
from acp_processor import OptimizedACPProcessor, ACPJoke, ACPBatchResult
from genome_database import HighPerformanceGenomeDatabase, GenomeRecord, StorageBackend
from vector_engine import OptimizedVectorEngine, DistanceMetric
from parallel_coordinator import HighPerformanceEvolutionCoordinator, CoordinatorConfig
from performance_optimizer import PerformanceOptimizer, PerformanceMonitor

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class BenchmarkResult:
    """Structure for benchmark results."""
    test_name: str
    execution_time_ms: float
    throughput: float
    memory_peak_mb: float
    cpu_usage_percent: float
    iterations: int
    error_rate: float = 0.0
    additional_metrics: Dict[str, float] = None

class IntegrationTestSuite(unittest.TestCase):
    """Comprehensive integration test suite for ACP genome infrastructure."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test environment."""
        cls.temp_dir = Path(tempfile.mkdtemp())
        cls.db_path = cls.temp_dir / "test_genome.db"
        cls.mmap_path = cls.temp_dir / "test_genome.mmap"
        
        # Initialize performance monitor
        cls.perf_monitor = PerformanceMonitor()
        cls.perf_monitor.start_monitoring()
        
        logger.info(f"Test environment initialized: {cls.temp_dir}")
        
    @classmethod
    def tearDownClass(cls):
        """Clean up test environment."""
        cls.perf_monitor.stop_monitoring()
        
        # Clean up temporary files
        import shutil
        if cls.temp_dir.exists():
            shutil.rmtree(cls.temp_dir)
            
        logger.info("Test environment cleaned up")
    
    def setUp(self):
        """Set up individual test."""
        self.start_time = time.perf_counter()
        self.start_memory = psutil.Process().memory_info().rss / (1024 * 1024)
        
    def tearDown(self):
        """Clean up individual test."""
        # Force garbage collection
        gc.collect()
        
        # Log test performance
        end_time = time.perf_counter()
        end_memory = psutil.Process().memory_info().rss / (1024 * 1024)
        
        test_time = (end_time - self.start_time) * 1000
        memory_delta = end_memory - self.start_memory
        
        logger.debug(f"Test completed in {test_time:.2f}ms, memory delta: {memory_delta:.2f}MB")
        
    def test_acp_processor_integration(self):
        """Test ACP processor component integration."""
        logger.info("Testing ACP processor integration...")
        
        processor = OptimizedACPProcessor(strict_validation=True, batch_size=1000)
        
        # Test single joke processing
        sample_joke = processor.create_sample_acp_joke("test_001", "Why did the computer laugh? It had a byte of humor!")
        joke, validation_result = processor.parse_acp_joke(sample_joke)
        
        self.assertIsNotNone(joke)
        self.assertTrue(validation_result.is_valid)
        self.assertEqual(len(joke.phenotype_vector), 37)
        
        # Test batch processing
        test_jokes = []
        for i in range(1000):
            test_joke = processor.create_sample_acp_joke(f"batch_{i:04d}", f"Batch joke #{i}")
            test_jokes.append(test_joke)
        
        batch_result = processor.process_acp_batch(test_jokes)
        
        self.assertEqual(batch_result.total_processed, 1000)
        self.assertEqual(len(batch_result.valid_jokes), 1000)
        self.assertEqual(len(batch_result.validation_errors), 0)
        self.assertGreater(batch_result.throughput_jokes_per_second, 100)  # Should be much faster
        
        logger.info(f"ACP processor: {batch_result.throughput_jokes_per_second:.1f} jokes/sec")
        
    def test_genome_database_integration(self):
        """Test genome database component integration."""
        logger.info("Testing genome database integration...")
        
        # Test different storage backends
        backends = [StorageBackend.SQLITE_ONLY, StorageBackend.MMAP_HYBRID]
        
        for backend in backends:
            with self.subTest(backend=backend.value):
                db_path = self.temp_dir / f"test_{backend.value}.db"
                mmap_path = self.temp_dir / f"test_{backend.value}.mmap"
                
                # Clean up previous test files
                for path in [db_path, mmap_path]:
                    if path.exists():
                        path.unlink()
                
                db = HighPerformanceGenomeDatabase(
                    db_path=str(db_path),
                    storage_backend=backend,
                    mmap_path=str(mmap_path) if backend == StorageBackend.MMAP_HYBRID else None,
                    connection_pool_size=4
                )
                
                # Test single genome storage
                test_genome = GenomeRecord(
                    joke_id="test_genome_001",
                    content="Integration test joke",
                    phenotype_vector=[0.5] * 37,
                    fitness_scores={"humor": 0.7, "originality": 0.6},
                    generation=1,
                    parent_ids=[],
                    metadata={"test": True},
                    timestamp=time.time()
                )
                
                success = db.store_genome(test_genome)
                self.assertTrue(success)
                
                # Test genome retrieval
                retrieved = db.retrieve_genome("test_genome_001")
                self.assertIsNotNone(retrieved)
                self.assertEqual(retrieved.joke_id, "test_genome_001")
                self.assertEqual(len(retrieved.phenotype_vector), 37)
                
                # Test batch storage
                batch_genomes = []
                for i in range(500):
                    genome = GenomeRecord(
                        joke_id=f"batch_genome_{i:04d}",
                        content=f"Batch test joke #{i}",
                        phenotype_vector=[i * 0.001] * 37,
                        fitness_scores={"fitness": i * 0.01},
                        generation=1,
                        parent_ids=[],
                        metadata={"batch": i},
                        timestamp=time.time()
                    )
                    batch_genomes.append(genome)
                
                stored_count = db.batch_store_genomes(batch_genomes)
                self.assertEqual(stored_count, 500)
                
                # Test generation retrieval
                generation_genomes = db.get_generation_genomes(1, limit=100)
                self.assertGreaterEqual(len(generation_genomes), 100)
                
                # Test database metrics
                metrics = db.get_database_metrics()
                self.assertGreater(metrics.total_genomes, 500)
                self.assertGreater(metrics.storage_size_mb, 0)
                
                db.close()
                
                logger.info(f"Database {backend.value}: {stored_count} genomes stored, "
                           f"{metrics.storage_size_mb:.2f}MB storage")
    
    def test_vector_engine_integration(self):
        """Test vector engine component integration."""
        logger.info("Testing vector engine integration...")
        
        engine = OptimizedVectorEngine(enable_parallel_processing=True, num_threads=4)
        
        # Test vector creation and operations
        population_size = 2000
        population = []
        for i in range(population_size):
            vector = engine.create_random_vector()
            self.assertEqual(len(vector), 37)
            population.append(vector)
        
        population_array = np.array(population)
        
        # Test distance calculations
        start_time = time.perf_counter()
        subset1 = population_array[:500]
        subset2 = population_array[500:1000]
        
        distance_result = engine.batch_calculate_distances(subset1, subset2)
        distance_time = (time.perf_counter() - start_time) * 1000
        
        self.assertEqual(distance_result.distances.shape, (500, 500))
        self.assertGreater(distance_result.comparisons_per_second, 1000)
        
        # Test population diversity
        diversity_score = engine.calculate_population_diversity(population_array[:1000])
        self.assertGreater(diversity_score, 0.0)
        self.assertLess(diversity_score, 10.0)  # Reasonable range
        
        # Test evolutionary operations
        parent1 = population[0]
        parent2 = population[1]
        
        offspring1, offspring2 = engine.crossover_vectors(parent1, parent2, 0.5)
        self.assertEqual(len(offspring1), 37)
        self.assertEqual(len(offspring2), 37)
        
        mutated = engine.mutate_vector(parent1, 0.1, 0.1)
        self.assertEqual(len(mutated), 37)
        
        # Test nearest neighbor search
        query_vector = population[0]
        distances, indices = engine.find_nearest_neighbors(
            query_vector, population_array[:1000], k=10
        )
        
        self.assertEqual(len(distances), 10)
        self.assertEqual(len(indices), 10)
        self.assertEqual(distances[0], 0.0)  # Nearest should be itself
        
        logger.info(f"Vector engine: {distance_result.comparisons_per_second:.0f} comparisons/sec, "
                   f"diversity: {diversity_score:.3f}")
    
    def test_parallel_coordinator_integration(self):
        """Test parallel coordinator component integration."""
        logger.info("Testing parallel coordinator integration...")
        
        config = CoordinatorConfig(
            max_threads=4,
            thread_pool_size=3,
            batch_size=200,
            memory_limit_mb=1024
        )
        
        # Use temporary database
        coord_db_path = self.temp_dir / "coordinator_test.db"
        if coord_db_path.exists():
            coord_db_path.unlink()
        
        coordinator = HighPerformanceEvolutionCoordinator(config, str(coord_db_path))
        
        try:
            # Create test population
            population_size = 1000
            population = []
            for i in range(population_size):
                vector = coordinator.vector_engine.create_random_vector()
                population.append(vector)
            
            # Simple fitness function
            def test_fitness_function(vector: np.ndarray) -> float:
                return float(np.sum(vector ** 2))
            
            # Test single generation processing
            start_time = time.perf_counter()
            new_population, gen_stats = coordinator.process_generation(
                population, test_fitness_function, selection_size=500
            )
            processing_time = (time.perf_counter() - start_time) * 1000
            
            self.assertEqual(len(new_population), population_size)
            self.assertGreater(gen_stats.best_fitness, 0)
            self.assertGreater(gen_stats.average_fitness, 0)
            self.assertGreater(gen_stats.diversity_score, 0)
            self.assertGreater(gen_stats.parallel_efficiency, 0.1)
            
            # Test multi-generation evolution
            generation_stats = coordinator.run_evolution(
                initial_population=population[:500],  # Smaller for faster testing
                fitness_function=test_fitness_function,
                num_generations=3
            )
            
            self.assertEqual(len(generation_stats), 3)
            
            # Verify fitness improvement over generations
            fitness_trend = [stats.best_fitness for stats in generation_stats]
            self.assertGreaterEqual(fitness_trend[-1], fitness_trend[0])  # Should not decrease
            
            # Get performance summary
            performance_summary = coordinator.get_performance_summary()
            self.assertEqual(performance_summary['total_generations'], 3)
            self.assertGreater(performance_summary['average_parallel_efficiency'], 0.1)
            
            logger.info(f"Parallel coordinator: {processing_time:.1f}ms/generation, "
                       f"efficiency: {gen_stats.parallel_efficiency:.2%}")
                       
        finally:
            coordinator.shutdown()
    
    def test_performance_optimizer_integration(self):
        """Test performance optimizer component integration."""
        logger.info("Testing performance optimizer integration...")
        
        optimizer = PerformanceOptimizer()
        optimizer.start_continuous_monitoring()
        
        try:
            # Test operation optimization
            with optimizer.optimize_operation("test_cpu_operation"):
                # Simulate CPU-intensive work
                result = sum(i * i for i in range(100000))
                
            with optimizer.optimize_operation("test_memory_operation"):
                # Simulate memory-intensive work
                data = [list(range(1000)) for _ in range(1000)]
                del data
            
            # Wait for analysis
            time.sleep(0.5)
            
            # Get optimization report
            report = optimizer.get_optimization_report()
            
            self.assertGreater(report['total_operations_analyzed'], 0)
            self.assertIn('recent_performance_trends', report)
            
            if report['recommendations_by_category']:
                # Verify recommendations are generated
                for category, data in report['recommendations_by_category'].items():
                    self.assertGreater(data['count'], 0)
                    self.assertIn('sample_descriptions', data)
            
            logger.info(f"Performance optimizer: {report['total_operations_analyzed']} operations analyzed")
            
        finally:
            optimizer.stop_continuous_monitoring()
    
    def test_end_to_end_integration(self):
        """Test complete end-to-end system integration."""
        logger.info("Testing complete end-to-end integration...")
        
        # Initialize all components
        acp_processor = OptimizedACPProcessor(batch_size=500)
        
        e2e_db_path = self.temp_dir / "e2e_test.db"
        if e2e_db_path.exists():
            e2e_db_path.unlink()
            
        genome_db = HighPerformanceGenomeDatabase(
            db_path=str(e2e_db_path),
            storage_backend=StorageBackend.SQLITE_ONLY,
            connection_pool_size=4
        )
        
        vector_engine = OptimizedVectorEngine(enable_parallel_processing=True)
        
        try:
            # Step 1: Generate and process ACP jokes
            test_jokes_data = []
            for i in range(1000):
                joke_data = acp_processor.create_sample_acp_joke(
                    f"e2e_{i:04d}", 
                    f"End-to-end test joke #{i}: Why do systems integrate? For better performance!"
                )
                test_jokes_data.append(joke_data)
            
            batch_result = acp_processor.process_acp_batch(test_jokes_data)
            self.assertEqual(len(batch_result.valid_jokes), 1000)
            
            # Step 2: Convert to genome records and store
            genome_records = []
            for joke in batch_result.valid_jokes:
                genome = GenomeRecord(
                    joke_id=joke.joke_id,
                    content=joke.content,
                    phenotype_vector=joke.phenotype_vector,
                    fitness_scores=joke.fitness_scores or {"humor": 0.5},
                    generation=0,
                    parent_ids=joke.parent_ids or [],
                    metadata=joke.metadata,
                    timestamp=time.time()
                )
                genome_records.append(genome)
            
            stored_count = genome_db.batch_store_genomes(genome_records)
            self.assertEqual(stored_count, 1000)
            
            # Step 3: Perform vector operations on stored genomes
            vectors = [np.array(genome.phenotype_vector) for genome in genome_records]
            
            # Calculate population diversity
            diversity_score = vector_engine.calculate_population_diversity(np.array(vectors))
            self.assertGreater(diversity_score, 0)
            
            # Perform crossover operations
            offspring = []
            for i in range(0, 100, 2):  # Take first 100 genomes in pairs
                parent1 = vectors[i]
                parent2 = vectors[i + 1]
                child1, child2 = vector_engine.crossover_vectors(parent1, parent2, 0.5)
                offspring.extend([child1, child2])
            
            self.assertEqual(len(offspring), 100)
            
            # Step 4: Store offspring as new generation
            offspring_genomes = []
            for i, child_vector in enumerate(offspring):
                genome = GenomeRecord(
                    joke_id=f"offspring_{i:04d}",
                    content=f"Offspring joke #{i}",
                    phenotype_vector=child_vector.tolist(),
                    fitness_scores={"humor": 0.6},
                    generation=1,
                    parent_ids=[genome_records[i * 2].joke_id, genome_records[i * 2 + 1].joke_id],
                    metadata={"created_by": "e2e_test"},
                    timestamp=time.time()
                )
                offspring_genomes.append(genome)
            
            offspring_stored = genome_db.batch_store_genomes(offspring_genomes)
            self.assertEqual(offspring_stored, len(offspring_genomes))
            
            # Step 5: Retrieve and verify generational data
            gen0_genomes = genome_db.get_generation_genomes(0, limit=1000)
            gen1_genomes = genome_db.get_generation_genomes(1, limit=100)
            
            self.assertEqual(len(gen0_genomes), 1000)
            self.assertEqual(len(gen1_genomes), len(offspring_genomes))
            
            # Verify parent-child relationships
            for child_genome in gen1_genomes:
                self.assertEqual(child_genome.generation, 1)
                self.assertEqual(len(child_genome.parent_ids), 2)
            
            # Step 6: Performance validation
            db_metrics = genome_db.get_database_metrics()
            self.assertGreater(db_metrics.total_genomes, 1100)
            
            vector_stats = vector_engine.get_performance_stats()
            self.assertGreater(vector_stats['total_operations'], 0)
            
            logger.info(f"End-to-end test completed: {db_metrics.total_genomes} genomes, "
                       f"diversity: {diversity_score:.3f}")
                       
        finally:
            genome_db.close()


class PerformanceBenchmarkSuite:
    """Comprehensive performance benchmarking suite."""
    
    def __init__(self, temp_dir: Path):
        self.temp_dir = temp_dir
        self.results = []
        
    def run_all_benchmarks(self) -> List[BenchmarkResult]:
        """Run all performance benchmarks."""
        logger.info("Starting comprehensive performance benchmarks...")
        
        benchmarks = [
            self.benchmark_acp_processing,
            self.benchmark_genome_database,
            self.benchmark_vector_operations,
            self.benchmark_parallel_evolution,
            self.benchmark_memory_efficiency,
            self.benchmark_concurrent_access,
        ]
        
        for benchmark in benchmarks:
            try:
                result = benchmark()
                self.results.append(result)
                logger.info(f"Benchmark completed: {result.test_name} - {result.throughput:.1f} ops/sec")
            except Exception as e:
                logger.error(f"Benchmark failed: {benchmark.__name__} - {str(e)}")
        
        return self.results
    
    def benchmark_acp_processing(self) -> BenchmarkResult:
        """Benchmark ACP processing performance."""
        processor = OptimizedACPProcessor(batch_size=2000)
        
        # Generate test data
        test_sizes = [1000, 5000, 10000]
        throughputs = []
        memory_peaks = []
        
        for size in test_sizes:
            test_jokes = []
            for i in range(size):
                joke = processor.create_sample_acp_joke(f"bench_{i:06d}", f"Benchmark joke #{i}")
                test_jokes.append(joke)
            
            # Memory tracking
            process = psutil.Process()
            start_memory = process.memory_info().rss / (1024 * 1024)
            
            # Benchmark processing
            start_time = time.perf_counter()
            result = processor.process_acp_batch(test_jokes)
            end_time = time.perf_counter()
            
            end_memory = process.memory_info().rss / (1024 * 1024)
            memory_delta = end_memory - start_memory
            
            throughput = size / (end_time - start_time)
            throughputs.append(throughput)
            memory_peaks.append(memory_delta)
        
        return BenchmarkResult(
            test_name="ACP Processing",
            execution_time_ms=(end_time - start_time) * 1000,
            throughput=statistics.mean(throughputs),
            memory_peak_mb=max(memory_peaks),
            cpu_usage_percent=psutil.cpu_percent(),
            iterations=sum(test_sizes),
            additional_metrics={
                'max_throughput': max(throughputs),
                'min_throughput': min(throughputs),
                'avg_memory_delta': statistics.mean(memory_peaks)
            }
        )
    
    def benchmark_genome_database(self) -> BenchmarkResult:
        """Benchmark genome database performance."""
        db_path = self.temp_dir / "benchmark_genome.db"
        if db_path.exists():
            db_path.unlink()
        
        db = HighPerformanceGenomeDatabase(
            db_path=str(db_path),
            storage_backend=StorageBackend.SQLITE_ONLY,
            connection_pool_size=8
        )
        
        try:
            # Generate test genomes
            test_genomes = []
            for i in range(10000):
                genome = GenomeRecord(
                    joke_id=f"bench_genome_{i:06d}",
                    content=f"Benchmark genome #{i}" * 10,  # Longer content
                    phenotype_vector=np.random.random(37).tolist(),
                    fitness_scores={"fitness": np.random.random()},
                    generation=i // 1000,
                    parent_ids=[],
                    metadata={"benchmark": True, "index": i},
                    timestamp=time.time()
                )
                test_genomes.append(genome)
            
            # Benchmark batch storage
            process = psutil.Process()
            start_memory = process.memory_info().rss / (1024 * 1024)
            start_time = time.perf_counter()
            
            stored_count = db.batch_store_genomes(test_genomes)
            
            end_time = time.perf_counter()
            end_memory = process.memory_info().rss / (1024 * 1024)
            
            storage_time = (end_time - start_time) * 1000
            storage_throughput = stored_count / (storage_time / 1000)
            
            # Benchmark retrieval
            retrieval_times = []
            for i in range(1000):  # Sample retrieval
                genome_id = f"bench_genome_{i:06d}"
                
                retrieval_start = time.perf_counter()
                genome = db.retrieve_genome(genome_id)
                retrieval_end = time.perf_counter()
                
                retrieval_times.append((retrieval_end - retrieval_start) * 1000)
                assert genome is not None
            
            avg_retrieval_time = statistics.mean(retrieval_times)
            retrieval_throughput = 1000 / avg_retrieval_time  # queries per second
            
            return BenchmarkResult(
                test_name="Genome Database",
                execution_time_ms=storage_time,
                throughput=storage_throughput,
                memory_peak_mb=end_memory - start_memory,
                cpu_usage_percent=psutil.cpu_percent(),
                iterations=stored_count,
                additional_metrics={
                    'retrieval_throughput': retrieval_throughput,
                    'avg_retrieval_time_ms': avg_retrieval_time,
                    'storage_size_mb': db.get_database_metrics().storage_size_mb
                }
            )
            
        finally:
            db.close()
    
    def benchmark_vector_operations(self) -> BenchmarkResult:
        """Benchmark vector engine performance."""
        engine = OptimizedVectorEngine(enable_parallel_processing=True, num_threads=8)
        
        # Generate test population
        population_size = 5000
        population = []
        for i in range(population_size):
            vector = engine.create_random_vector()
            population.append(vector)
        
        population_array = np.array(population)
        
        # Benchmark distance calculations
        start_time = time.perf_counter()
        
        subset1 = population_array[:1000]
        subset2 = population_array[1000:2000]
        
        distance_result = engine.batch_calculate_distances(subset1, subset2)
        
        end_time = time.perf_counter()
        
        # Benchmark evolutionary operations
        crossover_start = time.perf_counter()
        
        offspring_count = 0
        for i in range(0, 1000, 2):
            parent1 = population[i]
            parent2 = population[i + 1]
            child1, child2 = engine.crossover_vectors(parent1, parent2, 0.5)
            offspring_count += 2
        
        crossover_end = time.perf_counter()
        crossover_throughput = offspring_count / (crossover_end - crossover_start)
        
        return BenchmarkResult(
            test_name="Vector Operations",
            execution_time_ms=(end_time - start_time) * 1000,
            throughput=distance_result.comparisons_per_second,
            memory_peak_mb=psutil.Process().memory_info().rss / (1024 * 1024),
            cpu_usage_percent=psutil.cpu_percent(),
            iterations=distance_result.vectors_compared,
            additional_metrics={
                'crossover_throughput': crossover_throughput,
                'population_diversity': engine.calculate_population_diversity(population_array[:2000])
            }
        )
    
    def benchmark_parallel_evolution(self) -> BenchmarkResult:
        """Benchmark parallel evolution coordinator."""
        config = CoordinatorConfig(
            max_threads=8,
            thread_pool_size=6,
            batch_size=1000,
            memory_limit_mb=2048
        )
        
        coord_db_path = self.temp_dir / "benchmark_coordinator.db"
        if coord_db_path.exists():
            coord_db_path.unlink()
        
        coordinator = HighPerformanceEvolutionCoordinator(config, str(coord_db_path))
        
        try:
            # Create large population
            population_size = 5000
            population = []
            for i in range(population_size):
                vector = coordinator.vector_engine.create_random_vector()
                population.append(vector)
            
            # Complex fitness function for realistic benchmarking
            def complex_fitness_function(vector: np.ndarray) -> float:
                # Simulate computationally expensive fitness evaluation
                result = np.sum(vector ** 2)
                result += np.sum(np.sin(vector * 10))
                result += np.prod(vector[::7] + 1)  # Non-linear interaction
                return float(result)
            
            # Benchmark evolution
            start_time = time.perf_counter()
            process = psutil.Process()
            start_memory = process.memory_info().rss / (1024 * 1024)
            
            generation_stats = coordinator.run_evolution(
                initial_population=population,
                fitness_function=complex_fitness_function,
                num_generations=5
            )
            
            end_time = time.perf_counter()
            end_memory = process.memory_info().rss / (1024 * 1024)
            
            total_time = (end_time - start_time) * 1000
            avg_generation_time = total_time / len(generation_stats)
            
            # Calculate average parallel efficiency
            avg_efficiency = statistics.mean([stats.parallel_efficiency for stats in generation_stats])
            
            return BenchmarkResult(
                test_name="Parallel Evolution",
                execution_time_ms=total_time,
                throughput=population_size * len(generation_stats) / (total_time / 1000),
                memory_peak_mb=end_memory - start_memory,
                cpu_usage_percent=psutil.cpu_percent(),
                iterations=population_size * len(generation_stats),
                additional_metrics={
                    'avg_generation_time_ms': avg_generation_time,
                    'avg_parallel_efficiency': avg_efficiency,
                    'generations_completed': len(generation_stats)
                }
            )
            
        finally:
            coordinator.shutdown()
    
    def benchmark_memory_efficiency(self) -> BenchmarkResult:
        """Benchmark memory efficiency and leak detection."""
        start_time = time.perf_counter()
        process = psutil.Process()
        
        # Track memory usage over time
        memory_samples = []
        
        # Phase 1: Large object creation and destruction
        for iteration in range(10):
            # Create large data structures
            large_population = []
            for i in range(10000):
                vector = np.random.random(37)
                genome = GenomeRecord(
                    joke_id=f"memory_test_{iteration}_{i:05d}",
                    content="Memory test genome" * 50,  # Large content
                    phenotype_vector=vector.tolist(),
                    fitness_scores={"fitness": float(np.sum(vector))},
                    generation=iteration,
                    parent_ids=[],
                    metadata={"memory_test": True, "iteration": iteration},
                    timestamp=time.time()
                )
                large_population.append(genome)
            
            # Sample memory usage
            current_memory = process.memory_info().rss / (1024 * 1024)
            memory_samples.append(current_memory)
            
            # Cleanup
            del large_population
            gc.collect()
            
            # Sample memory after cleanup
            cleanup_memory = process.memory_info().rss / (1024 * 1024)
            memory_samples.append(cleanup_memory)
        
        end_time = time.perf_counter()
        
        # Analyze memory usage
        peak_memory = max(memory_samples)
        min_memory = min(memory_samples)
        memory_range = peak_memory - min_memory
        
        # Check for memory leaks (final memory should be close to initial)
        initial_memory = memory_samples[0]
        final_memory = memory_samples[-1]
        memory_leak = final_memory - initial_memory
        
        return BenchmarkResult(
            test_name="Memory Efficiency",
            execution_time_ms=(end_time - start_time) * 1000,
            throughput=100000 / (end_time - start_time),  # Objects processed per second
            memory_peak_mb=peak_memory,
            cpu_usage_percent=psutil.cpu_percent(),
            iterations=100000,  # Total objects created
            additional_metrics={
                'memory_range_mb': memory_range,
                'memory_leak_mb': memory_leak,
                'gc_collections': gc.get_count()[0]
            }
        )
    
    def benchmark_concurrent_access(self) -> BenchmarkResult:
        """Benchmark concurrent access patterns."""
        # Create database for concurrent testing
        concurrent_db_path = self.temp_dir / "concurrent_test.db"
        if concurrent_db_path.exists():
            concurrent_db_path.unlink()
        
        db = HighPerformanceGenomeDatabase(
            db_path=str(concurrent_db_path),
            storage_backend=StorageBackend.SQLITE_ONLY,
            connection_pool_size=16
        )
        
        # Pre-populate with test data
        initial_genomes = []
        for i in range(5000):
            genome = GenomeRecord(
                joke_id=f"concurrent_{i:05d}",
                content=f"Concurrent test genome #{i}",
                phenotype_vector=np.random.random(37).tolist(),
                fitness_scores={"fitness": np.random.random()},
                generation=0,
                parent_ids=[],
                metadata={"concurrent_test": True},
                timestamp=time.time()
            )
            initial_genomes.append(genome)
        
        db.batch_store_genomes(initial_genomes)
        
        try:
            start_time = time.perf_counter()
            process = psutil.Process()
            start_memory = process.memory_info().rss / (1024 * 1024)
            
            # Concurrent operations
            num_threads = 8
            operations_per_thread = 1000
            
            def worker_function(thread_id: int) -> Dict[str, int]:
                successful_reads = 0
                successful_writes = 0
                
                for i in range(operations_per_thread):
                    # Read operation
                    genome_id = f"concurrent_{(thread_id * operations_per_thread + i) % 5000:05d}"
                    genome = db.retrieve_genome(genome_id)
                    if genome:
                        successful_reads += 1
                    
                    # Write operation (new genome)
                    new_genome = GenomeRecord(
                        joke_id=f"concurrent_new_{thread_id:02d}_{i:05d}",
                        content=f"New concurrent genome from thread {thread_id}",
                        phenotype_vector=np.random.random(37).tolist(),
                        fitness_scores={"fitness": np.random.random()},
                        generation=1,
                        parent_ids=[genome_id] if genome else [],
                        metadata={"thread_id": thread_id},
                        timestamp=time.time()
                    )
                    
                    if db.store_genome(new_genome):
                        successful_writes += 1
                
                return {"reads": successful_reads, "writes": successful_writes}
            
            # Execute concurrent operations
            with ThreadPoolExecutor(max_workers=num_threads) as executor:
                futures = [executor.submit(worker_function, i) for i in range(num_threads)]
                results = [future.result() for future in as_completed(futures)]
            
            end_time = time.perf_counter()
            end_memory = process.memory_info().rss / (1024 * 1024)
            
            # Aggregate results
            total_reads = sum(r["reads"] for r in results)
            total_writes = sum(r["writes"] for r in results)
            total_operations = total_reads + total_writes
            
            execution_time = (end_time - start_time) * 1000
            throughput = total_operations / (execution_time / 1000)
            
            return BenchmarkResult(
                test_name="Concurrent Access",
                execution_time_ms=execution_time,
                throughput=throughput,
                memory_peak_mb=end_memory - start_memory,
                cpu_usage_percent=psutil.cpu_percent(),
                iterations=total_operations,
                additional_metrics={
                    'successful_reads': total_reads,
                    'successful_writes': total_writes,
                    'num_threads': num_threads,
                    'operations_per_thread': operations_per_thread
                }
            )
            
        finally:
            db.close()


def run_comprehensive_benchmarks():
    """Run complete benchmark suite and generate report."""
    logger.info("Starting comprehensive benchmark suite...")
    
    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        # Run benchmarks
        benchmark_suite = PerformanceBenchmarkSuite(temp_path)
        results = benchmark_suite.run_all_benchmarks()
        
        # Generate report
        report = {
            'benchmark_summary': {
                'total_benchmarks': len(results),
                'timestamp': time.time(),
                'system_info': {
                    'cpu_count': mp.cpu_count(),
                    'memory_gb': psutil.virtual_memory().total / (1024**3),
                    'platform': sys.platform
                }
            },
            'results': []
        }
        
        for result in results:
            result_dict = {
                'test_name': result.test_name,
                'execution_time_ms': result.execution_time_ms,
                'throughput': result.throughput,
                'memory_peak_mb': result.memory_peak_mb,
                'cpu_usage_percent': result.cpu_usage_percent,
                'iterations': result.iterations,
                'error_rate': result.error_rate,
                'additional_metrics': result.additional_metrics or {}
            }
            report['results'].append(result_dict)
        
        # Save report
        report_path = Path('benchmark_results.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Print summary
        print("\n" + "="*60)
        print("BENCHMARK RESULTS SUMMARY")
        print("="*60)
        
        for result in results:
            print(f"\n{result.test_name}:")
            print(f"  Throughput: {result.throughput:.1f} ops/sec")
            print(f"  Execution time: {result.execution_time_ms:.1f}ms")
            print(f"  Memory peak: {result.memory_peak_mb:.1f}MB")
            print(f"  Iterations: {result.iterations:,}")
            
            if result.additional_metrics:
                print("  Additional metrics:")
                for key, value in result.additional_metrics.items():
                    if isinstance(value, float):
                        print(f"    {key}: {value:.3f}")
                    else:
                        print(f"    {key}: {value}")
        
        print(f"\nFull report saved to: {report_path.absolute()}")
        
        return report


if __name__ == "__main__":
    # Run integration tests
    if "--tests" in sys.argv:
        unittest.main(argv=[sys.argv[0]], exit=False, verbosity=2)
    
    # Run benchmarks
    if "--benchmarks" in sys.argv:
        run_comprehensive_benchmarks()
    
    # Run both by default
    if len(sys.argv) == 1:
        print("Running integration tests...")
        unittest.main(argv=[sys.argv[0]], exit=False, verbosity=1)
        
        print("\nRunning performance benchmarks...")
        run_comprehensive_benchmarks()