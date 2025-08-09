#!/usr/bin/env python3
"""
Evolutionary Joke System - Main Integration Coordinator
Integrates all specialist components into a unified evolutionary comedy system.
"""

import os
import json
import time
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import sqlite3

# Import specialist components
from joke_crawler import JokeCrawler, JokeSource
from joke_database import JokeDatabase
from humor_parser import HumorParser
from metadata_extractor import MetadataExtractor
from context_analyzer import ContextAnalyzer
from phenotype_analyzer import PhenotypeAnalyzer
from fitness_dimensions import FitnessDimensionCalculator
from joke_genome import JokeGenome, ChromosomeType
from evolution_engine import EvolutionEngine
from fitness_evaluator_37d import FitnessEvaluator37D
from fitness_landscape_analyzer import FitnessLandscapeAnalyzer
from evolution_visualizer import EvolutionVisualizer
from pattern_detector import PatternDetector
from insight_generator import InsightGenerator

# ACP Infrastructure
sys_path = Path("/Users/kfowler/Projects/acp-genome-infrastructure")
if sys_path.exists():
    import sys
    sys.path.append(str(sys_path))
    from acp_processor import ACPProcessor
    from genome_database import GenomeDatabase
    from vector_engine import VectorEngine
    from parallel_coordinator import ParallelCoordinator

class EvolutionaryJokeSystem:
    """
    Main orchestrator for the evolutionary joke system.
    Coordinates all specialist components for evolving jokes through genetic programming.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize the evolutionary joke system with configuration."""
        self.config = config or self._default_config()
        self.logger = self._setup_logging()
        
        # Initialize storage
        self.joke_db = JokeDatabase(
            db_path=self.config['database']['path'],
            db_type=self.config['database']['type']
        )
        
        # Initialize analysis components
        self.humor_parser = HumorParser()
        self.metadata_extractor = MetadataExtractor()
        self.context_analyzer = ContextAnalyzer()
        self.phenotype_analyzer = PhenotypeAnalyzer()
        self.fitness_calculator = FitnessDimensionCalculator()
        
        # Initialize evolution components
        self.evolution_engine = EvolutionEngine(
            population_size=self.config['evolution']['population_size'],
            num_generations=self.config['evolution']['num_generations'],
            mutation_rate=self.config['evolution']['mutation_rate'],
            crossover_rate=self.config['evolution']['crossover_rate']
        )
        
        self.fitness_evaluator = FitnessEvaluator37D()
        
        # Initialize ACP infrastructure if available
        self.acp_processor = None
        self.genome_db = None
        self.vector_engine = None
        self.parallel_coordinator = None
        
        if sys_path.exists():
            try:
                self.acp_processor = ACPProcessor()
                self.genome_db = GenomeDatabase()
                self.vector_engine = VectorEngine()
                self.parallel_coordinator = ParallelCoordinator()
                self.logger.info("ACP infrastructure loaded successfully")
            except Exception as e:
                self.logger.warning(f"ACP infrastructure not available: {e}")
        
        # Initialize analysis tools
        self.landscape_analyzer = FitnessLandscapeAnalyzer()
        self.evolution_visualizer = EvolutionVisualizer()
        self.pattern_detector = PatternDetector()
        self.insight_generator = InsightGenerator()
        
        # System state
        self.population = []
        self.generation = 0
        self.best_fitness_history = []
        self.evolution_metrics = {}
        
        self.logger.info("Evolutionary Joke System initialized successfully")
    
    def _default_config(self) -> Dict[str, Any]:
        """Default system configuration."""
        return {
            'database': {
                'path': 'jokes.db',
                'type': 'sqlite'
            },
            'crawling': {
                'target_jokes': 10000,
                'sources': ['reddit', 'twitter', 'web'],
                'rate_limit': 1.0
            },
            'evolution': {
                'population_size': 1000,
                'num_generations': 1000,
                'mutation_rate': 0.02,
                'crossover_rate': 0.7,
                'tournament_size': 5,
                'elite_size': 50
            },
            'analysis': {
                'checkpoint_interval': 10,
                'save_best_jokes': True,
                'real_time_monitoring': True
            }
        }
    
    def _setup_logging(self) -> logging.Logger:
        """Setup comprehensive logging system."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('evolutionary_joke_system.log'),
                logging.StreamHandler()
            ]
        )
        return logging.getLogger(__name__)
    
    def crawl_and_analyze_jokes(self) -> int:
        """
        Phase 1: Crawl jokes from various sources and analyze them.
        Returns the number of jokes collected.
        """
        self.logger.info("Starting joke crawling and analysis phase...")
        
        # Initialize crawler
        crawler = JokeCrawler(
            sources=[
                JokeSource.REDDIT,
                JokeSource.TWITTER,
                JokeSource.WEB
            ],
            rate_limit=self.config['crawling']['rate_limit']
        )
        
        # Crawl jokes
        target_jokes = self.config['crawling']['target_jokes']
        jokes_collected = 0
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            crawl_futures = []
            
            # Submit crawling tasks
            for source in self.config['crawling']['sources']:
                future = executor.submit(
                    crawler.crawl_source, 
                    source, 
                    target_jokes // len(self.config['crawling']['sources'])
                )
                crawl_futures.append(future)
            
            # Collect results and analyze
            for future in as_completed(crawl_futures):
                try:
                    raw_jokes = future.result()
                    
                    # Analyze each joke
                    for joke_text in raw_jokes:
                        if jokes_collected >= target_jokes:
                            break
                        
                        try:
                            # Parse joke structure
                            structure = self.humor_parser.parse_joke(joke_text)
                            
                            # Extract metadata
                            metadata = self.metadata_extractor.extract_metadata(
                                joke_text, source="crawler"
                            )
                            
                            # Analyze context
                            context = self.context_analyzer.analyze_context(joke_text)
                            
                            # Compute 37D fitness
                            phenotype = self.phenotype_analyzer.analyze_joke(joke_text)
                            fitness_37d = phenotype['fitness_vector']
                            
                            # Store in database
                            joke_id = self.joke_db.store_joke(
                                text=joke_text,
                                structure=structure,
                                metadata=metadata,
                                context_analysis=context,
                                fitness_vector=fitness_37d
                            )
                            
                            jokes_collected += 1
                            
                            if jokes_collected % 100 == 0:
                                self.logger.info(f"Processed {jokes_collected} jokes")
                        
                        except Exception as e:
                            self.logger.warning(f"Failed to process joke: {e}")
                            continue
                
                except Exception as e:
                    self.logger.error(f"Crawling task failed: {e}")
        
        self.logger.info(f"Completed joke collection: {jokes_collected} jokes")
        return jokes_collected
    
    def initialize_population(self) -> List[JokeGenome]:
        """
        Phase 2: Initialize genetic population from collected jokes.
        """
        self.logger.info("Initializing genetic population...")
        
        # Get all jokes from database
        all_jokes = self.joke_db.get_all_jokes()
        if len(all_jokes) < self.config['evolution']['population_size']:
            self.logger.warning(
                f"Only {len(all_jokes)} jokes available, "
                f"needed {self.config['evolution']['population_size']}"
            )
        
        population = []
        
        for i, joke_data in enumerate(all_jokes[:self.config['evolution']['population_size']]):
            try:
                # Convert to ACP format
                acp_data = self._convert_to_acp(joke_data)
                
                # Create genome
                genome = self._create_genome_from_acp(acp_data)
                population.append(genome)
                
                if len(population) % 100 == 0:
                    self.logger.info(f"Created {len(population)} genomes")
            
            except Exception as e:
                self.logger.warning(f"Failed to create genome {i}: {e}")
                continue
        
        # Fill remaining population with mutated copies if needed
        while len(population) < self.config['evolution']['population_size']:
            if population:
                # Select random parent and mutate
                parent = np.random.choice(population)
                mutated = parent.copy()
                mutated.mutate()
                population.append(mutated)
        
        self.population = population
        self.logger.info(f"Population initialized with {len(population)} individuals")
        return population
    
    def evolve_jokes(self) -> Dict[str, Any]:
        """
        Phase 3: Main evolution loop - evolve jokes through genetic programming.
        """
        self.logger.info("Starting evolutionary process...")
        
        evolution_results = {
            'generations_completed': 0,
            'best_fitness_history': [],
            'population_diversity': [],
            'breakthrough_moments': [],
            'final_best_jokes': []
        }
        
        for generation in range(self.config['evolution']['num_generations']):
            self.generation = generation
            
            # Evaluate fitness for entire population
            fitness_scores = self._evaluate_population_fitness()
            
            # Track metrics
            best_fitness = max(fitness_scores)
            avg_fitness = np.mean(fitness_scores)
            diversity = self._calculate_genetic_diversity()
            
            self.best_fitness_history.append(best_fitness)
            evolution_results['best_fitness_history'].append(best_fitness)
            evolution_results['population_diversity'].append(diversity)
            
            # Detect breakthroughs
            if generation > 0 and best_fitness > max(self.best_fitness_history[:-1]) * 1.1:
                breakthrough = {
                    'generation': generation,
                    'fitness_jump': best_fitness - max(self.best_fitness_history[:-1]),
                    'best_individual': self._get_best_individual()
                }
                evolution_results['breakthrough_moments'].append(breakthrough)
                self.logger.info(f"Breakthrough at generation {generation}! Fitness: {best_fitness:.4f}")
            
            # Log progress
            if generation % 10 == 0:
                self.logger.info(
                    f"Generation {generation}: Best={best_fitness:.4f}, "
                    f"Avg={avg_fitness:.4f}, Diversity={diversity:.4f}"
                )
            
            # Checkpoint saving
            if generation % self.config['analysis']['checkpoint_interval'] == 0:
                self._save_checkpoint(generation)
            
            # Create next generation
            if generation < self.config['evolution']['num_generations'] - 1:
                self.population = self.evolution_engine.create_next_generation(
                    self.population, fitness_scores
                )
        
        # Final analysis
        evolution_results['generations_completed'] = self.config['evolution']['num_generations']
        evolution_results['final_best_jokes'] = self._get_top_jokes(10)
        
        self.logger.info("Evolution completed successfully")
        return evolution_results
    
    def analyze_results(self, evolution_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Phase 4: Comprehensive analysis of evolutionary results.
        """
        self.logger.info("Starting comprehensive results analysis...")
        
        analysis_results = {}
        
        try:
            # Fitness landscape analysis
            self.logger.info("Analyzing fitness landscape...")
            landscape_analysis = self.landscape_analyzer.analyze_fitness_landscape(
                self.population, 
                fitness_history=self.best_fitness_history
            )
            analysis_results['fitness_landscape'] = landscape_analysis
            
            # Evolution visualization
            self.logger.info("Creating evolution visualizations...")
            visualizations = self.evolution_visualizer.visualize_evolution(
                evolution_results['best_fitness_history'],
                evolution_results['population_diversity'],
                evolution_results['breakthrough_moments']
            )
            analysis_results['visualizations'] = visualizations
            
            # Pattern detection
            self.logger.info("Detecting emergent patterns...")
            patterns = self.pattern_detector.detect_patterns(
                self.population,
                evolution_results['breakthrough_moments']
            )
            analysis_results['emergent_patterns'] = patterns
            
            # Generate scientific insights
            self.logger.info("Generating scientific insights...")
            insights = self.insight_generator.generate_insights(
                evolution_results,
                analysis_results
            )
            analysis_results['scientific_insights'] = insights
            
            self.logger.info("Results analysis completed successfully")
        
        except Exception as e:
            self.logger.error(f"Analysis failed: {e}")
            analysis_results['error'] = str(e)
        
        return analysis_results
    
    def run_complete_evolution_experiment(self) -> Dict[str, Any]:
        """
        Run the complete evolutionary joke system experiment end-to-end.
        """
        self.logger.info("Starting complete evolutionary joke experiment...")
        
        experiment_results = {
            'start_time': time.time(),
            'phases_completed': [],
            'jokes_collected': 0,
            'population_size': 0,
            'evolution_results': {},
            'analysis_results': {},
            'success': False
        }
        
        try:
            # Phase 1: Data Collection
            jokes_collected = self.crawl_and_analyze_jokes()
            experiment_results['jokes_collected'] = jokes_collected
            experiment_results['phases_completed'].append('data_collection')
            
            # Phase 2: Population Initialization
            population = self.initialize_population()
            experiment_results['population_size'] = len(population)
            experiment_results['phases_completed'].append('population_initialization')
            
            # Phase 3: Evolution
            evolution_results = self.evolve_jokes()
            experiment_results['evolution_results'] = evolution_results
            experiment_results['phases_completed'].append('evolution')
            
            # Phase 4: Analysis
            analysis_results = self.analyze_results(evolution_results)
            experiment_results['analysis_results'] = analysis_results
            experiment_results['phases_completed'].append('analysis')
            
            experiment_results['success'] = True
            experiment_results['end_time'] = time.time()
            experiment_results['total_duration'] = (
                experiment_results['end_time'] - experiment_results['start_time']
            )
            
            self.logger.info("Complete evolution experiment finished successfully!")
            
        except Exception as e:
            self.logger.error(f"Evolution experiment failed: {e}")
            experiment_results['error'] = str(e)
            experiment_results['end_time'] = time.time()
        
        # Save complete results
        self._save_experiment_results(experiment_results)
        
        return experiment_results
    
    def _convert_to_acp(self, joke_data: Dict[str, Any]) -> Dict[str, Any]:
        """Convert joke data to ACP format."""
        return {
            "cmd": "JOKE_PHENOTYPE",
            "content": {
                "text": joke_data['text'],
                "structure": joke_data.get('structure', {}),
                "metadata": joke_data.get('metadata', {}),
                "performance_context": "evolutionary_generation"
            },
            "analysis": {
                "37D_vector": joke_data.get('fitness_vector', [0.0] * 37),
                "structural_markers": joke_data.get('structure', {}),
                "cultural_references": joke_data.get('context_analysis', {}).get('cultural_refs', []),
                "timing_pattern": joke_data.get('structure', {}).get('timing', {}),
                "meta_properties": {}
            }
        }
    
    def _create_genome_from_acp(self, acp_data: Dict[str, Any]) -> JokeGenome:
        """Create JokeGenome from ACP data."""
        fitness_vector = acp_data['analysis']['37D_vector']
        
        # Create genome with chromosomes based on fitness vector
        genome = JokeGenome()
        
        # Map fitness vector to genetic representation
        genome.fitness_vector = np.array(fitness_vector)
        genome.phenotype_data = acp_data
        
        return genome
    
    def _evaluate_population_fitness(self) -> List[float]:
        """Evaluate fitness for entire population."""
        fitness_scores = []
        
        for individual in self.population:
            try:
                # Use 37D fitness evaluator
                fitness = self.fitness_evaluator.evaluate_fitness(individual)
                fitness_scores.append(fitness)
            except Exception as e:
                self.logger.warning(f"Fitness evaluation failed: {e}")
                fitness_scores.append(0.0)
        
        return fitness_scores
    
    def _calculate_genetic_diversity(self) -> float:
        """Calculate genetic diversity of population."""
        if len(self.population) < 2:
            return 0.0
        
        # Calculate average genetic distance
        total_distance = 0.0
        pairs = 0
        
        for i in range(len(self.population)):
            for j in range(i + 1, len(self.population)):
                try:
                    distance = self._genetic_distance(
                        self.population[i], 
                        self.population[j]
                    )
                    total_distance += distance
                    pairs += 1
                except Exception:
                    continue
        
        return total_distance / pairs if pairs > 0 else 0.0
    
    def _genetic_distance(self, genome1: JokeGenome, genome2: JokeGenome) -> float:
        """Calculate genetic distance between two genomes."""
        if hasattr(genome1, 'fitness_vector') and hasattr(genome2, 'fitness_vector'):
            vec1 = np.array(genome1.fitness_vector)
            vec2 = np.array(genome2.fitness_vector)
            return np.linalg.norm(vec1 - vec2)
        return 0.0
    
    def _get_best_individual(self) -> Optional[JokeGenome]:
        """Get the best individual from current population."""
        if not self.population:
            return None
        
        fitness_scores = self._evaluate_population_fitness()
        best_idx = np.argmax(fitness_scores)
        return self.population[best_idx]
    
    def _get_top_jokes(self, n: int) -> List[Dict[str, Any]]:
        """Get top N jokes from current population."""
        if not self.population:
            return []
        
        fitness_scores = self._evaluate_population_fitness()
        top_indices = np.argsort(fitness_scores)[-n:][::-1]
        
        top_jokes = []
        for idx in top_indices:
            individual = self.population[idx]
            joke_data = {
                'fitness': fitness_scores[idx],
                'genome': individual,
                'text': getattr(individual, 'phenotype_data', {}).get('content', {}).get('text', 'Generated joke'),
                'fitness_vector': getattr(individual, 'fitness_vector', []).tolist()
            }
            top_jokes.append(joke_data)
        
        return top_jokes
    
    def _save_checkpoint(self, generation: int):
        """Save system checkpoint."""
        checkpoint_data = {
            'generation': generation,
            'population': self.population,
            'best_fitness_history': self.best_fitness_history,
            'config': self.config
        }
        
        checkpoint_path = f"checkpoint_gen_{generation}.pkl"
        try:
            import pickle
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            self.logger.info(f"Checkpoint saved: {checkpoint_path}")
        except Exception as e:
            self.logger.warning(f"Failed to save checkpoint: {e}")
    
    def _save_experiment_results(self, results: Dict[str, Any]):
        """Save complete experiment results."""
        results_path = f"experiment_results_{int(time.time())}.json"
        
        try:
            # Convert non-serializable objects
            serializable_results = self._make_serializable(results)
            
            with open(results_path, 'w') as f:
                json.dump(serializable_results, f, indent=2)
            
            self.logger.info(f"Experiment results saved: {results_path}")
        
        except Exception as e:
            self.logger.warning(f"Failed to save experiment results: {e}")
    
    def _make_serializable(self, obj: Any) -> Any:
        """Convert object to JSON serializable format."""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif hasattr(obj, '__dict__'):
            return str(obj)  # Convert complex objects to string
        else:
            return obj

def main():
    """Main entry point for evolutionary joke system."""
    print("🎭 Evolutionary Joke System - Starting Complete Experiment")
    print("=" * 60)
    
    # Initialize system
    system = EvolutionaryJokeSystem()
    
    # Run complete experiment
    results = system.run_complete_evolution_experiment()
    
    # Print summary
    if results['success']:
        print("\n✅ EXPERIMENT COMPLETED SUCCESSFULLY!")
        print(f"📊 Jokes Collected: {results['jokes_collected']}")
        print(f"🧬 Population Size: {results['population_size']}")
        print(f"🔄 Generations: {results['evolution_results'].get('generations_completed', 0)}")
        print(f"⏱️  Total Duration: {results['total_duration']:.2f} seconds")
        print(f"🎯 Phases Completed: {', '.join(results['phases_completed'])}")
        
        if results['evolution_results'].get('breakthrough_moments'):
            print(f"💥 Breakthroughs: {len(results['evolution_results']['breakthrough_moments'])}")
    else:
        print("❌ EXPERIMENT FAILED")
        print(f"Error: {results.get('error', 'Unknown error')}")
    
    return results

if __name__ == "__main__":
    main()