"""
Main Joke Evolution Runner
Production-ready system for evolving increasingly funny jokes through genetic programming.
Includes configuration management, experiment tracking, and comprehensive analysis tools.
"""

import os
import json
import argparse
import time
import signal
import sys
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np

from evolution_engine import EvolutionEngine, EvolutionConfig, run_evolution_experiment, compare_evolution_experiments
from phenotype_genome_encoder import PhenotypeGenomeEncoder
from fitness_evaluator_37d import FitnessEvaluator37D
from mutation_operators import MutationOperator
from selection_algorithms import TournamentSelector37D, SelectionConfig


@dataclass
class ExperimentConfig:
    """Complete experiment configuration"""
    name: str = "joke_evolution_experiment"
    description: str = "High-dimensional genetic programming of jokes"
    
    # Evolution parameters
    evolution: EvolutionConfig = None
    
    # Data parameters
    seed_jokes_file: Optional[str] = None
    seed_jokes: Optional[List[str]] = None
    max_seed_jokes: int = 50
    
    # Output parameters
    output_dir: str = "./evolution_experiments"
    save_intermediate_results: bool = True
    generate_analysis_report: bool = True
    
    # Runtime parameters
    parallel_processes: int = 4
    checkpoint_interval: int = 10
    verbose: bool = True
    log_level: str = "INFO"
    
    def __post_init__(self):
        if self.evolution is None:
            self.evolution = EvolutionConfig()
    
    @classmethod
    def from_file(cls, config_file: str) -> 'ExperimentConfig':
        """Load configuration from JSON file"""
        with open(config_file, 'r') as f:
            data = json.load(f)
        
        # Handle nested EvolutionConfig
        if 'evolution' in data:
            evolution_data = data['evolution']
            data['evolution'] = EvolutionConfig(**evolution_data)
        
        return cls(**data)
    
    def save_to_file(self, config_file: str):
        """Save configuration to JSON file"""
        # Convert to dict with special handling for nested dataclass
        config_dict = asdict(self)
        
        with open(config_file, 'w') as f:
            json.dump(config_dict, f, indent=2)


class JokeEvolutionRunner:
    """Main runner for joke evolution experiments"""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.engine: Optional[EvolutionEngine] = None
        self.start_time = None
        self.interrupted = False
        
        # Setup output directory
        self.experiment_dir = Path(config.output_dir) / config.name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        # Initialize components
        self.encoder = PhenotypeGenomeEncoder()
        self.evaluator = FitnessEvaluator37D(enable_caching=True)
        
        # Load seed jokes if specified
        self.seed_jokes = self._load_seed_jokes()
        
    def _signal_handler(self, signum, frame):
        """Handle interruption signals gracefully"""
        print(f"\nReceived signal {signum}. Shutting down gracefully...")
        self.interrupted = True
        
        if self.engine:
            self.engine.pause_evolution()
            self.engine.save_checkpoint("interrupted_checkpoint.pkl")
        
        sys.exit(0)
    
    def _load_seed_jokes(self) -> Optional[List[str]]:
        """Load seed jokes from file or config"""
        if self.config.seed_jokes:
            return self.config.seed_jokes[:self.config.max_seed_jokes]
        
        if self.config.seed_jokes_file and os.path.exists(self.config.seed_jokes_file):
            with open(self.config.seed_jokes_file, 'r') as f:
                if self.config.seed_jokes_file.endswith('.json'):
                    data = json.load(f)
                    jokes = data if isinstance(data, list) else data.get('jokes', [])
                else:
                    jokes = [line.strip() for line in f.readlines() if line.strip()]
            
            return jokes[:self.config.max_seed_jokes]
        
        # Default seed jokes for testing
        return [
            "Why don't scientists trust atoms? Because they make up everything!",
            "I told my wife she was drawing her eyebrows too high. She looked surprised.",
            "Why don't eggs tell jokes? They'd crack each other up!",
            "I invented a new word: Plagiarism!",
            "Why did the scarecrow win an award? He was outstanding in his field!",
            "I'm reading a book about anti-gravity. It's impossible to put down!",
            "What do you call a fake noodle? An impasta!",
            "I used to hate facial hair, but then it grew on me.",
            "Why don't programmers like nature? It has too many bugs.",
            "I'm on a seafood diet. I see food and I eat it."
        ]
    
    def run_experiment(self) -> Dict[str, Any]:
        """Run complete evolution experiment"""
        print(f"Starting joke evolution experiment: {self.config.name}")
        print(f"Output directory: {self.experiment_dir}")
        
        self.start_time = time.time()
        
        try:
            # Save experiment configuration
            self.config.save_to_file(self.experiment_dir / "experiment_config.json")
            
            # Initialize evolution engine
            self.engine = EvolutionEngine(
                config=self.config.evolution,
                save_dir=str(self.experiment_dir)
            )
            
            # Initialize population
            print(f"Initializing population with {len(self.seed_jokes)} seed jokes...")
            population = self.engine.initialize_population(self.seed_jokes)
            
            print(f"Initial population stats: {population.fitness_stats}")
            
            # Run evolution
            print(f"Starting evolution for {self.config.evolution.max_generations} generations...")
            final_population = self.engine.evolve()
            
            # Generate results
            results = self._generate_results()
            
            # Generate analysis report
            if self.config.generate_analysis_report:
                self._generate_analysis_report(results)
            
            print(f"Experiment completed successfully!")
            return results
            
        except Exception as e:
            print(f"Experiment failed: {e}")
            
            # Save emergency checkpoint
            if self.engine:
                self.engine.save_checkpoint("emergency_checkpoint.pkl")
            
            raise
    
    def resume_experiment(self, checkpoint_file: str) -> Dict[str, Any]:
        """Resume experiment from checkpoint"""
        print(f"Resuming experiment from checkpoint: {checkpoint_file}")
        
        self.start_time = time.time()
        
        # Initialize engine and load checkpoint
        self.engine = EvolutionEngine(
            config=self.config.evolution,
            save_dir=str(self.experiment_dir)
        )
        
        checkpoint_path = self.experiment_dir / checkpoint_file
        self.engine.load_checkpoint(str(checkpoint_path))
        
        print(f"Resumed at generation {self.engine.current_generation}")
        print(f"Current best fitness: {self.engine.best_individual.fitness:.4f}")
        
        # Continue evolution
        remaining_generations = self.config.evolution.max_generations - self.engine.current_generation
        if remaining_generations > 0:
            print(f"Continuing evolution for {remaining_generations} more generations...")
            final_population = self.engine.evolve(remaining_generations)
        
        # Generate results
        results = self._generate_results()
        
        if self.config.generate_analysis_report:
            self._generate_analysis_report(results)
        
        print("Experiment resumed and completed successfully!")
        return results
    
    def _generate_results(self) -> Dict[str, Any]:
        """Generate comprehensive experiment results"""
        if not self.engine:
            return {}
        
        end_time = time.time()
        runtime = end_time - self.start_time if self.start_time else 0
        
        # Get evolution summary
        evolution_summary = self.engine.get_evolution_summary()
        
        # Get best jokes analysis
        top_jokes_analysis = self.engine.get_best_jokes_analysis(20)
        
        # Compile results
        results = {
            'experiment_info': {
                'name': self.config.name,
                'description': self.config.description,
                'runtime_seconds': runtime,
                'runtime_formatted': self._format_duration(runtime),
                'completed_generations': self.engine.current_generation,
                'total_generations': self.config.evolution.max_generations,
                'completion_percentage': (self.engine.current_generation / self.config.evolution.max_generations) * 100,
                'interrupted': self.interrupted
            },
            'evolution_summary': evolution_summary,
            'top_individuals': top_jokes_analysis,
            'population_statistics': {
                'final_population_size': self.engine.population.size,
                'final_diversity_score': self.engine.population.diversity_score,
                'fitness_statistics': self.engine.population.fitness_stats,
                'convergence_info': {
                    'convergence_counter': self.engine.convergence_counter,
                    'best_fitness_achieved': self.engine.best_individual.fitness,
                    'best_individual_age': self.engine.best_individual.age
                }
            },
            'evolution_trajectory': self._analyze_evolution_trajectory(),
            'dimension_analysis': self._analyze_fitness_dimensions(),
            'mutation_statistics': self._get_mutation_statistics(),
            'selection_statistics': self._get_selection_statistics()
        }
        
        # Save results
        results_file = self.experiment_dir / "experiment_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        return results
    
    def _analyze_evolution_trajectory(self) -> Dict[str, Any]:
        """Analyze evolution trajectory over generations"""
        if not self.engine.generation_stats:
            return {}
        
        generations = [stat.generation for stat in self.engine.generation_stats]
        best_fitnesses = [stat.fitness_stats['max'] for stat in self.engine.generation_stats]
        mean_fitnesses = [stat.fitness_stats['mean'] for stat in self.engine.generation_stats]
        diversity_scores = [stat.diversity_score for stat in self.engine.generation_stats]
        
        return {
            'generation_count': len(generations),
            'fitness_progression': {
                'initial_best': best_fitnesses[0] if best_fitnesses else 0,
                'final_best': best_fitnesses[-1] if best_fitnesses else 0,
                'improvement': (best_fitnesses[-1] - best_fitnesses[0]) if best_fitnesses else 0,
                'max_improvement_generation': generations[np.argmax(best_fitnesses)] if best_fitnesses else 0
            },
            'diversity_progression': {
                'initial_diversity': diversity_scores[0] if diversity_scores else 0,
                'final_diversity': diversity_scores[-1] if diversity_scores else 0,
                'average_diversity': np.mean(diversity_scores) if diversity_scores else 0,
                'diversity_trend': 'increasing' if (diversity_scores[-1] > diversity_scores[0]) else 'decreasing' if diversity_scores else 'stable'
            },
            'convergence_analysis': {
                'generations_to_best': generations[np.argmax(best_fitnesses)] if best_fitnesses else 0,
                'stagnation_periods': self._identify_stagnation_periods(best_fitnesses),
                'improvement_rate': np.mean(np.diff(best_fitnesses)) if len(best_fitnesses) > 1 else 0
            }
        }
    
    def _identify_stagnation_periods(self, fitnesses: List[float], threshold: float = 0.001) -> List[Dict[str, Any]]:
        """Identify periods of fitness stagnation"""
        if len(fitnesses) < 10:
            return []
        
        stagnation_periods = []
        current_period_start = None
        
        for i in range(1, len(fitnesses)):
            improvement = fitnesses[i] - fitnesses[i-1]
            
            if abs(improvement) < threshold:
                if current_period_start is None:
                    current_period_start = i - 1
            else:
                if current_period_start is not None:
                    period_length = i - current_period_start
                    if period_length >= 5:  # Only record significant stagnation
                        stagnation_periods.append({
                            'start_generation': current_period_start,
                            'end_generation': i - 1,
                            'length': period_length,
                            'fitness_at_start': fitnesses[current_period_start],
                            'fitness_at_end': fitnesses[i - 1]
                        })
                    current_period_start = None
        
        return stagnation_periods
    
    def _analyze_fitness_dimensions(self) -> Dict[str, Any]:
        """Analyze fitness across all 37 dimensions"""
        if not self.engine.population:
            return {}
        
        # Collect fitness vectors from population
        fitness_matrix = np.array([ind.fitness_vector for ind in self.engine.population.individuals])
        
        # Analyze each dimension
        dimension_analysis = {}
        dimension_names = [
            # Humor Effectiveness (0-9)
            'comedic_timing', 'surprise_factor', 'wordplay_quality', 'setup_effectiveness',
            'punchline_impact', 'callback_strength', 'incongruity_level', 'misdirection_skill',
            'rhythm_flow', 'delivery_potential',
            # Audience Appeal (10-17)
            'universal_relatability', 'cultural_relevance', 'demographic_target', 'emotional_resonance',
            'intellectual_engagement', 'social_shareability', 'memorability', 'replayability',
            # Technical Quality (18-26)
            'linguistic_creativity', 'semantic_coherence', 'structural_integrity', 'narrative_clarity',
            'concept_originality', 'reference_accuracy', 'logical_consistency', 'brevity_efficiency',
            'complexity_balance',
            # Artistic Merit (27-31)
            'creative_novelty', 'stylistic_consistency', 'thematic_depth', 'emotional_range',
            'artistic_vision',
            # Ethical & Social (32-36)
            'harm_minimization', 'inclusivity_score', 'positive_message', 'educational_value',
            'social_responsibility'
        ]
        
        for dim in range(37):
            dim_values = fitness_matrix[:, dim]
            dimension_analysis[dimension_names[dim]] = {
                'mean': float(np.mean(dim_values)),
                'std': float(np.std(dim_values)),
                'min': float(np.min(dim_values)),
                'max': float(np.max(dim_values)),
                'range': float(np.max(dim_values) - np.min(dim_values))
            }
        
        # Category analysis
        category_analysis = {}
        categories = {
            'humor_effectiveness': list(range(10)),
            'audience_appeal': list(range(10, 18)),
            'technical_quality': list(range(18, 27)),
            'artistic_merit': list(range(27, 32)),
            'ethical_social': list(range(32, 37))
        }
        
        for category, dims in categories.items():
            category_values = fitness_matrix[:, dims]
            category_analysis[category] = {
                'mean_score': float(np.mean(category_values)),
                'dimension_scores': {dimension_names[dim]: float(np.mean(fitness_matrix[:, dim])) for dim in dims},
                'best_dimension': dimension_names[dims[np.argmax(np.mean(category_values, axis=0))]],
                'worst_dimension': dimension_names[dims[np.argmin(np.mean(category_values, axis=0))]]
            }
        
        return {
            'dimension_analysis': dimension_analysis,
            'category_analysis': category_analysis,
            'correlation_analysis': self._analyze_dimension_correlations(fitness_matrix, dimension_names)
        }
    
    def _analyze_dimension_correlations(self, fitness_matrix: np.ndarray, dimension_names: List[str]) -> Dict[str, Any]:
        """Analyze correlations between fitness dimensions"""
        correlation_matrix = np.corrcoef(fitness_matrix.T)
        
        # Find highest correlations (excluding diagonal)
        high_correlations = []
        for i in range(len(dimension_names)):
            for j in range(i+1, len(dimension_names)):
                corr = correlation_matrix[i, j]
                if abs(corr) > 0.7:  # High correlation threshold
                    high_correlations.append({
                        'dimension1': dimension_names[i],
                        'dimension2': dimension_names[j],
                        'correlation': float(corr),
                        'relationship': 'positive' if corr > 0 else 'negative'
                    })
        
        # Sort by absolute correlation value
        high_correlations.sort(key=lambda x: abs(x['correlation']), reverse=True)
        
        return {
            'high_correlations': high_correlations[:10],  # Top 10
            'average_correlation': float(np.mean(np.abs(correlation_matrix[np.triu_indices_from(correlation_matrix, k=1)]))),
            'max_correlation': float(np.max(np.abs(correlation_matrix[np.triu_indices_from(correlation_matrix, k=1)])))
        }
    
    def _get_mutation_statistics(self) -> Dict[str, Any]:
        """Get comprehensive mutation statistics"""
        # This would need to be implemented in the evolution engine
        # For now, return placeholder
        return {
            'total_mutations': 0,
            'successful_mutations': 0,
            'success_rate': 0.0,
            'average_impact': 0.0
        }
    
    def _get_selection_statistics(self) -> Dict[str, Any]:
        """Get selection algorithm statistics"""
        # This would need to be implemented in the selection algorithms
        # For now, return placeholder
        return {
            'selection_pressure': 1.0,
            'diversity_maintained': True,
            'elite_preservation_rate': 0.05
        }
    
    def _generate_analysis_report(self, results: Dict[str, Any]):
        """Generate comprehensive analysis report"""
        report_path = self.experiment_dir / "analysis_report.md"
        
        with open(report_path, 'w') as f:
            f.write(f"# Joke Evolution Experiment Analysis Report\n\n")
            f.write(f"**Experiment Name:** {self.config.name}\n")
            f.write(f"**Description:** {self.config.description}\n")
            f.write(f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Executive Summary
            f.write("## Executive Summary\n\n")
            exp_info = results.get('experiment_info', {})
            f.write(f"- **Runtime:** {exp_info.get('runtime_formatted', 'Unknown')}\n")
            f.write(f"- **Generations Completed:** {exp_info.get('completed_generations', 0)}\n")
            f.write(f"- **Best Fitness Achieved:** {results.get('population_statistics', {}).get('convergence_info', {}).get('best_fitness_achieved', 0):.4f}\n")
            f.write(f"- **Final Population Diversity:** {results.get('population_statistics', {}).get('final_diversity_score', 0):.4f}\n\n")
            
            # Evolution Trajectory
            f.write("## Evolution Trajectory\n\n")
            trajectory = results.get('evolution_trajectory', {})
            fitness_prog = trajectory.get('fitness_progression', {})
            f.write(f"- **Initial Best Fitness:** {fitness_prog.get('initial_best', 0):.4f}\n")
            f.write(f"- **Final Best Fitness:** {fitness_prog.get('final_best', 0):.4f}\n")
            f.write(f"- **Total Improvement:** {fitness_prog.get('improvement', 0):.4f}\n")
            f.write(f"- **Generation of Best:** {fitness_prog.get('max_improvement_generation', 0)}\n\n")
            
            # Top Performers
            f.write("## Top Performing Individuals\n\n")
            top_individuals = results.get('top_individuals', [])
            for i, individual in enumerate(top_individuals[:5]):
                f.write(f"### Rank {i+1}\n")
                f.write(f"- **Individual ID:** {individual.get('individual_id', 'Unknown')}\n")
                f.write(f"- **Fitness:** {individual.get('fitness', 0):.4f}\n")
                f.write(f"- **Age:** {individual.get('age', 0)} generations\n")
                
                category_scores = individual.get('category_scores', {})
                f.write(f"- **Category Scores:**\n")
                for category, score in category_scores.items():
                    f.write(f"  - {category.replace('_', ' ').title()}: {score:.3f}\n")
                f.write("\n")
            
            # Dimension Analysis
            f.write("## Fitness Dimension Analysis\n\n")
            dim_analysis = results.get('dimension_analysis', {})
            category_analysis = dim_analysis.get('category_analysis', {})
            
            for category, analysis in category_analysis.items():
                f.write(f"### {category.replace('_', ' ').title()}\n")
                f.write(f"- **Mean Score:** {analysis.get('mean_score', 0):.3f}\n")
                f.write(f"- **Best Dimension:** {analysis.get('best_dimension', 'Unknown').replace('_', ' ').title()}\n")
                f.write(f"- **Worst Dimension:** {analysis.get('worst_dimension', 'Unknown').replace('_', ' ').title()}\n\n")
            
            # Correlations
            f.write("## High Dimension Correlations\n\n")
            correlations = dim_analysis.get('correlation_analysis', {}).get('high_correlations', [])
            for corr in correlations[:5]:
                f.write(f"- **{corr.get('dimension1', '').replace('_', ' ').title()}** ↔ **{corr.get('dimension2', '').replace('_', ' ').title()}**: {corr.get('correlation', 0):.3f} ({corr.get('relationship', 'unknown')})\n")
            
            f.write(f"\n---\n\n*Report generated by Joke Evolution System*\n")
        
        print(f"Analysis report saved to: {report_path}")
    
    def _format_duration(self, seconds: float) -> str:
        """Format duration in human-readable format"""
        if seconds < 60:
            return f"{seconds:.1f} seconds"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.1f} minutes"
        else:
            hours = seconds / 3600
            return f"{hours:.1f} hours"


def create_default_config() -> ExperimentConfig:
    """Create default experiment configuration"""
    evolution_config = EvolutionConfig(
        population_size=1000,
        max_generations=1000,
        tournament_size=5,
        crossover_probability=0.7,
        uniform_crossover_probability=0.3,
        base_mutation_rate=0.02,
        hypermutation_rate=0.15,
        hypermutation_threshold=0.1,
        diversity_bonus_weight=0.1,
        elite_size=50,
        parallel_processes=4,
        checkpoint_interval=10,
        convergence_threshold=0.001,
        convergence_patience=50
    )
    
    return ExperimentConfig(
        name="default_joke_evolution",
        description="Default joke evolution experiment with standard parameters",
        evolution=evolution_config,
        output_dir="./evolution_experiments",
        parallel_processes=4,
        generate_analysis_report=True,
        verbose=True
    )


def main():
    """Main entry point for joke evolution runner"""
    parser = argparse.ArgumentParser(description="High-Dimensional Joke Evolution System")
    parser.add_argument('--config', '-c', type=str, help="Configuration file path")
    parser.add_argument('--name', '-n', type=str, help="Experiment name")
    parser.add_argument('--generations', '-g', type=int, help="Number of generations")
    parser.add_argument('--population', '-p', type=int, help="Population size")
    parser.add_argument('--output-dir', '-o', type=str, help="Output directory")
    parser.add_argument('--resume', '-r', type=str, help="Resume from checkpoint file")
    parser.add_argument('--seed-jokes', '-s', type=str, help="Seed jokes file")
    parser.add_argument('--create-config', action='store_true', help="Create default config file")
    parser.add_argument('--compare', nargs='+', help="Compare multiple experiment directories")
    
    args = parser.parse_args()
    
    # Create default config if requested
    if args.create_config:
        config = create_default_config()
        config_file = "default_joke_evolution_config.json"
        config.save_to_file(config_file)
        print(f"Default configuration saved to: {config_file}")
        return
    
    # Compare experiments if requested
    if args.compare:
        comparison = compare_evolution_experiments(args.compare)
        print(json.dumps(comparison, indent=2))
        return
    
    # Load or create configuration
    if args.config and os.path.exists(args.config):
        config = ExperimentConfig.from_file(args.config)
    else:
        config = create_default_config()
    
    # Override config with command line arguments
    if args.name:
        config.name = args.name
    if args.generations:
        config.evolution.max_generations = args.generations
    if args.population:
        config.evolution.population_size = args.population
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.seed_jokes:
        config.seed_jokes_file = args.seed_jokes
    
    # Create and run experiment
    runner = JokeEvolutionRunner(config)
    
    try:
        if args.resume:
            results = runner.resume_experiment(args.resume)
        else:
            results = runner.run_experiment()
        
        print("\n" + "="*50)
        print("EXPERIMENT COMPLETED SUCCESSFULLY!")
        print("="*50)
        print(f"Experiment: {config.name}")
        print(f"Best Fitness: {results.get('population_statistics', {}).get('convergence_info', {}).get('best_fitness_achieved', 0):.4f}")
        print(f"Generations: {results.get('experiment_info', {}).get('completed_generations', 0)}")
        print(f"Runtime: {results.get('experiment_info', {}).get('runtime_formatted', 'Unknown')}")
        print(f"Results saved to: {runner.experiment_dir}")
        
    except KeyboardInterrupt:
        print("\nExperiment interrupted by user.")
    except Exception as e:
        print(f"\nExperiment failed: {e}")
        raise


if __name__ == "__main__":
    main()