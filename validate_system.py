"""
System Validation and Example Usage for High-Dimensional Joke Evolution
Comprehensive testing, validation, and demonstration of the genetic programming system.
"""

import os
import sys
import time
import json
import numpy as np
from typing import Dict, List, Tuple, Any
import traceback
import warnings

# Import all system components
from phenotype_genome_encoder import PhenotypeGenomeEncoder, JokeGenome
from fitness_evaluator_37d import FitnessEvaluator37D, FitnessMetrics
from evolution_engine import EvolutionEngine, EvolutionConfig, Individual, Population
from mutation_operators import MutationOperator, MutationType
from selection_algorithms import TournamentSelector37D, NSGA2Selector, MateSelector
from joke_evolution_runner import JokeEvolutionRunner, ExperimentConfig, create_default_config


class SystemValidator:
    """Comprehensive system validation and testing"""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.test_results = {}
        self.errors = []
        self.warnings = []
        
    def log(self, message: str, level: str = "INFO"):
        """Log validation message"""
        if self.verbose:
            timestamp = time.strftime("%H:%M:%S")
            print(f"[{timestamp}] {level}: {message}")
    
    def run_full_validation(self) -> Dict[str, Any]:
        """Run complete system validation"""
        self.log("Starting comprehensive system validation...")
        
        try:
            # Component tests
            self.test_results['genome_encoder'] = self.validate_genome_encoder()
            self.test_results['fitness_evaluator'] = self.validate_fitness_evaluator()
            self.test_results['mutation_operators'] = self.validate_mutation_operators()
            self.test_results['selection_algorithms'] = self.validate_selection_algorithms()
            self.test_results['evolution_engine'] = self.validate_evolution_engine()
            self.test_results['integration'] = self.validate_system_integration()
            
            # Performance tests
            self.test_results['performance'] = self.run_performance_tests()
            
            # Generate validation report
            self.generate_validation_report()
            
            success_rate = sum(1 for result in self.test_results.values() if result.get('passed', False)) / len(self.test_results)
            self.log(f"Validation completed. Success rate: {success_rate:.1%}")
            
            return {
                'success_rate': success_rate,
                'test_results': self.test_results,
                'errors': self.errors,
                'warnings': self.warnings
            }
            
        except Exception as e:
            self.log(f"Validation failed with error: {e}", "ERROR")
            self.errors.append(f"System validation failure: {str(e)}")
            return {
                'success_rate': 0.0,
                'test_results': self.test_results,
                'errors': self.errors,
                'warnings': self.warnings
            }
    
    def validate_genome_encoder(self) -> Dict[str, Any]:
        """Validate genome encoding and decoding"""
        self.log("Validating genome encoder...")
        
        test_result = {'passed': False, 'subtests': {}, 'errors': []}
        
        try:
            encoder = PhenotypeGenomeEncoder()
            
            # Test 1: Basic joke encoding
            test_joke = "Why don't scientists trust atoms? Because they make up everything!"
            genome = encoder.encode_joke_text(test_joke)
            
            test_result['subtests']['basic_encoding'] = {
                'passed': isinstance(genome, JokeGenome) and len(genome.full_genome) == 37,
                'details': f"Encoded genome shape: {genome.full_genome.shape}"
            }
            
            # Test 2: ACP JSON encoding
            acp_data = {
                "cmd": "AI_DEPLOYMENT",
                "joke_content": test_joke,
                "features": ["semantic_search", "timing_analysis"],
                "metrics": {"precision": 0.85, "recall": 0.78}
            }
            acp_genome = encoder.encode_acp_json(acp_data)
            
            test_result['subtests']['acp_encoding'] = {
                'passed': isinstance(acp_genome, JokeGenome),
                'details': f"ACP genome encoded successfully"
            }
            
            # Test 3: Genome validation
            is_valid = encoder.validate_genome(genome)
            test_result['subtests']['validation'] = {
                'passed': is_valid,
                'details': f"Genome validation: {is_valid}"
            }
            
            # Test 4: Feature decoding
            features = encoder.decode_genome_to_joke_features(genome)
            test_result['subtests']['feature_decoding'] = {
                'passed': 'structural_features' in features and 'content_features' in features and 'style_features' in features,
                'details': f"Decoded features: {list(features.keys())}"
            }
            
            # Test 5: Random genome generation
            random_genome = encoder.generate_random_genome()
            is_random_valid = encoder.validate_genome(random_genome)
            test_result['subtests']['random_generation'] = {
                'passed': is_random_valid,
                'details': f"Random genome validation: {is_random_valid}"
            }
            
            # Overall test passed if all subtests passed
            test_result['passed'] = all(subtest['passed'] for subtest in test_result['subtests'].values())
            
        except Exception as e:
            error_msg = f"Genome encoder validation failed: {str(e)}"
            self.log(error_msg, "ERROR")
            test_result['errors'].append(error_msg)
        
        return test_result
    
    def validate_fitness_evaluator(self) -> Dict[str, Any]:
        """Validate 37D fitness evaluation"""
        self.log("Validating fitness evaluator...")
        
        test_result = {'passed': False, 'subtests': {}, 'errors': []}
        
        try:
            evaluator = FitnessEvaluator37D()
            encoder = PhenotypeGenomeEncoder()
            
            # Test 1: Basic fitness evaluation
            test_joke = "Why don't scientists trust atoms? Because they make up everything!"
            metrics = evaluator.evaluate_joke(test_joke)
            
            test_result['subtests']['basic_evaluation'] = {
                'passed': isinstance(metrics, FitnessMetrics) and len(metrics.fitness_vector) == 37,
                'details': f"Fitness vector shape: {metrics.fitness_vector.shape}, Overall fitness: {metrics.overall_fitness:.3f}"
            }
            
            # Test 2: Genome-based evaluation
            genome = encoder.encode_joke_text(test_joke)
            genome_metrics = evaluator.evaluate_genome(genome)
            
            test_result['subtests']['genome_evaluation'] = {
                'passed': isinstance(genome_metrics, FitnessMetrics),
                'details': f"Genome fitness: {genome_metrics.overall_fitness:.3f}"
            }
            
            # Test 3: Category scores
            category_scores = metrics.category_scores
            expected_categories = {'humor_effectiveness', 'audience_appeal', 'technical_quality', 'artistic_merit', 'ethical_social'}
            
            test_result['subtests']['category_scores'] = {
                'passed': set(category_scores.keys()) == expected_categories,
                'details': f"Categories: {list(category_scores.keys())}"
            }
            
            # Test 4: Fitness range validation
            all_in_range = all(0.0 <= score <= 1.0 for score in metrics.fitness_vector)
            test_result['subtests']['fitness_range'] = {
                'passed': all_in_range,
                'details': f"Fitness range valid: {all_in_range}, Min: {np.min(metrics.fitness_vector):.3f}, Max: {np.max(metrics.fitness_vector):.3f}"
            }
            
            # Test 5: Batch evaluation
            test_jokes = [
                "Why don't scientists trust atoms? Because they make up everything!",
                "I told my wife she was drawing her eyebrows too high. She looked surprised.",
                "Why don't eggs tell jokes? They'd crack each other up!"
            ]
            
            batch_metrics = evaluator.batch_evaluate(test_jokes)
            test_result['subtests']['batch_evaluation'] = {
                'passed': len(batch_metrics) == len(test_jokes) and all(isinstance(m, FitnessMetrics) for m in batch_metrics),
                'details': f"Batch evaluated {len(batch_metrics)} jokes"
            }
            
            # Test 6: Joke comparison
            comparison = evaluator.compare_jokes(test_jokes[0], test_jokes[1])
            test_result['subtests']['joke_comparison'] = {
                'passed': 'winner' in comparison and 'fitness_differences' in comparison,
                'details': f"Comparison winner: {comparison.get('winner', 'unknown')}"
            }
            
            test_result['passed'] = all(subtest['passed'] for subtest in test_result['subtests'].values())
            
        except Exception as e:
            error_msg = f"Fitness evaluator validation failed: {str(e)}"
            self.log(error_msg, "ERROR")
            test_result['errors'].append(error_msg)
        
        return test_result
    
    def validate_mutation_operators(self) -> Dict[str, Any]:
        """Validate mutation operations"""
        self.log("Validating mutation operators...")
        
        test_result = {'passed': False, 'subtests': {}, 'errors': []}
        
        try:
            encoder = PhenotypeGenomeEncoder()
            mutator = MutationOperator()
            
            # Create test genome
            test_genome = encoder.encode_joke_text("Why don't scientists trust atoms? Because they make up everything!")
            
            # Test 1: Regular mutation
            mutated1 = mutator.mutate_genome(test_genome)
            changes1 = np.sum(np.abs(mutated1.full_genome - test_genome.full_genome) > 0.001)
            
            test_result['subtests']['regular_mutation'] = {
                'passed': changes1 > 0 and encoder.validate_genome(mutated1),
                'details': f"Changes: {changes1}, Valid: {encoder.validate_genome(mutated1)}"
            }
            
            # Test 2: Hypermutation
            mutated2 = mutator.mutate_genome(test_genome, hypermutation=True)
            changes2 = np.sum(np.abs(mutated2.full_genome - test_genome.full_genome) > 0.001)
            
            test_result['subtests']['hypermutation'] = {
                'passed': changes2 > changes1 and encoder.validate_genome(mutated2),
                'details': f"Hypermutation changes: {changes2}, Valid: {encoder.validate_genome(mutated2)}"
            }
            
            # Test 3: Catastrophic mutation
            mutated3 = mutator.catastrophic_mutation(test_genome, intensity=0.3)
            changes3 = np.sum(np.abs(mutated3.full_genome - test_genome.full_genome) > 0.001)
            
            test_result['subtests']['catastrophic_mutation'] = {
                'passed': changes3 > 5 and encoder.validate_genome(mutated3),
                'details': f"Catastrophic changes: {changes3}, Valid: {encoder.validate_genome(mutated3)}"
            }
            
            # Test 4: Directed mutation
            target_dims = [0, 5, 12, 20, 30]
            mutated4 = mutator.directed_mutation(test_genome, target_dims, intensity=1.5)
            
            directed_changes = []
            full_changes = np.abs(mutated4.full_genome - test_genome.full_genome)
            for dim in target_dims:
                directed_changes.append(full_changes[dim] > 0.001)
            
            test_result['subtests']['directed_mutation'] = {
                'passed': any(directed_changes) and encoder.validate_genome(mutated4),
                'details': f"Directed changes in {sum(directed_changes)}/{len(target_dims)} dimensions"
            }
            
            # Test 5: Fitness-guided mutation
            fitness_gradients = np.random.random(37) - 0.5  # Random gradients
            mutated5 = mutator.fitness_guided_mutation(test_genome, fitness_gradients)
            
            test_result['subtests']['fitness_guided_mutation'] = {
                'passed': encoder.validate_genome(mutated5),
                'details': f"Fitness-guided mutation valid: {encoder.validate_genome(mutated5)}"
            }
            
            test_result['passed'] = all(subtest['passed'] for subtest in test_result['subtests'].values())
            
        except Exception as e:
            error_msg = f"Mutation operator validation failed: {str(e)}"
            self.log(error_msg, "ERROR")
            test_result['errors'].append(error_msg)
        
        return test_result
    
    def validate_selection_algorithms(self) -> Dict[str, Any]:
        """Validate selection algorithms"""
        self.log("Validating selection algorithms...")
        
        test_result = {'passed': False, 'subtests': {}, 'errors': []}
        
        try:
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
            
            # Create individuals
            individuals = []
            for i, joke in enumerate(test_jokes):
                genome = encoder.encode_joke_text(joke)
                fitness_metrics = evaluator.evaluate_genome(genome)
                from selection_algorithms import Individual
                individual = Individual(genome, fitness_metrics, f"joke_{i}")
                individuals.append(individual)
            
            # Test 1: Tournament selection
            tournament_selector = TournamentSelector37D(tournament_size=3)
            selected_individual = tournament_selector.select_individual(individuals)
            
            test_result['subtests']['tournament_selection'] = {
                'passed': selected_individual in individuals,
                'details': f"Selected individual: {selected_individual.id}, Fitness: {selected_individual.fitness:.3f}"
            }
            
            # Test 2: Population selection
            selected_pop = tournament_selector.select_population(individuals, 3)
            
            test_result['subtests']['population_selection'] = {
                'passed': len(selected_pop) == 3 and all(ind in individuals for ind in selected_pop),
                'details': f"Selected {len(selected_pop)} individuals"
            }
            
            # Test 3: NSGA-II selection
            from selection_algorithms import SelectionConfig
            nsga2_selector = NSGA2Selector(SelectionConfig())
            nsga2_selected = nsga2_selector.select_population(individuals, 3)
            
            test_result['subtests']['nsga2_selection'] = {
                'passed': len(nsga2_selected) <= 3,
                'details': f"NSGA-II selected {len(nsga2_selected)} individuals"
            }
            
            # Test 4: Mate selection
            mate_selector = MateSelector(diversity_bonus_weight=0.1)
            parent1, parent2 = mate_selector.select_mate_pair(individuals)
            
            test_result['subtests']['mate_selection'] = {
                'passed': parent1 in individuals and parent2 in individuals,
                'details': f"Selected parents: {parent1.id}, {parent2.id}"
            }
            
            # Test 5: Diversity calculation
            diversity_bonus = tournament_selector._calculate_diversity_bonus(individuals[0], individuals)
            
            test_result['subtests']['diversity_calculation'] = {
                'passed': isinstance(diversity_bonus, float) and 0 <= diversity_bonus <= 1,
                'details': f"Diversity bonus: {diversity_bonus:.3f}"
            }
            
            test_result['passed'] = all(subtest['passed'] for subtest in test_result['subtests'].values())
            
        except Exception as e:
            error_msg = f"Selection algorithm validation failed: {str(e)}"
            self.log(error_msg, "ERROR")
            test_result['errors'].append(error_msg)
        
        return test_result
    
    def validate_evolution_engine(self) -> Dict[str, Any]:
        """Validate evolution engine"""
        self.log("Validating evolution engine...")
        
        test_result = {'passed': False, 'subtests': {}, 'errors': []}
        
        try:
            # Create minimal config for testing
            config = EvolutionConfig(
                population_size=10,
                max_generations=5,
                tournament_size=3,
                parallel_processes=1
            )
            
            engine = EvolutionEngine(config, save_dir="./test_evolution")
            
            # Test 1: Population initialization
            seed_jokes = ["Why don't scientists trust atoms? Because they make up everything!",
                         "I told my wife she was drawing her eyebrows too high. She looked surprised."]
            
            population = engine.initialize_population(seed_jokes)
            
            test_result['subtests']['population_initialization'] = {
                'passed': isinstance(population, Population) and population.size == config.population_size,
                'details': f"Population size: {population.size}, Fitness stats: {population.fitness_stats}"
            }
            
            # Test 2: Single generation evolution
            initial_best = population.fitness_stats['max']
            engine._evolve_generation()
            final_best = engine.population.fitness_stats['max']
            
            test_result['subtests']['single_generation'] = {
                'passed': engine.population.size == config.population_size,
                'details': f"Initial best: {initial_best:.3f}, Final best: {final_best:.3f}"
            }
            
            # Test 3: Crossover operation
            parent1 = engine.population.individuals[0].genome
            parent2 = engine.population.individuals[1].genome
            child1, child2 = engine._crossover(parent1, parent2)
            
            test_result['subtests']['crossover'] = {
                'passed': isinstance(child1, JokeGenome) and isinstance(child2, JokeGenome),
                'details': f"Crossover produced valid genomes"
            }
            
            # Test 4: Checkpointing
            checkpoint_file = "./test_evolution/test_checkpoint.pkl"
            engine.save_checkpoint("test_checkpoint.pkl")
            
            test_result['subtests']['checkpointing'] = {
                'passed': os.path.exists(checkpoint_file),
                'details': f"Checkpoint saved successfully"
            }
            
            # Test 5: Evolution summary
            summary = engine.get_evolution_summary()
            
            test_result['subtests']['evolution_summary'] = {
                'passed': 'current_generation' in summary and 'best_individual' in summary,
                'details': f"Summary keys: {list(summary.keys())}"
            }
            
            # Cleanup
            if os.path.exists(checkpoint_file):
                os.remove(checkpoint_file)
            
            test_result['passed'] = all(subtest['passed'] for subtest in test_result['subtests'].values())
            
        except Exception as e:
            error_msg = f"Evolution engine validation failed: {str(e)}"
            self.log(error_msg, "ERROR")
            test_result['errors'].append(error_msg)
        
        return test_result
    
    def validate_system_integration(self) -> Dict[str, Any]:
        """Validate full system integration"""
        self.log("Validating system integration...")
        
        test_result = {'passed': False, 'subtests': {}, 'errors': []}
        
        try:
            # Test 1: Configuration system
            config = create_default_config()
            config_file = "./test_config.json"
            config.save_to_file(config_file)
            loaded_config = ExperimentConfig.from_file(config_file)
            
            test_result['subtests']['configuration'] = {
                'passed': config.name == loaded_config.name,
                'details': f"Configuration save/load successful"
            }
            
            # Test 2: Small-scale evolution run
            test_config = ExperimentConfig(
                name="validation_test",
                evolution=EvolutionConfig(population_size=5, max_generations=3, parallel_processes=1),
                output_dir="./test_validation"
            )
            
            runner = JokeEvolutionRunner(test_config)
            
            # Override seed jokes
            runner.seed_jokes = ["Why don't scientists trust atoms? Because they make up everything!"]
            
            results = runner.run_experiment()
            
            test_result['subtests']['mini_evolution'] = {
                'passed': 'experiment_info' in results and results['experiment_info']['completed_generations'] > 0,
                'details': f"Completed {results.get('experiment_info', {}).get('completed_generations', 0)} generations"
            }
            
            # Test 3: Results analysis
            has_required_sections = all(key in results for key in ['evolution_summary', 'top_individuals', 'population_statistics'])
            
            test_result['subtests']['results_analysis'] = {
                'passed': has_required_sections,
                'details': f"Results sections: {list(results.keys())}"
            }
            
            # Cleanup
            import shutil
            for cleanup_path in [config_file, "./test_validation", "./test_evolution"]:
                if os.path.exists(cleanup_path):
                    if os.path.isdir(cleanup_path):
                        shutil.rmtree(cleanup_path)
                    else:
                        os.remove(cleanup_path)
            
            test_result['passed'] = all(subtest['passed'] for subtest in test_result['subtests'].values())
            
        except Exception as e:
            error_msg = f"System integration validation failed: {str(e)}"
            self.log(error_msg, "ERROR")
            test_result['errors'].append(error_msg)
        
        return test_result
    
    def run_performance_tests(self) -> Dict[str, Any]:
        """Run performance benchmarks"""
        self.log("Running performance tests...")
        
        test_result = {'passed': False, 'benchmarks': {}, 'errors': []}
        
        try:
            encoder = PhenotypeGenomeEncoder()
            evaluator = FitnessEvaluator37D()
            mutator = MutationOperator()
            
            # Benchmark 1: Encoding speed
            test_joke = "Why don't scientists trust atoms? Because they make up everything!"
            
            start_time = time.time()
            for _ in range(100):
                genome = encoder.encode_joke_text(test_joke)
            encoding_time = (time.time() - start_time) / 100
            
            test_result['benchmarks']['encoding_speed'] = {
                'time_per_encoding': encoding_time,
                'encodings_per_second': 1.0 / encoding_time,
                'acceptable': encoding_time < 0.1
            }
            
            # Benchmark 2: Fitness evaluation speed
            genome = encoder.encode_joke_text(test_joke)
            
            start_time = time.time()
            for _ in range(50):
                metrics = evaluator.evaluate_genome(genome)
            evaluation_time = (time.time() - start_time) / 50
            
            test_result['benchmarks']['evaluation_speed'] = {
                'time_per_evaluation': evaluation_time,
                'evaluations_per_second': 1.0 / evaluation_time,
                'acceptable': evaluation_time < 0.5
            }
            
            # Benchmark 3: Mutation speed
            start_time = time.time()
            for _ in range(100):
                mutated = mutator.mutate_genome(genome)
            mutation_time = (time.time() - start_time) / 100
            
            test_result['benchmarks']['mutation_speed'] = {
                'time_per_mutation': mutation_time,
                'mutations_per_second': 1.0 / mutation_time,
                'acceptable': mutation_time < 0.01
            }
            
            # Overall performance assessment
            all_acceptable = all(benchmark['acceptable'] for benchmark in test_result['benchmarks'].values())
            test_result['passed'] = all_acceptable
            
        except Exception as e:
            error_msg = f"Performance testing failed: {str(e)}"
            self.log(error_msg, "ERROR")
            test_result['errors'].append(error_msg)
        
        return test_result
    
    def generate_validation_report(self):
        """Generate comprehensive validation report"""
        report_path = "./system_validation_report.md"
        
        with open(report_path, 'w') as f:
            f.write("# System Validation Report\n\n")
            f.write(f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Summary
            f.write("## Validation Summary\n\n")
            total_tests = len(self.test_results)
            passed_tests = sum(1 for result in self.test_results.values() if result.get('passed', False))
            success_rate = passed_tests / total_tests if total_tests > 0 else 0
            
            f.write(f"- **Total Test Components:** {total_tests}\n")
            f.write(f"- **Passed Components:** {passed_tests}\n")
            f.write(f"- **Success Rate:** {success_rate:.1%}\n")
            f.write(f"- **Status:** {'✅ PASS' if success_rate >= 0.8 else '❌ FAIL'}\n\n")
            
            # Detailed results
            for component, results in self.test_results.items():
                f.write(f"## {component.replace('_', ' ').title()}\n\n")
                f.write(f"**Status:** {'✅ PASS' if results.get('passed', False) else '❌ FAIL'}\n\n")
                
                if 'subtests' in results:
                    f.write("### Subtests\n\n")
                    for subtest, details in results['subtests'].items():
                        status = '✅' if details.get('passed', False) else '❌'
                        f.write(f"- {status} **{subtest.replace('_', ' ').title()}:** {details.get('details', 'No details')}\n")
                    f.write("\n")
                
                if 'benchmarks' in results:
                    f.write("### Performance Benchmarks\n\n")
                    for benchmark, details in results['benchmarks'].items():
                        status = '✅' if details.get('acceptable', False) else '❌'
                        f.write(f"- {status} **{benchmark.replace('_', ' ').title()}:**\n")
                        for metric, value in details.items():
                            if metric != 'acceptable':
                                f.write(f"  - {metric.replace('_', ' ').title()}: {value}\n")
                    f.write("\n")
                
                if results.get('errors'):
                    f.write("### Errors\n\n")
                    for error in results['errors']:
                        f.write(f"- ❌ {error}\n")
                    f.write("\n")
            
            # System errors
            if self.errors:
                f.write("## System Errors\n\n")
                for error in self.errors:
                    f.write(f"- ❌ {error}\n")
                f.write("\n")
            
            # Warnings
            if self.warnings:
                f.write("## Warnings\n\n")
                for warning in self.warnings:
                    f.write(f"- ⚠️ {warning}\n")
                f.write("\n")
            
            f.write("---\n\n*Report generated by High-Dimensional Joke Evolution System*\n")
        
        self.log(f"Validation report saved to: {report_path}")


def run_example_usage():
    """Demonstrate example usage of the system"""
    print("="*60)
    print("HIGH-DIMENSIONAL JOKE EVOLUTION - EXAMPLE USAGE")
    print("="*60)
    
    # Example 1: Basic genome encoding and evaluation
    print("\n1. Basic Genome Encoding and Evaluation")
    print("-" * 40)
    
    encoder = PhenotypeGenomeEncoder()
    evaluator = FitnessEvaluator37D()
    
    sample_joke = "Why don't scientists trust atoms? Because they make up everything!"
    print(f"Original joke: {sample_joke}")
    
    # Encode to genome
    genome = encoder.encode_joke_text(sample_joke)
    print(f"Genome dimensions: {genome.full_genome.shape}")
    print(f"Structure genes: {len(genome.structure_genes)}")
    print(f"Content genes: {len(genome.content_genes)}")
    print(f"Style genes: {len(genome.style_genes)}")
    
    # Evaluate fitness
    metrics = evaluator.evaluate_joke(sample_joke)
    print(f"Overall fitness: {metrics.overall_fitness:.4f}")
    print(f"Category scores: {metrics.category_scores}")
    
    # Example 2: Mutation demonstration
    print("\n2. Mutation Operations")
    print("-" * 40)
    
    mutator = MutationOperator()
    
    # Regular mutation
    mutated_genome = mutator.mutate_genome(genome)
    changes = np.sum(np.abs(mutated_genome.full_genome - genome.full_genome) > 0.001)
    print(f"Regular mutation changes: {changes} dimensions")
    
    # Hypermutation
    hypermutated_genome = mutator.mutate_genome(genome, hypermutation=True)
    hyper_changes = np.sum(np.abs(hypermutated_genome.full_genome - genome.full_genome) > 0.001)
    print(f"Hypermutation changes: {hyper_changes} dimensions")
    
    # Example 3: Selection demonstration
    print("\n3. Selection Algorithms")
    print("-" * 40)
    
    # Create small population
    test_jokes = [
        "Why don't scientists trust atoms? Because they make up everything!",
        "I told my wife she was drawing her eyebrows too high. She looked surprised.",
        "Why don't eggs tell jokes? They'd crack each other up!",
    ]
    
    from selection_algorithms import Individual, TournamentSelector37D
    
    population = []
    for i, joke in enumerate(test_jokes):
        genome = encoder.encode_joke_text(joke)
        fitness_metrics = evaluator.evaluate_genome(genome)
        individual = Individual(genome, fitness_metrics, f"joke_{i}")
        population.append(individual)
    
    selector = TournamentSelector37D(tournament_size=2)
    selected = selector.select_individual(population)
    print(f"Tournament selection winner: Joke {selected.id} (fitness: {selected.fitness:.4f})")
    
    # Example 4: Mini evolution run
    print("\n4. Mini Evolution Demonstration")
    print("-" * 40)
    
    config = ExperimentConfig(
        name="example_evolution",
        evolution=EvolutionConfig(
            population_size=20,
            max_generations=10,
            parallel_processes=1
        ),
        output_dir="./example_output",
        generate_analysis_report=False
    )
    
    runner = JokeEvolutionRunner(config)
    runner.seed_jokes = test_jokes
    
    print("Running mini evolution (20 individuals, 10 generations)...")
    start_time = time.time()
    
    try:
        results = runner.run_experiment()
        runtime = time.time() - start_time
        
        print(f"Evolution completed in {runtime:.2f} seconds")
        print(f"Best fitness achieved: {results.get('population_statistics', {}).get('convergence_info', {}).get('best_fitness_achieved', 0):.4f}")
        print(f"Final diversity: {results.get('population_statistics', {}).get('final_diversity_score', 0):.4f}")
        
        # Show top individuals
        top_individuals = results.get('top_individuals', [])[:3]
        print(f"\nTop 3 individuals:")
        for i, ind in enumerate(top_individuals):
            print(f"  {i+1}. Fitness: {ind.get('fitness', 0):.4f}, Age: {ind.get('age', 0)} generations")
        
        # Cleanup
        import shutil
        if os.path.exists("./example_output"):
            shutil.rmtree("./example_output")
            
    except Exception as e:
        print(f"Evolution failed: {e}")
    
    print("\n" + "="*60)
    print("EXAMPLE USAGE COMPLETED")
    print("="*60)


def main():
    """Main validation and example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="System Validation and Example Usage")
    parser.add_argument('--validate', action='store_true', help="Run full system validation")
    parser.add_argument('--example', action='store_true', help="Run example usage demonstration")
    parser.add_argument('--quick', action='store_true', help="Run quick validation (subset of tests)")
    parser.add_argument('--verbose', action='store_true', help="Verbose output")
    
    args = parser.parse_args()
    
    if not any([args.validate, args.example, args.quick]):
        # Default: run both validation and example
        args.validate = True
        args.example = True
    
    try:
        if args.validate or args.quick:
            validator = SystemValidator(verbose=args.verbose or True)
            
            if args.quick:
                # Quick validation - just core components
                validator.log("Running quick validation...")
                validator.test_results['genome_encoder'] = validator.validate_genome_encoder()
                validator.test_results['fitness_evaluator'] = validator.validate_fitness_evaluator()
                validator.generate_validation_report()
            else:
                validation_results = validator.run_full_validation()
                
                print(f"\n🎯 VALIDATION COMPLETE!")
                print(f"Success Rate: {validation_results['success_rate']:.1%}")
                
                if validation_results['errors']:
                    print(f"❌ Errors: {len(validation_results['errors'])}")
                
                if validation_results['warnings']:
                    print(f"⚠️  Warnings: {len(validation_results['warnings'])}")
        
        if args.example:
            run_example_usage()
        
    except KeyboardInterrupt:
        print("\n\nValidation interrupted by user.")
    except Exception as e:
        print(f"\n❌ Validation failed with error: {e}")
        if args.verbose:
            traceback.print_exc()


if __name__ == "__main__":
    main()