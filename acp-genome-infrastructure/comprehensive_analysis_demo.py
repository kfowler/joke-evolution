#!/usr/bin/env python3
"""
Comprehensive Analysis Demo for Advanced Evolutionary Comedy System

This script demonstrates the integrated usage of all advanced data analysis tools
for the 37-dimensional fitness landscape and evolutionary dynamics in the joke
evolution system.

Components demonstrated:
1. FitnessLandscapeAnalyzer - 37D space analysis with dimensionality reduction
2. EvolutionVisualizer - Population dynamics and trajectory tracking
3. AdvancedPatternDetector - Emergent pattern and breakthrough detection
4. ScientificInsightGenerator - Gene-trait relationships and optimization insights

Author: ACP Genome Infrastructure Team
Purpose: Demonstrate complete analysis pipeline and scientific discovery capabilities
"""

import numpy as np
import logging
import time
import json
from pathlib import Path
from typing import Dict, List, Any, Optional

# Import our advanced analysis modules
try:
    from fitness_landscape_analyzer import FitnessLandscapeAnalyzer
    from evolution_visualizer import EvolutionVisualizer
    from pattern_detector import AdvancedPatternDetector
    from insight_generator import ScientificInsightGenerator
    ANALYSIS_MODULES_AVAILABLE = True
except ImportError as e:
    print(f"Error importing analysis modules: {e}")
    ANALYSIS_MODULES_AVAILABLE = False

# Import core infrastructure
try:
    from acp_processor import OptimizedACPProcessor
    from genome_database import HighPerformanceGenomeDatabase, GenomeRecord
    from vector_engine import OptimizedVectorEngine
    CORE_MODULES_AVAILABLE = True
except ImportError:
    print("Core modules not available - running in analysis-only mode")
    CORE_MODULES_AVAILABLE = False

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ComprehensiveAnalysisDemo:
    """
    Comprehensive demonstration of the advanced evolutionary comedy analysis system.
    
    This class orchestrates all analysis components to provide a complete
    scientific analysis of evolutionary dynamics in the joke evolution system.
    """
    
    def __init__(self, 
                 db_path: str = "demo_genomes.db",
                 output_dir: str = "comprehensive_analysis_results",
                 demo_data_size: int = 5000):
        """
        Initialize the comprehensive analysis demo.
        
        Args:
            db_path: Path to genome database (will be created if doesn't exist)
            output_dir: Directory for analysis results
            demo_data_size: Size of demo dataset to generate
        """
        self.db_path = db_path
        self.output_dir = Path(output_dir)
        self.demo_data_size = demo_data_size
        
        # Create output directory
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize analysis components if available
        if ANALYSIS_MODULES_AVAILABLE:
            self.fitness_analyzer = FitnessLandscapeAnalyzer(
                db_path=db_path,
                cache_dir=str(self.output_dir / "fitness_cache")
            )
            
            self.evolution_visualizer = EvolutionVisualizer(
                db_path=db_path,
                output_dir=str(self.output_dir / "evolution_visuals")
            )
            
            self.pattern_detector = AdvancedPatternDetector(
                db_path=db_path,
                significance_threshold=0.05
            )
            
            self.insight_generator = ScientificInsightGenerator(
                db_path=db_path,
                confidence_threshold=0.8
            )
            
            logger.info("All analysis components initialized successfully")
        else:
            logger.error("Analysis modules not available")
            return
        
        # Initialize core components if available
        if CORE_MODULES_AVAILABLE:
            self.database = HighPerformanceGenomeDatabase(db_path)
            self.vector_engine = OptimizedVectorEngine()
            logger.info("Core components initialized")
    
    def generate_demo_data(self) -> bool:
        """
        Generate demonstration evolutionary data for analysis.
        
        Returns:
            True if data generation successful
        """
        if not CORE_MODULES_AVAILABLE:
            logger.warning("Core modules not available - cannot generate demo data")
            logger.info("Please ensure you have existing data in the database for analysis")
            return False
        
        logger.info(f"Generating {self.demo_data_size} demo genome records...")
        
        try:
            # Generate evolutionary data over 100 generations
            num_generations = 100
            population_per_generation = self.demo_data_size // num_generations
            
            genomes = []
            
            for generation in range(num_generations):
                for individual in range(population_per_generation):
                    # Create realistic evolutionary trajectory
                    base_fitness = 0.5 + 0.3 * (generation / num_generations)  # Improving over time
                    noise = np.random.normal(0, 0.1)
                    
                    # Create 37D phenotype vector with realistic structure
                    phenotype = self._create_realistic_phenotype_vector(
                        generation, base_fitness + noise
                    )
                    
                    # Calculate component fitness scores
                    humor_score = np.mean(phenotype[:12])
                    originality_score = np.mean(phenotype[12:20])
                    coherence_score = np.mean(phenotype[20:27])
                    timing_score = np.mean(phenotype[27:32])
                    surprise_score = np.mean(phenotype[32:35])
                    relatability_score = np.mean(phenotype[35:37])
                    
                    overall_fitness = (
                        humor_score * 0.3 +
                        originality_score * 0.2 +
                        coherence_score * 0.2 +
                        timing_score * 0.15 +
                        surprise_score * 0.1 +
                        relatability_score * 0.05
                    ) + noise
                    
                    fitness_scores = {
                        "overall": float(overall_fitness),
                        "humor": float(humor_score),
                        "originality": float(originality_score),
                        "coherence": float(coherence_score),
                        "timing": float(timing_score),
                        "surprise": float(surprise_score),
                        "relatability": float(relatability_score)
                    }
                    
                    # Create genome record
                    genome = GenomeRecord(
                        joke_id=f"demo_gen{generation:03d}_ind{individual:04d}",
                        content=f"Demo joke for generation {generation}, individual {individual}",
                        phenotype_vector=phenotype.tolist(),
                        fitness_scores=fitness_scores,
                        generation=generation,
                        parent_ids=self._get_parent_ids(generation, individual),
                        metadata={
                            "created_by": "demo_generator",
                            "demo_run": True,
                            "generation_type": "simulated_evolution"
                        }
                    )
                    
                    genomes.append(genome)
                
                # Add some breakthrough individuals occasionally
                if generation % 20 == 19:  # Every 20 generations
                    breakthrough_genome = self._create_breakthrough_genome(generation)
                    genomes.append(breakthrough_genome)
                
                if (generation + 1) % 10 == 0:
                    logger.info(f"Generated data for {generation + 1} generations")
            
            # Batch store all genomes
            logger.info("Storing genomes in database...")
            stored_count = self.database.batch_store_genomes(genomes)
            
            if stored_count > 0:
                logger.info(f"Successfully stored {stored_count} demo genomes")
                return True
            else:
                logger.error("Failed to store demo genomes")
                return False
        
        except Exception as e:
            logger.error(f"Error generating demo data: {e}")
            return False
    
    def run_comprehensive_analysis(self) -> Dict[str, Any]:
        """
        Run comprehensive analysis using all available tools.
        
        Returns:
            Dictionary containing all analysis results
        """
        if not ANALYSIS_MODULES_AVAILABLE:
            logger.error("Analysis modules not available")
            return {}
        
        logger.info("Starting comprehensive evolutionary analysis...")
        start_time = time.time()
        
        results = {}
        
        try:
            # Step 1: Fitness Landscape Analysis
            logger.info("Step 1: Analyzing fitness landscape...")
            landscape_start = time.time()
            
            # Load fitness data
            fitness_vectors, fitness_scores, joke_ids = self.fitness_analyzer.load_fitness_data(
                generation_range=(0, 99),
                max_samples=5000
            )
            
            if len(fitness_vectors) > 0:
                # Perform dimensionality reduction
                reduction_results = self.fitness_analyzer.perform_dimensionality_reduction(
                    fitness_vectors,
                    method="both",
                    target_dims=2
                )
                
                # Analyze landscape topology
                landscape_metrics = self.fitness_analyzer.analyze_fitness_landscape_topology(
                    fitness_vectors, fitness_scores
                )
                
                # Calculate dimensional correlations
                correlation_analysis = self.fitness_analyzer.calculate_dimensional_correlations(
                    fitness_vectors
                )
                
                # Create fitness heatmaps
                heatmaps = {}
                for method, result in reduction_results.items():
                    try:
                        X_grid, Y_grid, fitness_grid = self.fitness_analyzer.create_fitness_heatmap(
                            result, fitness_scores, resolution=50
                        )
                        heatmaps[method] = {
                            'X_grid': X_grid,
                            'Y_grid': Y_grid, 
                            'fitness_grid': fitness_grid
                        }
                    except Exception as e:
                        logger.warning(f"Failed to create {method} heatmap: {e}")
                
                results['fitness_landscape'] = {
                    'reduction_results': reduction_results,
                    'landscape_metrics': landscape_metrics,
                    'correlation_analysis': correlation_analysis,
                    'fitness_heatmaps': heatmaps,
                    'sample_size': len(fitness_vectors)
                }
                
                landscape_time = time.time() - landscape_start
                logger.info(f"Fitness landscape analysis completed in {landscape_time:.2f}s")
            else:
                logger.warning("No fitness data available for landscape analysis")
                results['fitness_landscape'] = {}
            
            # Step 2: Evolution Visualization and Dynamics
            logger.info("Step 2: Analyzing population dynamics...")
            evolution_start = time.time()
            
            # Load generation data
            generation_data = self.evolution_visualizer.load_generation_data(
                generation_range=(0, 99),
                include_vectors=True
            )
            
            if generation_data:
                # Analyze population dynamics
                population_dynamics = self.evolution_visualizer.analyze_population_dynamics(
                    generation_data
                )
                
                # Create visualizations
                visualization_paths = {}
                
                try:
                    fitness_plot_path = self.evolution_visualizer.create_fitness_evolution_plot(
                        population_dynamics.generation_stats
                    )
                    visualization_paths['fitness_evolution'] = fitness_plot_path
                except Exception as e:
                    logger.warning(f"Failed to create fitness evolution plot: {e}")
                
                try:
                    dynamics_plot_path = self.evolution_visualizer.create_population_dynamics_plot(
                        population_dynamics
                    )
                    visualization_paths['population_dynamics'] = dynamics_plot_path
                except Exception as e:
                    logger.warning(f"Failed to create population dynamics plot: {e}")
                
                try:
                    if self.evolution_visualizer.interactive_mode:
                        trajectory_plot_path = self.evolution_visualizer.create_interactive_3d_trajectory_plot(
                            population_dynamics.elite_trajectories
                        )
                        visualization_paths['3d_trajectories'] = trajectory_plot_path
                except Exception as e:
                    logger.warning(f"Failed to create 3D trajectory plot: {e}")
                
                results['evolution_dynamics'] = {
                    'population_dynamics': population_dynamics,
                    'visualization_paths': visualization_paths,
                    'generations_analyzed': len(generation_data)
                }
                
                evolution_time = time.time() - evolution_start
                logger.info(f"Evolution dynamics analysis completed in {evolution_time:.2f}s")
            else:
                logger.warning("No generation data available for evolution analysis")
                results['evolution_dynamics'] = {}
            
            # Step 3: Pattern Detection
            logger.info("Step 3: Detecting emergent patterns...")
            pattern_start = time.time()
            
            # Perform comprehensive pattern detection
            pattern_results = self.pattern_detector.perform_comprehensive_analysis(
                generation_range=(0, 99)
            )
            
            results['pattern_detection'] = {
                'pattern_results': pattern_results,
                'detector_stats': self.pattern_detector.analysis_stats
            }
            
            pattern_time = time.time() - pattern_start
            logger.info(f"Pattern detection completed in {pattern_time:.2f}s")
            
            # Step 4: Scientific Insight Generation
            logger.info("Step 4: Generating scientific insights...")
            insight_start = time.time()
            
            # Generate comprehensive scientific report
            scientific_report = self.insight_generator.generate_comprehensive_report(
                generation_range=(0, 99)
            )
            
            results['scientific_insights'] = {
                'comprehensive_report': scientific_report
            }
            
            insight_time = time.time() - insight_start
            logger.info(f"Scientific insight generation completed in {insight_time:.2f}s")
            
            # Calculate overall analysis summary
            total_time = time.time() - start_time
            results['analysis_summary'] = {
                'total_analysis_time': total_time,
                'component_times': {
                    'fitness_landscape': landscape_time if 'fitness_landscape' in results else 0,
                    'evolution_dynamics': evolution_time if 'evolution_dynamics' in results else 0,
                    'pattern_detection': pattern_time,
                    'scientific_insights': insight_time
                },
                'data_processed': {
                    'fitness_vectors': len(fitness_vectors) if 'fitness_vectors' in locals() else 0,
                    'generations': len(generation_data) if 'generation_data' in locals() else 0,
                    'patterns_found': pattern_results.total_patterns_found if 'pattern_results' in locals() else 0,
                    'insights_generated': len(scientific_report.overall_insights) if 'scientific_report' in locals() else 0
                }
            }
            
            logger.info(f"Comprehensive analysis completed in {total_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Error during comprehensive analysis: {e}")
            import traceback
            traceback.print_exc()
            results['error'] = str(e)
        
        return results
    
    def generate_analysis_report(self, results: Dict[str, Any]) -> str:
        """
        Generate a comprehensive analysis report.
        
        Args:
            results: Analysis results from run_comprehensive_analysis
            
        Returns:
            Path to generated report file
        """
        report_path = self.output_dir / "comprehensive_analysis_report.txt"
        
        try:
            with open(report_path, 'w') as f:
                f.write("COMPREHENSIVE EVOLUTIONARY COMEDY ANALYSIS REPORT\n")
                f.write("=" * 60 + "\n\n")
                
                # Executive Summary
                f.write("EXECUTIVE SUMMARY\n")
                f.write("-" * 20 + "\n")
                
                if 'analysis_summary' in results:
                    summary = results['analysis_summary']
                    f.write(f"Total Analysis Time: {summary['total_analysis_time']:.2f} seconds\n")
                    f.write(f"Data Processed:\n")
                    for key, value in summary['data_processed'].items():
                        f.write(f"  - {key}: {value}\n")
                    f.write("\n")
                
                # Fitness Landscape Analysis
                if 'fitness_landscape' in results and results['fitness_landscape']:
                    f.write("FITNESS LANDSCAPE ANALYSIS\n")
                    f.write("-" * 30 + "\n")
                    
                    landscape = results['fitness_landscape']
                    if 'landscape_metrics' in landscape:
                        metrics = landscape['landscape_metrics']
                        f.write(f"Landscape Topology:\n")
                        f.write(f"  - Peaks detected: {metrics.num_peaks}\n")
                        f.write(f"  - Valleys detected: {metrics.num_valleys}\n")
                        f.write(f"  - Saddle points: {metrics.num_saddle_points}\n")
                        f.write(f"  - Landscape ruggedness: {metrics.landscape_ruggedness:.4f}\n")
                        f.write(f"  - Effective dimensionality: {metrics.effective_dimensionality}\n")
                        f.write(f"  - Genetic diversity clusters: {metrics.num_clusters}\n\n")
                    
                    if 'correlation_analysis' in landscape:
                        corr = landscape['correlation_analysis']
                        f.write(f"Dimensional Correlations:\n")
                        f.write(f"  - Highly correlated pairs: {len(corr['highly_correlated_pairs'])}\n")
                        for pair in corr['highly_correlated_pairs'][:3]:
                            f.write(f"    • {pair['dim1_name']} ↔ {pair['dim2_name']}: r={pair['pearson_r']:.3f}\n")
                        f.write("\n")
                
                # Evolution Dynamics
                if 'evolution_dynamics' in results and results['evolution_dynamics']:
                    f.write("EVOLUTIONARY DYNAMICS ANALYSIS\n")
                    f.write("-" * 35 + "\n")
                    
                    dynamics = results['evolution_dynamics']['population_dynamics']
                    f.write(f"Population Analysis:\n")
                    f.write(f"  - Generations analyzed: {len(dynamics.generation_stats)}\n")
                    f.write(f"  - Elite trajectories tracked: {len(dynamics.elite_trajectories)}\n")
                    f.write(f"  - Bottleneck events: {len(dynamics.bottleneck_events)}\n")
                    f.write(f"  - Expansion events: {len(dynamics.expansion_events)}\n")
                    f.write(f"  - Fitness autocorrelation: {dynamics.fitness_autocorrelation:.3f}\n")
                    f.write(f"  - Breakthrough frequency: {dynamics.breakthrough_frequency:.3f}\n\n")
                
                # Pattern Detection
                if 'pattern_detection' in results:
                    f.write("PATTERN DETECTION ANALYSIS\n")
                    f.write("-" * 30 + "\n")
                    
                    pattern_results = results['pattern_detection']['pattern_results']
                    f.write(f"Pattern Discovery:\n")
                    f.write(f"  - Total patterns found: {pattern_results.total_patterns_found}\n")
                    f.write(f"  - Pattern diversity: {pattern_results.pattern_diversity:.3f}\n")
                    f.write(f"  - Pattern stability: {pattern_results.pattern_stability:.3f}\n")
                    f.write(f"  - Innovation rate: {pattern_results.innovation_rate:.3f}\n")
                    f.write(f"  - Breakthrough events: {len(pattern_results.breakthrough_events)}\n")
                    f.write(f"  - Humor mechanisms: {len(pattern_results.humor_mechanisms)}\n\n")
                    
                    # Show top breakthrough events
                    if pattern_results.breakthrough_events:
                        f.write("Top Breakthrough Events:\n")
                        for event in pattern_results.breakthrough_events[:3]:
                            f.write(f"  • Generation {event.generation}: {event.change_type} "
                                   f"(magnitude: {event.magnitude:.3f})\n")
                        f.write("\n")
                
                # Scientific Insights
                if 'scientific_insights' in results:
                    f.write("SCIENTIFIC INSIGHTS\n")
                    f.write("-" * 20 + "\n")
                    
                    report = results['scientific_insights']['comprehensive_report']
                    f.write(f"Gene-Trait Relationships: {len(report.gene_trait_relationships)}\n")
                    f.write(f"Humor Genetics Principles: {len(report.humor_genetics_principles)}\n")
                    f.write(f"Scientific Hypotheses: {len(report.generated_hypotheses)}\n")
                    f.write(f"Optimization Recommendations: {len(report.optimization_recommendations)}\n\n")
                    
                    f.write("Key Insights:\n")
                    for insight in report.overall_insights:
                        f.write(f"  • {insight}\n")
                    f.write("\n")
                    
                    f.write("Optimization Recommendations:\n")
                    for rec in report.optimization_recommendations:
                        f.write(f"  • {rec.priority.upper()}: {rec.title}\n")
                        f.write(f"    {rec.description}\n")
                    f.write("\n")
                    
                    f.write("Quality Metrics:\n")
                    f.write(f"  - Insight confidence: {report.insight_confidence:.1%}\n")
                    f.write(f"  - Analysis completeness: {report.analysis_completeness:.1%}\n")
                    f.write(f"  - Reproducibility score: {report.reproducibility_score:.1%}\n\n")
                
                # Technical Details
                f.write("TECHNICAL DETAILS\n")
                f.write("-" * 20 + "\n")
                f.write(f"Database: {self.db_path}\n")
                f.write(f"Output Directory: {self.output_dir}\n")
                f.write(f"Analysis Components: {'All Available' if ANALYSIS_MODULES_AVAILABLE else 'Limited'}\n")
                f.write(f"Core Infrastructure: {'Available' if CORE_MODULES_AVAILABLE else 'Not Available'}\n")
                
                f.write("\nReport generated successfully.\n")
            
            logger.info(f"Comprehensive analysis report saved to: {report_path}")
            return str(report_path)
        
        except Exception as e:
            logger.error(f"Error generating analysis report: {e}")
            return ""
    
    def _create_realistic_phenotype_vector(self, generation: int, target_fitness: float) -> np.ndarray:
        """Create a realistic 37D phenotype vector."""
        # Base vector with some structure
        vector = np.random.random(37)
        
        # Add evolutionary pressure - vectors improve over generations
        improvement_factor = generation / 100.0
        
        # Humor dimensions (0-11) - most important for fitness
        vector[:12] = np.random.beta(2 + improvement_factor * 3, 2) 
        
        # Originality dimensions (12-19) - important for novelty
        vector[12:20] = np.random.gamma(2 + improvement_factor, 0.5)
        vector[12:20] = np.clip(vector[12:20], 0, 2)
        
        # Coherence dimensions (20-26) - important for understanding
        vector[20:27] = np.random.normal(0.7 + improvement_factor * 0.2, 0.2)
        vector[20:27] = np.clip(vector[20:27], 0, 1)
        
        # Timing dimensions (27-31) - important for delivery
        vector[27:32] = np.random.exponential(0.5 + improvement_factor * 0.3)
        vector[27:32] = np.clip(vector[27:32], 0, 1)
        
        # Surprise dimensions (32-34) - important for impact
        vector[32:35] = np.random.uniform(0, 1 + improvement_factor * 0.5, 3)
        vector[32:35] = np.clip(vector[32:35], 0, 1)
        
        # Relatability dimensions (35-36) - important for audience connection
        vector[35:37] = np.random.triangular(0, 0.8 + improvement_factor * 0.2, 1, 2)
        vector[35:37] = np.clip(vector[35:37], 0, 1)
        
        # Add some noise and adjust towards target fitness
        noise = np.random.normal(0, 0.05, 37)
        vector += noise
        
        # Normalize to reasonable range
        vector = np.clip(vector, 0, 1)
        
        return vector
    
    def _get_parent_ids(self, generation: int, individual: int) -> List[str]:
        """Get parent IDs for an individual (simplified)."""
        if generation == 0:
            return []  # First generation has no parents
        
        # Simple parent assignment
        parent1_id = f"demo_gen{generation-1:03d}_ind{individual//2:04d}"
        parent2_id = f"demo_gen{generation-1:03d}_ind{(individual//2 + 1) % 50:04d}"
        
        return [parent1_id, parent2_id]
    
    def _create_breakthrough_genome(self, generation: int) -> GenomeRecord:
        """Create a breakthrough genome with exceptional fitness."""
        # Create high-performance phenotype
        phenotype = np.random.beta(4, 1, 37)  # Skewed towards high values
        
        # Boost specific dimensions for breakthrough
        phenotype[:12] *= 1.2  # Enhanced humor
        phenotype[12:20] *= 1.5  # High originality
        phenotype = np.clip(phenotype, 0, 1)
        
        # Calculate high fitness
        overall_fitness = np.mean(phenotype) * 1.3 + np.random.normal(0, 0.05)
        overall_fitness = min(1.0, overall_fitness)
        
        fitness_scores = {
            "overall": float(overall_fitness),
            "humor": float(np.mean(phenotype[:12])),
            "originality": float(np.mean(phenotype[12:20])),
            "coherence": float(np.mean(phenotype[20:27])),
            "timing": float(np.mean(phenotype[27:32])),
            "surprise": float(np.mean(phenotype[32:35])),
            "relatability": float(np.mean(phenotype[35:37]))
        }
        
        return GenomeRecord(
            joke_id=f"breakthrough_gen{generation:03d}",
            content=f"Breakthrough joke discovered at generation {generation}",
            phenotype_vector=phenotype.tolist(),
            fitness_scores=fitness_scores,
            generation=generation,
            parent_ids=[],
            metadata={
                "created_by": "breakthrough_generator",
                "breakthrough": True,
                "discovery_generation": generation
            }
        )


def main():
    """Run the comprehensive analysis demo."""
    print("Comprehensive Evolutionary Comedy Analysis Demo")
    print("=" * 60)
    print()
    
    if not ANALYSIS_MODULES_AVAILABLE:
        print("❌ Analysis modules are not available.")
        print("Please ensure all required dependencies are installed:")
        print("  pip install scikit-learn statsmodels matplotlib plotly umap-learn")
        return
    
    print("✅ Analysis modules loaded successfully")
    
    # Initialize demo
    demo = ComprehensiveAnalysisDemo(
        db_path="demo_evolutionary_comedy.db",
        output_dir="comprehensive_analysis_demo",
        demo_data_size=5000
    )
    
    # Check if we need to generate demo data
    try:
        # Try to load some data first
        if CORE_MODULES_AVAILABLE:
            test_vectors, test_scores, test_ids = demo.fitness_analyzer.load_fitness_data(max_samples=10)
            if len(test_vectors) == 0:
                print("📊 No existing data found. Generating demo dataset...")
                if demo.generate_demo_data():
                    print("✅ Demo data generated successfully")
                else:
                    print("❌ Failed to generate demo data")
                    return
            else:
                print(f"✅ Found existing data: {len(test_vectors)} records")
        else:
            print("⚠️  Core modules not available. Please ensure database contains data for analysis.")
    except Exception as e:
        print(f"⚠️  Error checking existing data: {e}")
        print("Proceeding with analysis of any available data...")
    
    # Run comprehensive analysis
    print("\n🔬 Starting comprehensive evolutionary analysis...")
    print("This may take several minutes depending on data size and system performance.")
    print()
    
    results = demo.run_comprehensive_analysis()
    
    if not results:
        print("❌ Analysis failed or returned no results")
        return
    
    # Generate report
    print("📝 Generating comprehensive analysis report...")
    report_path = demo.generate_analysis_report(results)
    
    if report_path:
        print(f"✅ Analysis complete! Report saved to: {report_path}")
    else:
        print("⚠️  Report generation failed")
    
    # Print summary to console
    print("\n" + "=" * 60)
    print("ANALYSIS SUMMARY")
    print("=" * 60)
    
    if 'analysis_summary' in results:
        summary = results['analysis_summary']
        print(f"Total Analysis Time: {summary['total_analysis_time']:.2f} seconds")
        print(f"Components Analyzed:")
        for component, time_taken in summary['component_times'].items():
            print(f"  • {component.replace('_', ' ').title()}: {time_taken:.2f}s")
        
        print(f"\nData Processed:")
        for data_type, count in summary['data_processed'].items():
            print(f"  • {data_type.replace('_', ' ').title()}: {count}")
    
    # Key findings
    if 'scientific_insights' in results and results['scientific_insights']:
        report = results['scientific_insights']['comprehensive_report']
        print(f"\nKey Scientific Findings:")
        print(f"  • {len(report.gene_trait_relationships)} gene-trait relationships discovered")
        print(f"  • {len(report.humor_genetics_principles)} humor genetics principles identified")
        print(f"  • {len(report.generated_hypotheses)} testable hypotheses generated")
        print(f"  • {len(report.optimization_recommendations)} optimization recommendations")
        
        if report.overall_insights:
            print(f"\nTop Insights:")
            for i, insight in enumerate(report.overall_insights[:3], 1):
                print(f"  {i}. {insight}")
    
    # File locations
    print(f"\nOutput Files:")
    print(f"  • Database: {demo.db_path}")
    print(f"  • Analysis Results: {demo.output_dir}")
    if report_path:
        print(f"  • Comprehensive Report: {report_path}")
    
    print("\n✨ Comprehensive evolutionary comedy analysis demonstration complete!")
    print("Check the output directory for detailed visualizations and analysis results.")


if __name__ == "__main__":
    main()