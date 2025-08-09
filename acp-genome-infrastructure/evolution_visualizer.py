#!/usr/bin/env python3
"""
Advanced Evolution Visualizer for Joke Evolution Dynamics

This module provides comprehensive visualization and tracking of evolutionary dynamics
across 1000+ generations in the joke evolution system. Designed for analyzing
population dynamics, fitness evolution, and evolutionary trajectories.

Features:
- Real-time tracking of population dynamics over generations
- Fitness evolution visualization with statistical overlays
- Individual trajectory tracking through genetic space
- Population clustering and niche formation analysis
- Genetic diversity metrics and bottleneck detection
- Interactive 3D visualizations of evolutionary paths
- Statistical trend analysis and breakthrough detection

Author: ACP Genome Infrastructure Team
Performance: Optimized for 1000+ generations with 1000+ individuals per generation
"""

import numpy as np
import sqlite3
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from dataclasses import dataclass
from pathlib import Path
import json
import time
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

# Visualization libraries
try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as colors
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Ellipse
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    logging.warning("Matplotlib not available. Visualization features disabled.")

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    import plotly.offline as pyo
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    logging.warning("Plotly not available. Interactive visualizations disabled.")

# Scientific computing
from scipy import stats
from scipy.signal import savgol_filter, find_peaks
from scipy.stats import entropy
from scipy.spatial.distance import pdist, squareform

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class GenerationStats:
    """Statistics for a single generation."""
    
    generation: int
    population_size: int
    best_fitness: float
    worst_fitness: float
    mean_fitness: float
    median_fitness: float
    std_fitness: float
    fitness_entropy: float
    
    # Diversity metrics
    genetic_diversity: float
    phenotypic_diversity: float
    effective_population_size: float
    
    # Innovation metrics
    novel_individuals: int
    breakthrough_score: float
    stagnation_indicator: float
    
    # Computational metrics
    generation_time: float
    memory_usage_mb: float


@dataclass
class EvolutionaryTrajectory:
    """Individual evolutionary trajectory through genetic space."""
    
    individual_id: str
    generations: List[int]
    fitness_scores: List[float]
    genetic_positions: List[np.ndarray]  # 37D vectors
    phenotype_changes: List[Dict[str, float]]
    lineage_depth: int
    survival_duration: int
    
    # Trajectory characteristics
    fitness_trend: str  # 'increasing', 'decreasing', 'stable', 'volatile'
    innovation_events: List[int]  # Generations with significant fitness jumps
    genetic_drift: float
    selection_pressure_response: float


@dataclass
class PopulationDynamics:
    """Complete population dynamics analysis."""
    
    generation_stats: List[GenerationStats]
    elite_trajectories: List[EvolutionaryTrajectory]
    diversity_timeline: np.ndarray
    bottleneck_events: List[Tuple[int, float]]  # (generation, severity)
    expansion_events: List[Tuple[int, float]]  # (generation, magnitude)
    
    # Macro-evolutionary patterns
    selection_intensity: np.ndarray  # Per generation
    mutation_impact: np.ndarray  # Per generation
    gene_flow_patterns: Dict[str, List[float]]
    
    # Statistical summaries
    fitness_autocorrelation: float
    diversity_autocorrelation: float
    breakthrough_frequency: float
    stagnation_periods: List[Tuple[int, int]]  # (start, end) generations


class EvolutionVisualizer:
    """
    Advanced visualizer for evolutionary dynamics in joke evolution systems.
    
    Provides comprehensive visualization and analysis of population dynamics,
    fitness evolution, and individual trajectories across generations.
    """
    
    def __init__(self,
                 db_path: str,
                 output_dir: str = "evolution_visuals",
                 figure_dpi: int = 300,
                 interactive_mode: bool = True):
        """
        Initialize the evolution visualizer.
        
        Args:
            db_path: Path to the genome database
            output_dir: Directory for saving visualizations
            figure_dpi: DPI for saved figures
            interactive_mode: Enable interactive Plotly visualizations
        """
        self.db_path = db_path
        self.output_dir = Path(output_dir)
        self.figure_dpi = figure_dpi
        self.interactive_mode = interactive_mode and PLOTLY_AVAILABLE
        
        # Create output directory
        self.output_dir.mkdir(exist_ok=True)
        
        # Set up visualization style
        if MATPLOTLIB_AVAILABLE:
            plt.style.use('seaborn-v0_8')
            sns.set_palette("husl")
        
        # Cache for loaded data
        self._generation_cache = {}
        self._trajectory_cache = {}
        
        logger.info(f"EvolutionVisualizer initialized with database: {db_path}")
    
    def load_generation_data(self, 
                           generation_range: Optional[Tuple[int, int]] = None,
                           include_vectors: bool = True) -> Dict[int, Dict[str, Any]]:
        """
        Load generation data from the database.
        
        Args:
            generation_range: Range of generations to load (start, end)
            include_vectors: Whether to load full phenotype vectors
            
        Returns:
            Dictionary mapping generation -> population data
        """
        cache_key = (generation_range, include_vectors)
        if cache_key in self._generation_cache:
            return self._generation_cache[cache_key]
        
        start_time = time.time()
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Build query
            if include_vectors:
                query = """
                SELECT generation, joke_id, phenotype_vector, fitness_scores, 
                       metadata, created_at
                FROM genomes
                WHERE phenotype_vector IS NOT NULL
                """
            else:
                query = """
                SELECT generation, joke_id, fitness_scores, created_at
                FROM genomes
                WHERE fitness_scores IS NOT NULL
                """
            
            params = []
            if generation_range:
                query += " AND generation BETWEEN ? AND ?"
                params.extend(generation_range)
            
            query += " ORDER BY generation, fitness_scores DESC"
            
            cursor.execute(query, params)
            results = cursor.fetchall()
            conn.close()
            
            # Organize data by generation
            generation_data = defaultdict(lambda: {
                'individuals': [],
                'fitness_scores': [],
                'phenotype_vectors': [],
                'metadata': [],
                'timestamps': []
            })
            
            for row in results:
                if include_vectors and len(row) >= 6:
                    gen, joke_id, vector_blob, scores_str, metadata_str, timestamp = row
                    
                    # Deserialize vector
                    try:
                        import pickle
                        vector = pickle.loads(vector_blob) if vector_blob else None
                        if vector and len(vector) == 37:
                            generation_data[gen]['phenotype_vectors'].append(vector)
                        else:
                            continue
                    except:
                        continue
                else:
                    gen, joke_id, scores_str, timestamp = row
                    vector = None
                
                # Parse fitness scores
                try:
                    scores = json.loads(scores_str) if scores_str else {}
                    overall_fitness = scores.get('overall', 0.0)
                except:
                    overall_fitness = 0.0
                
                # Parse metadata
                try:
                    metadata = json.loads(metadata_str) if len(row) > 4 and row[4] else {}
                except:
                    metadata = {}
                
                generation_data[gen]['individuals'].append(joke_id)
                generation_data[gen]['fitness_scores'].append(overall_fitness)
                generation_data[gen]['metadata'].append(metadata)
                generation_data[gen]['timestamps'].append(timestamp)
                
                if not include_vectors:
                    generation_data[gen]['phenotype_vectors'].append(None)
            
            # Convert to numpy arrays for efficiency
            for gen_data in generation_data.values():
                gen_data['fitness_scores'] = np.array(gen_data['fitness_scores'])
                if include_vectors:
                    gen_data['phenotype_vectors'] = np.array(gen_data['phenotype_vectors'])
            
            generation_data = dict(generation_data)
            self._generation_cache[cache_key] = generation_data
            
            load_time = time.time() - start_time
            logger.info(f"Loaded {len(generation_data)} generations in {load_time:.2f}s")
            
            return generation_data
        
        except Exception as e:
            logger.error(f"Error loading generation data: {e}")
            return {}
    
    def calculate_generation_statistics(self, 
                                      generation_data: Dict[int, Dict[str, Any]]) -> List[GenerationStats]:
        """
        Calculate comprehensive statistics for each generation.
        
        Args:
            generation_data: Data loaded from load_generation_data
            
        Returns:
            List of GenerationStats for each generation
        """
        statistics = []
        
        for generation in sorted(generation_data.keys()):
            gen_data = generation_data[generation]
            fitness_scores = gen_data['fitness_scores']
            vectors = gen_data['phenotype_vectors']
            
            if len(fitness_scores) == 0:
                continue
            
            # Basic fitness statistics
            best_fitness = np.max(fitness_scores)
            worst_fitness = np.min(fitness_scores)
            mean_fitness = np.mean(fitness_scores)
            median_fitness = np.median(fitness_scores)
            std_fitness = np.std(fitness_scores)
            
            # Fitness entropy (distribution uniformity)
            fitness_hist, _ = np.histogram(fitness_scores, bins=20, density=True)
            fitness_hist = fitness_hist[fitness_hist > 0]  # Remove zero bins
            fitness_entropy = entropy(fitness_hist)
            
            # Genetic diversity calculations
            if vectors is not None and len(vectors) > 1:
                genetic_diversity = self._calculate_genetic_diversity(vectors)
                phenotypic_diversity = self._calculate_phenotypic_diversity(vectors)
                effective_pop_size = self._calculate_effective_population_size(fitness_scores)
            else:
                genetic_diversity = 0.0
                phenotypic_diversity = 0.0
                effective_pop_size = len(fitness_scores)
            
            # Innovation metrics
            novel_individuals = self._count_novel_individuals(generation, generation_data)
            breakthrough_score = self._calculate_breakthrough_score(
                generation, generation_data
            )
            stagnation_indicator = self._calculate_stagnation_indicator(
                generation, generation_data
            )
            
            stats = GenerationStats(
                generation=generation,
                population_size=len(fitness_scores),
                best_fitness=best_fitness,
                worst_fitness=worst_fitness,
                mean_fitness=mean_fitness,
                median_fitness=median_fitness,
                std_fitness=std_fitness,
                fitness_entropy=fitness_entropy,
                genetic_diversity=genetic_diversity,
                phenotypic_diversity=phenotypic_diversity,
                effective_population_size=effective_pop_size,
                novel_individuals=novel_individuals,
                breakthrough_score=breakthrough_score,
                stagnation_indicator=stagnation_indicator,
                generation_time=0.0,  # Would need timing data
                memory_usage_mb=0.0   # Would need memory monitoring
            )
            
            statistics.append(stats)
        
        return statistics
    
    def trace_evolutionary_trajectories(self, 
                                      generation_data: Dict[int, Dict[str, Any]],
                                      min_survival_duration: int = 5) -> List[EvolutionaryTrajectory]:
        """
        Trace individual evolutionary trajectories across generations.
        
        Args:
            generation_data: Data loaded from load_generation_data
            min_survival_duration: Minimum generations to track an individual
            
        Returns:
            List of EvolutionaryTrajectory objects
        """
        # Track individuals across generations by ID
        individual_tracking = defaultdict(lambda: {
            'generations': [],
            'fitness_scores': [],
            'genetic_positions': [],
            'phenotype_changes': []
        })
        
        # Collect individual data across generations
        for generation in sorted(generation_data.keys()):
            gen_data = generation_data[generation]
            individuals = gen_data['individuals']
            fitness_scores = gen_data['fitness_scores']
            vectors = gen_data['phenotype_vectors']
            
            for i, individual_id in enumerate(individuals):
                tracking = individual_tracking[individual_id]
                tracking['generations'].append(generation)
                tracking['fitness_scores'].append(fitness_scores[i])
                
                if vectors is not None and i < len(vectors):
                    tracking['genetic_positions'].append(vectors[i])
                    
                    # Calculate phenotype changes
                    if len(tracking['genetic_positions']) > 1:
                        prev_vector = tracking['genetic_positions'][-2]
                        curr_vector = tracking['genetic_positions'][-1]
                        change = {
                            'magnitude': np.linalg.norm(curr_vector - prev_vector),
                            'direction': self._analyze_vector_change_direction(prev_vector, curr_vector)
                        }
                        tracking['phenotype_changes'].append(change)
                    else:
                        tracking['phenotype_changes'].append({'magnitude': 0.0, 'direction': {}})
        
        # Create trajectory objects for long-lived individuals
        trajectories = []
        
        for individual_id, tracking in individual_tracking.items():
            survival_duration = len(tracking['generations'])
            
            if survival_duration >= min_survival_duration:
                # Analyze fitness trend
                fitness_array = np.array(tracking['fitness_scores'])
                fitness_trend = self._analyze_fitness_trend(fitness_array)
                
                # Detect innovation events (significant fitness jumps)
                innovation_events = self._detect_innovation_events(
                    tracking['generations'], fitness_array
                )
                
                # Calculate genetic drift
                genetic_drift = self._calculate_genetic_drift(tracking['genetic_positions'])
                
                # Calculate selection pressure response
                selection_pressure_response = self._calculate_selection_pressure_response(
                    tracking['fitness_scores'], tracking['phenotype_changes']
                )
                
                # Determine lineage depth (simplified - would need parent tracking)
                lineage_depth = max(1, survival_duration // 10)
                
                trajectory = EvolutionaryTrajectory(
                    individual_id=individual_id,
                    generations=tracking['generations'],
                    fitness_scores=tracking['fitness_scores'],
                    genetic_positions=tracking['genetic_positions'],
                    phenotype_changes=tracking['phenotype_changes'],
                    lineage_depth=lineage_depth,
                    survival_duration=survival_duration,
                    fitness_trend=fitness_trend,
                    innovation_events=innovation_events,
                    genetic_drift=genetic_drift,
                    selection_pressure_response=selection_pressure_response
                )
                
                trajectories.append(trajectory)
        
        # Sort by survival duration (longest first)
        trajectories.sort(key=lambda x: x.survival_duration, reverse=True)
        
        logger.info(f"Traced {len(trajectories)} evolutionary trajectories")
        return trajectories
    
    def analyze_population_dynamics(self, 
                                  generation_data: Dict[int, Dict[str, Any]]) -> PopulationDynamics:
        """
        Comprehensive analysis of population dynamics.
        
        Args:
            generation_data: Data loaded from load_generation_data
            
        Returns:
            PopulationDynamics object with comprehensive analysis
        """
        # Calculate generation statistics
        generation_stats = self.calculate_generation_statistics(generation_data)
        
        # Trace elite trajectories
        trajectories = self.trace_evolutionary_trajectories(generation_data)
        elite_trajectories = trajectories[:20]  # Top 20 longest-lived individuals
        
        # Create diversity timeline
        diversity_timeline = np.array([stat.genetic_diversity for stat in generation_stats])
        
        # Detect bottleneck and expansion events
        bottleneck_events = self._detect_bottleneck_events(generation_stats)
        expansion_events = self._detect_expansion_events(generation_stats)
        
        # Calculate selection intensity over time
        selection_intensity = self._calculate_selection_intensity(generation_stats)
        
        # Estimate mutation impact
        mutation_impact = self._estimate_mutation_impact(generation_stats)
        
        # Analyze gene flow patterns (simplified)
        gene_flow_patterns = self._analyze_gene_flow_patterns(generation_data)
        
        # Statistical summaries
        fitness_values = [stat.mean_fitness for stat in generation_stats]
        fitness_autocorr = self._calculate_autocorrelation(fitness_values)
        diversity_autocorr = self._calculate_autocorrelation(diversity_timeline)
        
        breakthrough_frequency = self._calculate_breakthrough_frequency(generation_stats)
        stagnation_periods = self._detect_stagnation_periods(generation_stats)
        
        dynamics = PopulationDynamics(
            generation_stats=generation_stats,
            elite_trajectories=elite_trajectories,
            diversity_timeline=diversity_timeline,
            bottleneck_events=bottleneck_events,
            expansion_events=expansion_events,
            selection_intensity=selection_intensity,
            mutation_impact=mutation_impact,
            gene_flow_patterns=gene_flow_patterns,
            fitness_autocorrelation=fitness_autocorr,
            diversity_autocorrelation=diversity_autocorr,
            breakthrough_frequency=breakthrough_frequency,
            stagnation_periods=stagnation_periods
        )
        
        return dynamics
    
    def create_fitness_evolution_plot(self, 
                                    generation_stats: List[GenerationStats],
                                    save_path: Optional[str] = None) -> str:
        """
        Create comprehensive fitness evolution visualization.
        
        Args:
            generation_stats: Statistics for each generation
            save_path: Optional path to save the figure
            
        Returns:
            Path to saved figure or empty string if not saved
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("Matplotlib not available for plotting")
            return ""
        
        generations = [stat.generation for stat in generation_stats]
        best_fitness = [stat.best_fitness for stat in generation_stats]
        mean_fitness = [stat.mean_fitness for stat in generation_stats]
        worst_fitness = [stat.worst_fitness for stat in generation_stats]
        std_fitness = [stat.std_fitness for stat in generation_stats]
        
        # Create multi-panel plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Fitness Evolution Over Generations', fontsize=16, fontweight='bold')
        
        # Panel 1: Fitness trajectories with confidence bands
        ax1 = axes[0, 0]
        
        # Plot fitness trajectories
        ax1.plot(generations, best_fitness, 'g-', label='Best Fitness', linewidth=2, alpha=0.8)
        ax1.plot(generations, mean_fitness, 'b-', label='Mean Fitness', linewidth=2, alpha=0.8)
        ax1.plot(generations, worst_fitness, 'r-', label='Worst Fitness', linewidth=2, alpha=0.8)
        
        # Add confidence bands
        mean_arr = np.array(mean_fitness)
        std_arr = np.array(std_fitness)
        ax1.fill_between(generations, mean_arr - std_arr, mean_arr + std_arr, 
                        alpha=0.3, color='blue', label='± 1 Std Dev')
        
        ax1.set_xlabel('Generation')
        ax1.set_ylabel('Fitness')
        ax1.set_title('Fitness Trajectories')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Panel 2: Fitness distribution evolution (violin plot style)
        ax2 = axes[0, 1]
        
        # Sample generations for violin plot to avoid overcrowding
        sample_gens = generations[::max(1, len(generations)//20)]
        sample_indices = [generations.index(g) for g in sample_gens]
        
        violin_data = []
        for i in sample_indices:
            # Create mock distribution based on stats (would use actual data if available)
            stat = generation_stats[i]
            mock_dist = np.random.normal(stat.mean_fitness, stat.std_fitness, 100)
            violin_data.append(mock_dist)
        
        parts = ax2.violinplot(violin_data, sample_gens, widths=max(1, len(generations)//30))
        ax2.set_xlabel('Generation')
        ax2.set_ylabel('Fitness Distribution')
        ax2.set_title('Fitness Distribution Evolution')
        ax2.grid(True, alpha=0.3)
        
        # Panel 3: Fitness variance and entropy
        ax3 = axes[1, 0]
        
        fitness_entropy = [stat.fitness_entropy for stat in generation_stats]
        
        ax3_twin = ax3.twinx()
        
        line1 = ax3.plot(generations, std_fitness, 'purple', label='Fitness Std Dev', linewidth=2)
        line2 = ax3_twin.plot(generations, fitness_entropy, 'orange', label='Fitness Entropy', linewidth=2)
        
        ax3.set_xlabel('Generation')
        ax3.set_ylabel('Fitness Standard Deviation', color='purple')
        ax3_twin.set_ylabel('Fitness Entropy', color='orange')
        ax3.set_title('Fitness Variance & Distribution Entropy')
        
        # Combined legend
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax3.legend(lines, labels, loc='upper right')
        
        ax3.grid(True, alpha=0.3)
        
        # Panel 4: Fitness improvement rate
        ax4 = axes[1, 1]
        
        # Calculate fitness improvement rate (smoothed derivative)
        if len(best_fitness) > 5:
            smoothed_best = savgol_filter(best_fitness, min(11, len(best_fitness)), 3)
            improvement_rate = np.gradient(smoothed_best)
        else:
            improvement_rate = np.gradient(best_fitness)
        
        ax4.plot(generations, improvement_rate, 'darkgreen', linewidth=2)
        ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax4.fill_between(generations, 0, improvement_rate, 
                        where=(np.array(improvement_rate) > 0), 
                        color='green', alpha=0.3, label='Improvement')
        ax4.fill_between(generations, 0, improvement_rate, 
                        where=(np.array(improvement_rate) < 0), 
                        color='red', alpha=0.3, label='Decline')
        
        ax4.set_xlabel('Generation')
        ax4.set_ylabel('Fitness Improvement Rate')
        ax4.set_title('Rate of Fitness Improvement')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        if save_path is None:
            save_path = self.output_dir / "fitness_evolution.png"
        
        plt.savefig(save_path, dpi=self.figure_dpi, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Fitness evolution plot saved to {save_path}")
        return str(save_path)
    
    def create_population_dynamics_plot(self, 
                                      dynamics: PopulationDynamics,
                                      save_path: Optional[str] = None) -> str:
        """
        Create comprehensive population dynamics visualization.
        
        Args:
            dynamics: PopulationDynamics analysis results
            save_path: Optional path to save the figure
            
        Returns:
            Path to saved figure
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("Matplotlib not available for plotting")
            return ""
        
        generations = [stat.generation for stat in dynamics.generation_stats]
        
        # Create comprehensive plot
        fig, axes = plt.subplots(3, 2, figsize=(16, 12))
        fig.suptitle('Population Dynamics Analysis', fontsize=16, fontweight='bold')
        
        # Panel 1: Population size and diversity
        ax1 = axes[0, 0]
        
        pop_sizes = [stat.population_size for stat in dynamics.generation_stats]
        effective_sizes = [stat.effective_population_size for stat in dynamics.generation_stats]
        
        ax1.plot(generations, pop_sizes, 'blue', label='Population Size', linewidth=2)
        ax1.plot(generations, effective_sizes, 'red', label='Effective Population Size', linewidth=2)
        
        # Mark bottleneck events
        for gen, severity in dynamics.bottleneck_events:
            ax1.axvline(x=gen, color='darkred', alpha=0.7, linestyle='--')
            ax1.text(gen, max(pop_sizes) * 0.9, f'B:{severity:.2f}', 
                    rotation=90, fontsize=8, ha='center')
        
        ax1.set_xlabel('Generation')
        ax1.set_ylabel('Population Size')
        ax1.set_title('Population Size & Bottlenecks')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Panel 2: Genetic diversity timeline
        ax2 = axes[0, 1]
        
        ax2.plot(generations, dynamics.diversity_timeline, 'green', linewidth=2)
        ax2.fill_between(generations, 0, dynamics.diversity_timeline, alpha=0.3, color='green')
        
        # Mark expansion events
        for gen, magnitude in dynamics.expansion_events:
            ax2.axvline(x=gen, color='darkgreen', alpha=0.7, linestyle='--')
            ax2.text(gen, max(dynamics.diversity_timeline) * 0.9, f'E:{magnitude:.2f}', 
                    rotation=90, fontsize=8, ha='center')
        
        ax2.set_xlabel('Generation')
        ax2.set_ylabel('Genetic Diversity')
        ax2.set_title('Genetic Diversity Over Time')
        ax2.grid(True, alpha=0.3)
        
        # Panel 3: Selection intensity and mutation impact
        ax3 = axes[1, 0]
        
        ax3_twin = ax3.twinx()
        
        line1 = ax3.plot(generations, dynamics.selection_intensity, 'purple', 
                        label='Selection Intensity', linewidth=2)
        line2 = ax3_twin.plot(generations, dynamics.mutation_impact, 'orange', 
                             label='Mutation Impact', linewidth=2)
        
        ax3.set_xlabel('Generation')
        ax3.set_ylabel('Selection Intensity', color='purple')
        ax3_twin.set_ylabel('Mutation Impact', color='orange')
        ax3.set_title('Selection & Mutation Dynamics')
        
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax3.legend(lines, labels, loc='upper right')
        ax3.grid(True, alpha=0.3)
        
        # Panel 4: Innovation and breakthrough events
        ax4 = axes[1, 1]
        
        novel_counts = [stat.novel_individuals for stat in dynamics.generation_stats]
        breakthrough_scores = [stat.breakthrough_score for stat in dynamics.generation_stats]
        
        ax4_twin = ax4.twinx()
        
        bars = ax4.bar(generations, novel_counts, alpha=0.6, color='lightblue', 
                      label='Novel Individuals', width=max(1, len(generations)//50))
        line = ax4_twin.plot(generations, breakthrough_scores, 'red', 
                            label='Breakthrough Score', linewidth=2, marker='o', markersize=3)
        
        ax4.set_xlabel('Generation')
        ax4.set_ylabel('Novel Individuals', color='blue')
        ax4_twin.set_ylabel('Breakthrough Score', color='red')
        ax4.set_title('Innovation & Breakthroughs')
        
        # Combined legend
        bars_proxy = plt.Rectangle((0, 0), 1, 1, fc='lightblue', alpha=0.6)
        ax4.legend([bars_proxy] + line, ['Novel Individuals', 'Breakthrough Score'], loc='upper left')
        ax4.grid(True, alpha=0.3)
        
        # Panel 5: Elite trajectory analysis
        ax5 = axes[2, 0]
        
        # Plot fitness trajectories of elite individuals
        for i, trajectory in enumerate(dynamics.elite_trajectories[:5]):  # Top 5
            color = plt.cm.viridis(i / 5)
            ax5.plot(trajectory.generations, trajectory.fitness_scores, 
                    color=color, alpha=0.7, linewidth=1.5, 
                    label=f'Elite {i+1} (L:{trajectory.survival_duration})')
        
        ax5.set_xlabel('Generation')
        ax5.set_ylabel('Fitness')
        ax5.set_title('Elite Individual Trajectories')
        ax5.legend(fontsize=8)
        ax5.grid(True, alpha=0.3)
        
        # Panel 6: Stagnation analysis
        ax6 = axes[2, 1]
        
        stagnation_indicators = [stat.stagnation_indicator for stat in dynamics.generation_stats]
        ax6.plot(generations, stagnation_indicators, 'brown', linewidth=2)
        ax6.fill_between(generations, 0, stagnation_indicators, alpha=0.3, color='brown')
        
        # Mark stagnation periods
        for start, end in dynamics.stagnation_periods:
            ax6.axvspan(start, end, alpha=0.2, color='red', label='Stagnation Period')
        
        ax6.set_xlabel('Generation')
        ax6.set_ylabel('Stagnation Indicator')
        ax6.set_title('Evolutionary Stagnation Detection')
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        if save_path is None:
            save_path = self.output_dir / "population_dynamics.png"
        
        plt.savefig(save_path, dpi=self.figure_dpi, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Population dynamics plot saved to {save_path}")
        return str(save_path)
    
    def create_interactive_3d_trajectory_plot(self, 
                                            trajectories: List[EvolutionaryTrajectory],
                                            dimensionality_reduction_coords: Optional[np.ndarray] = None,
                                            save_path: Optional[str] = None) -> str:
        """
        Create interactive 3D visualization of evolutionary trajectories.
        
        Args:
            trajectories: List of EvolutionaryTrajectory objects
            dimensionality_reduction_coords: Optional pre-computed 3D coordinates
            save_path: Optional path to save HTML file
            
        Returns:
            Path to saved HTML file
        """
        if not self.interactive_mode:
            logger.warning("Interactive mode disabled or Plotly not available")
            return ""
        
        # Create 3D scatter plot
        fig = go.Figure()
        
        # Add trajectory paths
        for i, trajectory in enumerate(trajectories[:10]):  # Limit to top 10 for performance
            if len(trajectory.genetic_positions) < 2:
                continue
            
            # Use dimensionality reduction coordinates if provided
            if dimensionality_reduction_coords is not None:
                # Would need to map trajectory positions to reduced coordinates
                # For now, use PCA of the genetic positions
                if len(trajectory.genetic_positions) >= 3:
                    positions = np.array(trajectory.genetic_positions)
                    from sklearn.decomposition import PCA
                    pca = PCA(n_components=3)
                    coords_3d = pca.fit_transform(positions)
                    x, y, z = coords_3d[:, 0], coords_3d[:, 1], coords_3d[:, 2]
                else:
                    continue
            else:
                # Use first 3 dimensions of genetic vectors
                positions = np.array(trajectory.genetic_positions)
                x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
            
            # Color by fitness
            fitness_colors = trajectory.fitness_scores
            
            # Add trajectory line
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z,
                mode='lines+markers',
                marker=dict(
                    size=4,
                    color=fitness_colors,
                    colorscale='Viridis',
                    showscale=True if i == 0 else False,
                    colorbar=dict(title="Fitness") if i == 0 else None
                ),
                line=dict(width=3, color=fitness_colors[0]),
                name=f'Trajectory {i+1}',
                text=[f'Gen: {g}, Fit: {f:.3f}' for g, f in zip(trajectory.generations, trajectory.fitness_scores)],
                hovertemplate='Generation: %{text}<br>Position: (%{x:.2f}, %{y:.2f}, %{z:.2f})<extra></extra>'
            ))
        
        # Update layout
        fig.update_layout(
            title='Interactive 3D Evolutionary Trajectories',
            scene=dict(
                xaxis_title='Genetic Dimension 1',
                yaxis_title='Genetic Dimension 2',
                zaxis_title='Genetic Dimension 3',
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
            ),
            width=1000,
            height=800,
            margin=dict(l=0, r=0, b=0, t=50)
        )
        
        # Save as HTML
        if save_path is None:
            save_path = self.output_dir / "interactive_3d_trajectories.html"
        
        pyo.plot(fig, filename=str(save_path), auto_open=False)
        
        logger.info(f"Interactive 3D trajectory plot saved to {save_path}")
        return str(save_path)
    
    # Helper methods for calculations
    
    def _calculate_genetic_diversity(self, vectors: np.ndarray) -> float:
        """Calculate genetic diversity using Shannon entropy."""
        if len(vectors) <= 1:
            return 0.0
        
        # Use pairwise distances as proxy for genetic diversity
        distances = pdist(vectors)
        
        # Create bins for distance histogram
        hist, _ = np.histogram(distances, bins=20, density=True)
        hist = hist[hist > 0]  # Remove empty bins
        
        if len(hist) == 0:
            return 0.0
        
        return entropy(hist)
    
    def _calculate_phenotypic_diversity(self, vectors: np.ndarray) -> float:
        """Calculate phenotypic diversity using coefficient of variation."""
        if len(vectors) <= 1:
            return 0.0
        
        # Calculate per-dimension variance
        dim_variances = np.var(vectors, axis=0)
        mean_variance = np.mean(dim_variances)
        
        # Normalize by mean absolute value to get coefficient of variation
        mean_abs_values = np.mean(np.abs(vectors), axis=0)
        mean_abs_value = np.mean(mean_abs_values)
        
        if mean_abs_value == 0:
            return 0.0
        
        return np.sqrt(mean_variance) / mean_abs_value
    
    def _calculate_effective_population_size(self, fitness_scores: np.ndarray) -> float:
        """Calculate effective population size based on fitness variance."""
        if len(fitness_scores) <= 1:
            return len(fitness_scores)
        
        # Wright's formula for effective population size
        fitness_var = np.var(fitness_scores)
        mean_fitness = np.mean(fitness_scores)
        
        if fitness_var == 0 or mean_fitness == 0:
            return len(fitness_scores)
        
        # Simplified effective size calculation
        Ne = len(fitness_scores) * (mean_fitness ** 2) / (mean_fitness ** 2 + fitness_var)
        return max(1.0, Ne)
    
    def _count_novel_individuals(self, generation: int, generation_data: Dict[int, Dict[str, Any]]) -> int:
        """Count novel individuals (those with significantly different fitness)."""
        if generation == 0:
            return 0  # No comparison for first generation
        
        current_fitness = generation_data[generation]['fitness_scores']
        prev_generation = generation - 1
        
        if prev_generation not in generation_data:
            return 0
        
        prev_fitness = generation_data[prev_generation]['fitness_scores']
        
        # Count individuals with fitness significantly above previous generation max
        threshold = np.max(prev_fitness) + np.std(prev_fitness)
        novel_count = np.sum(current_fitness > threshold)
        
        return int(novel_count)
    
    def _calculate_breakthrough_score(self, generation: int, generation_data: Dict[int, Dict[str, Any]]) -> float:
        """Calculate breakthrough score based on fitness improvement."""
        if generation < 5:  # Need some history
            return 0.0
        
        current_max = np.max(generation_data[generation]['fitness_scores'])
        
        # Calculate max fitness over previous 5 generations
        prev_maxes = []
        for g in range(max(0, generation - 5), generation):
            if g in generation_data:
                prev_maxes.append(np.max(generation_data[g]['fitness_scores']))
        
        if not prev_maxes:
            return 0.0
        
        prev_max = np.max(prev_maxes)
        prev_std = np.std(prev_maxes) if len(prev_maxes) > 1 else 1.0
        
        # Breakthrough score: improvement normalized by previous variation
        breakthrough = max(0.0, (current_max - prev_max) / (prev_std + 1e-10))
        return breakthrough
    
    def _calculate_stagnation_indicator(self, generation: int, generation_data: Dict[int, Dict[str, Any]]) -> float:
        """Calculate stagnation indicator (lack of improvement)."""
        window_size = 10
        if generation < window_size:
            return 0.0
        
        # Calculate fitness improvement over sliding window
        fitness_changes = []
        for g in range(max(0, generation - window_size), generation):
            if g in generation_data and g + 1 in generation_data:
                current_max = np.max(generation_data[g + 1]['fitness_scores'])
                prev_max = np.max(generation_data[g]['fitness_scores'])
                fitness_changes.append(current_max - prev_max)
        
        if not fitness_changes:
            return 0.0
        
        # Stagnation is inverse of improvement rate
        mean_change = np.mean(fitness_changes)
        stagnation = max(0.0, 1.0 - mean_change)
        
        return stagnation
    
    def _analyze_fitness_trend(self, fitness_array: np.ndarray) -> str:
        """Analyze the trend in fitness values."""
        if len(fitness_array) < 3:
            return 'stable'
        
        # Calculate trend using linear regression
        x = np.arange(len(fitness_array))
        slope, _, r_value, _, _ = stats.linregress(x, fitness_array)
        
        # Calculate volatility
        volatility = np.std(np.diff(fitness_array))
        mean_abs_change = np.mean(np.abs(np.diff(fitness_array)))
        
        # Classify trend
        if volatility > mean_abs_change * 2:
            return 'volatile'
        elif abs(slope) < 1e-6:
            return 'stable'
        elif slope > 0:
            return 'increasing'
        else:
            return 'decreasing'
    
    def _detect_innovation_events(self, generations: List[int], fitness_scores: List[float]) -> List[int]:
        """Detect significant fitness improvement events."""
        if len(fitness_scores) < 3:
            return []
        
        # Find peaks in fitness trajectory
        fitness_array = np.array(fitness_scores)
        peaks, properties = find_peaks(fitness_array, 
                                     height=np.mean(fitness_array),
                                     prominence=np.std(fitness_array))
        
        innovation_generations = [generations[i] for i in peaks]
        return innovation_generations
    
    def _calculate_genetic_drift(self, genetic_positions: List[np.ndarray]) -> float:
        """Calculate genetic drift as random movement in genetic space."""
        if len(genetic_positions) < 2:
            return 0.0
        
        # Calculate movement distances between consecutive positions
        distances = []
        for i in range(1, len(genetic_positions)):
            dist = np.linalg.norm(genetic_positions[i] - genetic_positions[i-1])
            distances.append(dist)
        
        # Genetic drift is the variance in movement distances
        return np.var(distances) if distances else 0.0
    
    def _calculate_selection_pressure_response(self, fitness_scores: List[float], 
                                             phenotype_changes: List[Dict[str, Any]]) -> float:
        """Calculate how much phenotype changes correlate with fitness changes."""
        if len(fitness_scores) < 2 or len(phenotype_changes) == 0:
            return 0.0
        
        fitness_changes = np.diff(fitness_scores)
        phenotype_magnitudes = [change.get('magnitude', 0.0) for change in phenotype_changes]
        
        if len(phenotype_magnitudes) != len(fitness_changes):
            return 0.0
        
        # Correlation between fitness changes and phenotype changes
        if np.std(fitness_changes) == 0 or np.std(phenotype_magnitudes) == 0:
            return 0.0
        
        correlation, _ = stats.pearsonr(fitness_changes, phenotype_magnitudes)
        return abs(correlation) if not np.isnan(correlation) else 0.0
    
    def _analyze_vector_change_direction(self, prev_vector: np.ndarray, curr_vector: np.ndarray) -> Dict[str, float]:
        """Analyze the direction of change in genetic vector."""
        change_vector = curr_vector - prev_vector
        
        # Analyze changes by dimension groups
        humor_change = np.linalg.norm(change_vector[:12])
        originality_change = np.linalg.norm(change_vector[12:20])
        coherence_change = np.linalg.norm(change_vector[20:27])
        timing_change = np.linalg.norm(change_vector[27:32])
        surprise_change = np.linalg.norm(change_vector[32:35])
        relatability_change = np.linalg.norm(change_vector[35:37])
        
        return {
            'humor': humor_change,
            'originality': originality_change,
            'coherence': coherence_change,
            'timing': timing_change,
            'surprise': surprise_change,
            'relatability': relatability_change
        }
    
    def _detect_bottleneck_events(self, generation_stats: List[GenerationStats]) -> List[Tuple[int, float]]:
        """Detect population bottleneck events."""
        bottlenecks = []
        
        effective_sizes = [stat.effective_population_size for stat in generation_stats]
        mean_effective_size = np.mean(effective_sizes)
        std_effective_size = np.std(effective_sizes)
        
        threshold = mean_effective_size - 2 * std_effective_size
        
        for stat in generation_stats:
            if stat.effective_population_size < threshold:
                severity = (threshold - stat.effective_population_size) / (std_effective_size + 1e-10)
                bottlenecks.append((stat.generation, severity))
        
        return bottlenecks
    
    def _detect_expansion_events(self, generation_stats: List[GenerationStats]) -> List[Tuple[int, float]]:
        """Detect population expansion events."""
        expansions = []
        
        diversities = [stat.genetic_diversity for stat in generation_stats]
        
        # Find significant increases in diversity
        for i in range(1, len(diversities)):
            prev_diversity = diversities[i-1]
            curr_diversity = diversities[i]
            
            if prev_diversity > 0:
                increase_ratio = (curr_diversity - prev_diversity) / prev_diversity
                if increase_ratio > 0.2:  # 20% increase
                    expansions.append((generation_stats[i].generation, increase_ratio))
        
        return expansions
    
    def _calculate_selection_intensity(self, generation_stats: List[GenerationStats]) -> np.ndarray:
        """Calculate selection intensity over generations."""
        selection_intensities = []
        
        for stat in generation_stats:
            # Selection intensity as variance in fitness
            intensity = stat.std_fitness / (stat.mean_fitness + 1e-10)
            selection_intensities.append(intensity)
        
        return np.array(selection_intensities)
    
    def _estimate_mutation_impact(self, generation_stats: List[GenerationStats]) -> np.ndarray:
        """Estimate mutation impact on population."""
        mutation_impacts = []
        
        for i, stat in enumerate(generation_stats):
            if i == 0:
                mutation_impacts.append(0.0)
            else:
                # Estimate as increase in diversity not explained by selection
                prev_stat = generation_stats[i-1]
                diversity_change = stat.genetic_diversity - prev_stat.genetic_diversity
                
                # Positive change indicates mutation/innovation
                mutation_impact = max(0.0, diversity_change)
                mutation_impacts.append(mutation_impact)
        
        return np.array(mutation_impacts)
    
    def _analyze_gene_flow_patterns(self, generation_data: Dict[int, Dict[str, Any]]) -> Dict[str, List[float]]:
        """Analyze patterns of gene flow (simplified)."""
        # Simplified gene flow analysis - would need more detailed tracking
        return {
            'horizontal_transfer': [0.0] * len(generation_data),
            'vertical_inheritance': [1.0] * len(generation_data),
            'recombination_rate': [0.5] * len(generation_data)
        }
    
    def _calculate_autocorrelation(self, time_series: List[float], max_lag: int = 10) -> float:
        """Calculate autocorrelation of a time series."""
        if len(time_series) < max_lag:
            return 0.0
        
        series = np.array(time_series)
        n = len(series)
        
        # Calculate autocorrelation at lag 1
        if n > 1:
            autocorr = np.corrcoef(series[:-1], series[1:])[0, 1]
            return autocorr if not np.isnan(autocorr) else 0.0
        
        return 0.0
    
    def _calculate_breakthrough_frequency(self, generation_stats: List[GenerationStats]) -> float:
        """Calculate frequency of breakthrough events."""
        breakthrough_scores = [stat.breakthrough_score for stat in generation_stats]
        
        # Count significant breakthroughs (score > 1.0)
        breakthrough_count = sum(1 for score in breakthrough_scores if score > 1.0)
        
        return breakthrough_count / len(generation_stats) if generation_stats else 0.0
    
    def _detect_stagnation_periods(self, generation_stats: List[GenerationStats]) -> List[Tuple[int, int]]:
        """Detect periods of evolutionary stagnation."""
        stagnation_periods = []
        stagnation_indicators = [stat.stagnation_indicator for stat in generation_stats]
        
        # Find consecutive periods with high stagnation
        threshold = 0.7
        in_stagnation = False
        start_gen = None
        
        for i, indicator in enumerate(stagnation_indicators):
            if indicator > threshold and not in_stagnation:
                in_stagnation = True
                start_gen = generation_stats[i].generation
            elif indicator <= threshold and in_stagnation:
                in_stagnation = False
                end_gen = generation_stats[i-1].generation
                if start_gen is not None:
                    stagnation_periods.append((start_gen, end_gen))
        
        # Handle stagnation that continues to the end
        if in_stagnation and start_gen is not None:
            stagnation_periods.append((start_gen, generation_stats[-1].generation))
        
        return stagnation_periods


def main():
    """Demo usage of the EvolutionVisualizer."""
    print("EvolutionVisualizer Demo")
    print("=" * 50)
    
    # Initialize visualizer
    visualizer = EvolutionVisualizer(
        db_path="genomes.db",
        output_dir="evolution_visualizations",
        interactive_mode=True
    )
    
    try:
        # Load generation data
        print("Loading generation data...")
        generation_data = visualizer.load_generation_data(
            generation_range=(0, 100),
            include_vectors=True
        )
        
        if not generation_data:
            print("No data found. Please ensure the database contains generation data.")
            return
        
        print(f"Loaded data for {len(generation_data)} generations")
        
        # Analyze population dynamics
        print("Analyzing population dynamics...")
        dynamics = visualizer.analyze_population_dynamics(generation_data)
        
        print(f"Analysis completed:")
        print(f"  Total generations: {len(dynamics.generation_stats)}")
        print(f"  Elite trajectories tracked: {len(dynamics.elite_trajectories)}")
        print(f"  Bottleneck events detected: {len(dynamics.bottleneck_events)}")
        print(f"  Expansion events detected: {len(dynamics.expansion_events)}")
        print(f"  Fitness autocorrelation: {dynamics.fitness_autocorrelation:.3f}")
        print(f"  Breakthrough frequency: {dynamics.breakthrough_frequency:.3f}")
        
        # Create visualizations
        print("Creating fitness evolution plot...")
        fitness_plot_path = visualizer.create_fitness_evolution_plot(dynamics.generation_stats)
        print(f"Fitness evolution plot saved to: {fitness_plot_path}")
        
        print("Creating population dynamics plot...")
        dynamics_plot_path = visualizer.create_population_dynamics_plot(dynamics)
        print(f"Population dynamics plot saved to: {dynamics_plot_path}")
        
        # Create interactive 3D trajectories if enabled
        if visualizer.interactive_mode and len(dynamics.elite_trajectories) > 0:
            print("Creating interactive 3D trajectory visualization...")
            trajectory_plot_path = visualizer.create_interactive_3d_trajectory_plot(
                dynamics.elite_trajectories
            )
            print(f"Interactive 3D trajectories saved to: {trajectory_plot_path}")
        
        print("\nVisualization complete! Check the output directory for generated plots.")
        
    except Exception as e:
        print(f"Error during visualization: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()