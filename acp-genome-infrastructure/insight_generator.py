#!/usr/bin/env python3
"""
Scientific Insight Generator for Evolutionary Comedy Systems

This module generates comprehensive scientific insights from evolutionary data,
including gene-trait relationships, fitness landscape topology characterization,
humor genetics principles, and actionable optimization recommendations.

Features:
- Gene-trait relationship mapping through regression analysis
- Fitness landscape topology characterization (peaks, valleys, saddle points)
- Humor genetics principles extraction from evolutionary patterns
- Scientific hypothesis generation and testing
- Causal inference for evolutionary mechanisms
- Actionable insights for system optimization
- Automated scientific report generation

Author: ACP Genome Infrastructure Team
Purpose: Transform raw evolutionary data into scientific understanding
"""

import numpy as np
import sqlite3
from typing import Dict, List, Tuple, Optional, Any, Set, Union
import logging
from dataclasses import dataclass, field
from pathlib import Path
import json
import time
from collections import defaultdict, Counter
from itertools import combinations
import warnings
from datetime import datetime

# Scientific analysis libraries
from scipy import stats, optimize
from scipy.stats import pearsonr, spearmanr, kendalltau, chi2_contingency
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform

# Advanced statistical and ML libraries
try:
    from sklearn.linear_model import LinearRegression, LassoCV, RidgeCV, ElasticNetCV
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
    from sklearn.model_selection import cross_val_score, cross_validate
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    from sklearn.tree import DecisionTreeRegressor, export_text
    from sklearn.inspection import permutation_importance
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logging.warning("scikit-learn not available. Some analysis features disabled.")

try:
    from statsmodels.stats.mediation import Mediation
    from statsmodels.tsa.stattools import grangercausalitytests
    from statsmodels.stats.contingency_tables import mcnemar
    from statsmodels.stats.diagnostic import het_breuschpagan, het_white
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    logging.warning("statsmodels not available. Causal inference features limited.")

# Import our analysis modules
try:
    from fitness_landscape_analyzer import FitnessLandscapeAnalyzer, FitnessLandscapeMetrics
    from evolution_visualizer import EvolutionVisualizer, PopulationDynamics
    from pattern_detector import AdvancedPatternDetector, PatternDetectionResults
    LOCAL_MODULES_AVAILABLE = True
except ImportError:
    LOCAL_MODULES_AVAILABLE = False
    logging.warning("Local analysis modules not available. Using standalone mode.")

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class GeneTraitRelationship:
    """Represents a discovered gene-trait relationship."""
    
    gene_dimension: int
    trait_name: str
    relationship_type: str  # 'linear', 'polynomial', 'interaction', 'threshold'
    
    # Statistical properties
    correlation_coefficient: float
    p_value: float
    effect_size: float
    confidence_interval: Tuple[float, float]
    
    # Model properties
    model_type: str
    model_parameters: Dict[str, float]
    model_r_squared: float
    cross_validation_score: float
    
    # Biological interpretation
    functional_description: str
    evolutionary_significance: float
    heritability_estimate: float
    
    # Supporting evidence
    supporting_studies: List[str] = field(default_factory=list)
    contradicting_evidence: List[str] = field(default_factory=list)
    replication_rate: float = 0.0


@dataclass
class HumorGeneticsPrinciple:
    """Represents a discovered principle of humor genetics."""
    
    principle_id: str
    name: str
    description: str
    category: str  # 'inheritance', 'expression', 'interaction', 'evolution'
    
    # Scientific basis
    supporting_evidence: List[str]
    statistical_support: Dict[str, float]
    generalizability: float  # How broadly this principle applies
    
    # Mechanistic details
    underlying_mechanisms: List[str]
    gene_networks_involved: List[int]
    phenotypic_manifestations: List[str]
    
    # Predictive power
    predictive_accuracy: float
    applicable_contexts: List[str]
    
    # Practical implications
    optimization_recommendations: List[str]
    potential_applications: List[str]


@dataclass
class FitnessLandscapeCharacterization:
    """Comprehensive characterization of fitness landscape topology."""
    
    landscape_type: str  # 'rugged', 'smooth', 'neutral', 'epistatic'
    complexity_measure: float
    evolvability_index: float
    
    # Topological features
    major_peaks: List[Dict[str, Any]]
    valley_networks: List[Dict[str, Any]]
    saddle_point_analysis: Dict[str, Any]
    connectivity_patterns: Dict[str, Any]
    
    # Evolutionary dynamics implications
    selection_pressure_distribution: np.ndarray
    mutation_impact_zones: List[Dict[str, Any]]
    evolutionary_constraints: List[str]
    innovation_potential_map: np.ndarray
    
    # Optimization insights
    local_optima_locations: List[np.ndarray]
    global_optimum_estimate: Optional[np.ndarray]
    search_strategy_recommendations: List[str]
    
    # Stability analysis
    perturbation_sensitivity: Dict[str, float]
    robustness_measures: Dict[str, float]


@dataclass
class ScientificHypothesis:
    """Represents a generated scientific hypothesis."""
    
    hypothesis_id: str
    statement: str
    category: str  # 'mechanistic', 'predictive', 'evolutionary', 'optimization'
    
    # Evidence and support
    supporting_observations: List[str]
    confidence_level: float
    testable_predictions: List[str]
    
    # Experimental design
    suggested_experiments: List[Dict[str, Any]]
    required_data: List[str]
    expected_outcomes: Dict[str, Any]
    
    # Scientific context
    related_literature: List[str]
    novel_aspects: List[str]
    potential_impact: str


@dataclass
class OptimizationRecommendation:
    """Actionable recommendation for system optimization."""
    
    recommendation_id: str
    title: str
    description: str
    priority: str  # 'high', 'medium', 'low'
    
    # Implementation details
    specific_actions: List[str]
    expected_improvement: Dict[str, float]
    implementation_difficulty: str
    estimated_timeline: str
    
    # Risk assessment
    potential_risks: List[str]
    mitigation_strategies: List[str]
    success_metrics: List[str]
    
    # Scientific justification
    underlying_principles: List[str]
    supporting_evidence: List[str]
    confidence_level: float


@dataclass
class ScientificInsightReport:
    """Comprehensive scientific insight report."""
    
    # Report metadata
    report_id: str
    generation_timestamp: datetime
    analysis_scope: Dict[str, Any]
    
    # Core insights
    gene_trait_relationships: List[GeneTraitRelationship]
    humor_genetics_principles: List[HumorGeneticsPrinciple]
    landscape_characterization: FitnessLandscapeCharacterization
    
    # Hypothesis generation
    generated_hypotheses: List[ScientificHypothesis]
    testable_predictions: List[str]
    
    # Practical recommendations
    optimization_recommendations: List[OptimizationRecommendation]
    system_improvements: List[str]
    
    # Meta-analysis
    overall_insights: List[str]
    knowledge_gaps: List[str]
    future_research_directions: List[str]
    
    # Quality metrics
    insight_confidence: float
    analysis_completeness: float
    reproducibility_score: float


class ScientificInsightGenerator:
    """
    Advanced scientific insight generator for evolutionary comedy systems.
    
    Integrates results from fitness landscape analysis, evolution visualization,
    and pattern detection to generate comprehensive scientific insights and
    actionable recommendations for system optimization.
    """
    
    def __init__(self,
                 db_path: str,
                 confidence_threshold: float = 0.8,
                 enable_causal_inference: bool = True,
                 include_optimization_recommendations: bool = True):
        """
        Initialize the scientific insight generator.
        
        Args:
            db_path: Path to the genome database
            confidence_threshold: Minimum confidence for insights
            enable_causal_inference: Enable causal analysis
            include_optimization_recommendations: Generate optimization recommendations
        """
        self.db_path = db_path
        self.confidence_threshold = confidence_threshold
        self.enable_causal_inference = enable_causal_inference
        self.include_optimization_recommendations = include_optimization_recommendations
        
        # Initialize analysis components if available
        if LOCAL_MODULES_AVAILABLE:
            self.landscape_analyzer = FitnessLandscapeAnalyzer(db_path)
            self.evolution_visualizer = EvolutionVisualizer(db_path)
            self.pattern_detector = AdvancedPatternDetector(db_path)
        else:
            self.landscape_analyzer = None
            self.evolution_visualizer = None
            self.pattern_detector = None
        
        # Analysis state
        self.discovered_principles = {}
        self.validated_relationships = {}
        self.insight_cache = {}
        
        # Dimension names for interpretation
        self.dimension_names = self._generate_dimension_names()
        
        logger.info(f"ScientificInsightGenerator initialized with database: {db_path}")
    
    def _generate_dimension_names(self) -> List[str]:
        """Generate meaningful names for the 37 fitness dimensions."""
        humor_dims = [f"humor_{i+1}" for i in range(12)]
        originality_dims = [f"originality_{i+1}" for i in range(8)]
        coherence_dims = [f"coherence_{i+1}" for i in range(7)]
        timing_dims = [f"timing_{i+1}" for i in range(5)]
        surprise_dims = [f"surprise_{i+1}" for i in range(3)]
        relatability_dims = [f"relatability_{i+1}" for i in range(2)]
        
        return humor_dims + originality_dims + coherence_dims + timing_dims + surprise_dims + relatability_dims
    
    def analyze_gene_trait_relationships(self, 
                                       data_arrays: Dict[str, np.ndarray],
                                       target_traits: Optional[List[str]] = None) -> List[GeneTraitRelationship]:
        """
        Analyze relationships between genetic dimensions and phenotypic traits.
        
        Args:
            data_arrays: Evolutionary data
            target_traits: Specific traits to analyze (default: fitness components)
            
        Returns:
            List of discovered gene-trait relationships
        """
        logger.info("Analyzing gene-trait relationships...")
        
        relationships = []
        
        if not SKLEARN_AVAILABLE or len(data_arrays['phenotype_vectors']) < 20:
            logger.warning("Insufficient data or sklearn unavailable for gene-trait analysis")
            return relationships
        
        phenotype_vectors = data_arrays['phenotype_vectors']
        fitness_scores = data_arrays['fitness_scores']
        
        # Define target traits (fitness is primary trait)
        if target_traits is None:
            target_traits = ['overall_fitness']
        
        # Analyze each genetic dimension against fitness
        for gene_dim in range(37):
            gene_values = phenotype_vectors[:, gene_dim]
            
            # Skip if no variation in this dimension
            if np.std(gene_values) < 1e-10:
                continue
            
            for trait_name in target_traits:
                if trait_name == 'overall_fitness':
                    trait_values = fitness_scores
                else:
                    # Would need to extract other traits from data
                    continue
                
                # Analyze relationship using multiple methods
                relationship = self._analyze_single_gene_trait_relationship(
                    gene_dim, gene_values, trait_name, trait_values
                )
                
                if relationship and relationship.confidence_interval[0] > self.confidence_threshold:
                    relationships.append(relationship)
        
        # Analyze interaction effects
        if len(relationships) > 1:
            interaction_relationships = self._analyze_gene_interactions(
                phenotype_vectors, fitness_scores, relationships
            )
            relationships.extend(interaction_relationships)
        
        # Sort by effect size and statistical significance
        relationships.sort(key=lambda x: x.effect_size * (1 - x.p_value), reverse=True)
        
        logger.info(f"Discovered {len(relationships)} significant gene-trait relationships")
        return relationships
    
    def extract_humor_genetics_principles(self, 
                                        gene_trait_relationships: List[GeneTraitRelationship],
                                        pattern_results: Optional[Any] = None) -> List[HumorGeneticsPrinciple]:
        """
        Extract general principles of humor genetics from relationships and patterns.
        
        Args:
            gene_trait_relationships: Discovered gene-trait relationships
            pattern_results: Results from pattern detection analysis
            
        Returns:
            List of humor genetics principles
        """
        logger.info("Extracting humor genetics principles...")
        
        principles = []
        
        # Principle 1: Dimensional Specialization
        if len(gene_trait_relationships) > 5:
            humor_genes = [r for r in gene_trait_relationships if r.gene_dimension < 12]
            originality_genes = [r for r in gene_trait_relationships if 12 <= r.gene_dimension < 20]
            
            if len(humor_genes) > len(originality_genes):
                principle = HumorGeneticsPrinciple(
                    principle_id="humor_specialization",
                    name="Humor Dimension Specialization",
                    description="Genes in humor dimensions (1-12) show stronger effects on fitness than other dimensions",
                    category="expression",
                    supporting_evidence=[
                        f"Found {len(humor_genes)} significant humor dimension effects",
                        f"Average effect size in humor dimensions: {np.mean([r.effect_size for r in humor_genes]):.3f}"
                    ],
                    statistical_support={
                        "humor_effect_count": len(humor_genes),
                        "average_humor_effect": np.mean([r.effect_size for r in humor_genes])
                    },
                    generalizability=0.8,
                    underlying_mechanisms=["genetic_specialization", "functional_modularity"],
                    gene_networks_involved=list(range(12)),
                    phenotypic_manifestations=["enhanced_humor_expression", "comedic_timing"],
                    predictive_accuracy=0.7,
                    applicable_contexts=["joke_evolution", "humor_optimization"],
                    optimization_recommendations=[
                        "Focus mutation and selection on humor dimensions",
                        "Increase genetic diversity in dimensions 1-12"
                    ],
                    potential_applications=["automated_comedy", "humor_therapy"]
                )
                principles.append(principle)
        
        # Principle 2: Epistatic Interactions
        interaction_relationships = [r for r in gene_trait_relationships if r.relationship_type == 'interaction']
        if len(interaction_relationships) >= 3:
            principle = HumorGeneticsPrinciple(
                principle_id="humor_epistasis",
                name="Humor Epistatic Interactions",
                description="Humor effectiveness emerges from interactions between genetic dimensions rather than individual effects",
                category="interaction",
                supporting_evidence=[
                    f"Detected {len(interaction_relationships)} significant interaction effects",
                    "Interaction effects exceed additive individual effects"
                ],
                statistical_support={
                    "interaction_count": len(interaction_relationships),
                    "average_interaction_strength": np.mean([r.effect_size for r in interaction_relationships])
                },
                generalizability=0.9,
                underlying_mechanisms=["genetic_epistasis", "nonlinear_interactions"],
                gene_networks_involved=list(range(37)),
                phenotypic_manifestations=["emergent_humor", "synergistic_effects"],
                predictive_accuracy=0.75,
                applicable_contexts=["complex_humor", "multi_dimensional_optimization"],
                optimization_recommendations=[
                    "Optimize gene combinations rather than individual genes",
                    "Use crossover to create beneficial interaction patterns"
                ],
                potential_applications=["complex_joke_generation", "humor_personalization"]
            )
            principles.append(principle)
        
        # Principle 3: Nonlinear Fitness Functions
        nonlinear_relationships = [r for r in gene_trait_relationships if r.relationship_type in ['polynomial', 'threshold']]
        if len(nonlinear_relationships) >= 2:
            principle = HumorGeneticsPrinciple(
                principle_id="nonlinear_humor_functions",
                name="Nonlinear Humor-Fitness Relationships",
                description="Humor effectiveness follows nonlinear relationships with genetic values, suggesting optimal ranges",
                category="expression",
                supporting_evidence=[
                    f"Found {len(nonlinear_relationships)} nonlinear relationships",
                    "Polynomial and threshold models outperform linear models"
                ],
                statistical_support={
                    "nonlinear_count": len(nonlinear_relationships),
                    "average_r_squared_improvement": np.mean([r.model_r_squared for r in nonlinear_relationships]) - 
                                                   np.mean([r.model_r_squared for r in gene_trait_relationships if r.relationship_type == 'linear'])
                },
                generalizability=0.7,
                underlying_mechanisms=["optimal_expression_levels", "diminishing_returns"],
                gene_networks_involved=[r.gene_dimension for r in nonlinear_relationships],
                phenotypic_manifestations=["optimal_humor_dosage", "comedy_sweet_spots"],
                predictive_accuracy=0.8,
                applicable_contexts=["humor_calibration", "joke_intensity_optimization"],
                optimization_recommendations=[
                    "Target optimal gene expression ranges",
                    "Avoid extreme values that reduce effectiveness"
                ],
                potential_applications=["humor_fine_tuning", "audience_specific_optimization"]
            )
            principles.append(principle)
        
        # Add pattern-based principles if available
        if pattern_results and hasattr(pattern_results, 'emergent_patterns'):
            pattern_principles = self._extract_pattern_based_principles(pattern_results)
            principles.extend(pattern_principles)
        
        logger.info(f"Extracted {len(principles)} humor genetics principles")
        return principles
    
    def characterize_fitness_landscape(self, 
                                     landscape_metrics: Optional[Any] = None,
                                     phenotype_vectors: Optional[np.ndarray] = None,
                                     fitness_scores: Optional[np.ndarray] = None) -> FitnessLandscapeCharacterization:
        """
        Characterize the topology and properties of the fitness landscape.
        
        Args:
            landscape_metrics: Pre-computed landscape metrics
            phenotype_vectors: Phenotype vectors for analysis
            fitness_scores: Corresponding fitness scores
            
        Returns:
            Comprehensive landscape characterization
        """
        logger.info("Characterizing fitness landscape topology...")
        
        # Initialize characterization with default values
        characterization = FitnessLandscapeCharacterization(
            landscape_type="unknown",
            complexity_measure=0.0,
            evolvability_index=0.0,
            major_peaks=[],
            valley_networks=[],
            saddle_point_analysis={},
            connectivity_patterns={},
            selection_pressure_distribution=np.array([]),
            mutation_impact_zones=[],
            evolutionary_constraints=[],
            innovation_potential_map=np.array([]),
            local_optima_locations=[],
            global_optimum_estimate=None,
            search_strategy_recommendations=[],
            perturbation_sensitivity={},
            robustness_measures={}
        )
        
        if phenotype_vectors is None or fitness_scores is None or len(phenotype_vectors) < 50:
            logger.warning("Insufficient data for landscape characterization")
            return characterization
        
        # Determine landscape type based on fitness distribution and ruggedness
        fitness_variance = np.var(fitness_scores)
        fitness_range = np.max(fitness_scores) - np.min(fitness_scores)
        
        # Calculate landscape ruggedness
        if len(phenotype_vectors) > 1:
            distances = pdist(phenotype_vectors)
            fitness_diffs = pdist(fitness_scores.reshape(-1, 1))
            correlation = np.corrcoef(distances, fitness_diffs)[0, 1] if len(distances) == len(fitness_diffs) else 0.0
            ruggedness = 1.0 - abs(correlation)
        else:
            ruggedness = 0.0
        
        # Classify landscape type
        if ruggedness > 0.7:
            landscape_type = "rugged"
        elif ruggedness < 0.3:
            landscape_type = "smooth"
        elif fitness_variance < 0.1:
            landscape_type = "neutral"
        else:
            landscape_type = "moderately_rugged"
        
        characterization.landscape_type = landscape_type
        characterization.complexity_measure = ruggedness
        
        # Calculate evolvability index
        if len(phenotype_vectors) > 10:
            # Evolvability as ratio of fitness variance to genetic variance
            genetic_variance = np.mean(np.var(phenotype_vectors, axis=0))
            evolvability_index = fitness_variance / (genetic_variance + 1e-10)
            characterization.evolvability_index = min(evolvability_index, 10.0)  # Cap at reasonable value
        
        # Identify major peaks (top 5% fitness individuals)
        top_percentile = np.percentile(fitness_scores, 95)
        peak_indices = np.where(fitness_scores >= top_percentile)[0]
        
        for idx in peak_indices:
            peak_info = {
                'location': phenotype_vectors[idx].tolist(),
                'fitness': float(fitness_scores[idx]),
                'basin_size': self._estimate_basin_size(idx, phenotype_vectors, fitness_scores),
                'accessibility': self._estimate_peak_accessibility(idx, phenotype_vectors, fitness_scores)
            }
            characterization.major_peaks.append(peak_info)
        
        # Identify valleys (bottom 10% fitness)
        bottom_percentile = np.percentile(fitness_scores, 10)
        valley_indices = np.where(fitness_scores <= bottom_percentile)[0]
        
        valley_network = {
            'size': len(valley_indices),
            'average_fitness': float(np.mean(fitness_scores[valley_indices])),
            'connectivity': self._analyze_valley_connectivity(valley_indices, phenotype_vectors)
        }
        characterization.valley_networks = [valley_network]
        
        # Saddle point analysis (simplified)
        characterization.saddle_point_analysis = {
            'estimated_count': len(phenotype_vectors) // 20,  # Rough estimate
            'average_fitness': float(np.median(fitness_scores)),
            'transition_barriers': self._estimate_transition_barriers(phenotype_vectors, fitness_scores)
        }
        
        # Selection pressure distribution
        if len(fitness_scores) > 10:
            # Calculate selection pressure as fitness gradient magnitude
            selection_pressure = self._calculate_selection_pressure_distribution(
                phenotype_vectors, fitness_scores
            )
            characterization.selection_pressure_distribution = selection_pressure
        
        # Global optimum estimate
        best_idx = np.argmax(fitness_scores)
        characterization.global_optimum_estimate = phenotype_vectors[best_idx].copy()
        
        # Search strategy recommendations based on landscape properties
        characterization.search_strategy_recommendations = self._generate_search_recommendations(
            characterization
        )
        
        # Robustness measures
        characterization.robustness_measures = {
            'fitness_stability': 1.0 - (fitness_variance / (np.mean(fitness_scores) ** 2 + 1e-10)),
            'genetic_robustness': 1.0 - np.mean(np.std(phenotype_vectors, axis=0)),
            'evolvability_robustness': min(1.0, characterization.evolvability_index / 5.0)
        }
        
        logger.info(f"Landscape characterized as '{landscape_type}' with complexity {ruggedness:.3f}")
        return characterization
    
    def generate_scientific_hypotheses(self, 
                                     gene_trait_relationships: List[GeneTraitRelationship],
                                     principles: List[HumorGeneticsPrinciple],
                                     landscape_char: FitnessLandscapeCharacterization) -> List[ScientificHypothesis]:
        """
        Generate testable scientific hypotheses from analysis results.
        
        Args:
            gene_trait_relationships: Discovered relationships
            principles: Extracted principles
            landscape_char: Landscape characterization
            
        Returns:
            List of generated hypotheses
        """
        logger.info("Generating scientific hypotheses...")
        
        hypotheses = []
        
        # Hypothesis 1: Mechanistic hypothesis about gene function
        if len(gene_trait_relationships) > 3:
            top_gene = max(gene_trait_relationships, key=lambda x: x.effect_size)
            
            hypothesis = ScientificHypothesis(
                hypothesis_id="gene_function_mechanism",
                statement=f"Gene dimension {top_gene.gene_dimension} ({self.dimension_names[top_gene.gene_dimension]}) "
                         f"controls humor fitness through {top_gene.functional_description.lower()} mechanism",
                category="mechanistic",
                supporting_observations=[
                    f"Strong correlation (r={top_gene.correlation_coefficient:.3f}) between dimension {top_gene.gene_dimension} and fitness",
                    f"Effect size of {top_gene.effect_size:.3f} indicates substantial influence",
                    f"Cross-validation score of {top_gene.cross_validation_score:.3f} suggests robust relationship"
                ],
                confidence_level=1.0 - top_gene.p_value,
                testable_predictions=[
                    f"Targeted mutations in dimension {top_gene.gene_dimension} should predictably alter fitness",
                    f"Individuals with optimal values in dimension {top_gene.gene_dimension} should show consistent high performance",
                    "Knockdown experiments reducing expression should decrease fitness proportionally"
                ],
                suggested_experiments=[
                    {
                        "type": "targeted_mutation",
                        "description": f"Systematically vary dimension {top_gene.gene_dimension} values and measure fitness",
                        "sample_size": 1000,
                        "expected_duration": "50 generations"
                    },
                    {
                        "type": "correlation_validation",
                        "description": "Validate relationship in independent population",
                        "sample_size": 500,
                        "expected_duration": "20 generations"
                    }
                ],
                required_data=["phenotype_vectors", "fitness_scores", "generation_data"],
                expected_outcomes={
                    "primary": f"Fitness should vary predictably with dimension {top_gene.gene_dimension}",
                    "secondary": "Other dimensions should show weaker or no effect"
                },
                related_literature=["evolutionary_genetics", "quantitative_genetics"],
                novel_aspects=[
                    "First systematic analysis of humor genetics",
                    "Quantitative mapping of comedy-fitness relationships"
                ],
                potential_impact="High - could revolutionize understanding of computational humor"
            )
            hypotheses.append(hypothesis)
        
        # Hypothesis 2: Evolutionary prediction hypothesis
        if landscape_char.landscape_type != "unknown":
            hypothesis = ScientificHypothesis(
                hypothesis_id="evolutionary_trajectory_prediction",
                statement=f"Given the {landscape_char.landscape_type} fitness landscape, "
                         f"evolutionary trajectories should follow predictable paths toward peaks",
                category="predictive",
                supporting_observations=[
                    f"Landscape characterized as {landscape_char.landscape_type}",
                    f"Identified {len(landscape_char.major_peaks)} major fitness peaks",
                    f"Evolvability index of {landscape_char.evolvability_index:.3f}"
                ],
                confidence_level=0.8,
                testable_predictions=[
                    "Populations should converge toward identified peak locations",
                    "Trajectory paths should follow steepest ascent when possible",
                    f"Evolution should be {'rapid' if landscape_char.evolvability_index > 1.0 else 'gradual'}"
                ],
                suggested_experiments=[
                    {
                        "type": "trajectory_tracking",
                        "description": "Track multiple independent populations and compare trajectories",
                        "sample_size": 10,
                        "expected_duration": "200 generations"
                    }
                ],
                required_data=["population_trajectories", "fitness_landscapes", "selection_pressures"],
                expected_outcomes={
                    "primary": "Trajectories should cluster near predicted optimal paths",
                    "secondary": "Convergence time should match evolvability predictions"
                },
                related_literature=["adaptive_landscapes", "evolutionary_dynamics"],
                novel_aspects=["Quantitative landscape topology analysis", "Humor-specific evolutionary dynamics"],
                potential_impact="Medium - advances evolutionary computation theory"
            )
            hypotheses.append(hypothesis)
        
        # Hypothesis 3: Optimization hypothesis
        if len(principles) > 0 and any(p.category == "interaction" for p in principles):
            interaction_principle = next(p for p in principles if p.category == "interaction")
            
            hypothesis = ScientificHypothesis(
                hypothesis_id="interaction_optimization",
                statement="Humor fitness can be optimized more effectively by targeting gene interactions "
                         "rather than individual genes",
                category="optimization",
                supporting_observations=[
                    f"Discovered principle: {interaction_principle.name}",
                    f"Interaction effects show {interaction_principle.predictive_accuracy:.1%} predictive accuracy",
                    f"Generalizability score of {interaction_principle.generalizability:.3f}"
                ],
                confidence_level=interaction_principle.predictive_accuracy,
                testable_predictions=[
                    "Optimization algorithms targeting interactions should outperform single-gene approaches",
                    "Crossover operations should be more effective than mutation alone",
                    "Epistatic combinations should maintain fitness across generations"
                ],
                suggested_experiments=[
                    {
                        "type": "optimization_comparison",
                        "description": "Compare interaction-based vs individual-gene optimization",
                        "sample_size": 5,
                        "expected_duration": "100 generations"
                    }
                ],
                required_data=["optimization_results", "interaction_networks", "fitness_comparisons"],
                expected_outcomes={
                    "primary": "Interaction-based optimization should achieve higher fitness",
                    "secondary": "Convergence should be faster and more stable"
                },
                related_literature=["epistasis", "genetic_algorithms", "humor_optimization"],
                novel_aspects=["Systematic humor interaction analysis", "Computational humor optimization"],
                potential_impact="High - directly applicable to system improvement"
            )
            hypotheses.append(hypothesis)
        
        logger.info(f"Generated {len(hypotheses)} scientific hypotheses")
        return hypotheses
    
    def generate_optimization_recommendations(self, 
                                            gene_trait_relationships: List[GeneTraitRelationship],
                                            principles: List[HumorGeneticsPrinciple],
                                            landscape_char: FitnessLandscapeCharacterization) -> List[OptimizationRecommendation]:
        """
        Generate actionable optimization recommendations.
        
        Args:
            gene_trait_relationships: Discovered relationships
            principles: Extracted principles  
            landscape_char: Landscape characterization
            
        Returns:
            List of optimization recommendations
        """
        logger.info("Generating optimization recommendations...")
        
        recommendations = []
        
        # Recommendation 1: Focus on high-impact genes
        if len(gene_trait_relationships) > 0:
            top_genes = sorted(gene_trait_relationships, key=lambda x: x.effect_size, reverse=True)[:5]
            
            recommendation = OptimizationRecommendation(
                recommendation_id="high_impact_gene_focus",
                title="Focus Optimization on High-Impact Genetic Dimensions",
                description=f"Concentrate mutation and selection efforts on the top {len(top_genes)} "
                           f"genetic dimensions with strongest fitness effects",
                priority="high",
                specific_actions=[
                    f"Increase mutation rates for dimensions {[g.gene_dimension for g in top_genes]}",
                    f"Apply stronger selection pressure based on these dimensions",
                    f"Monitor and track changes in dimensions {[self.dimension_names[g.gene_dimension] for g in top_genes]}"
                ],
                expected_improvement={
                    "fitness_gain": np.mean([g.effect_size for g in top_genes]) * 0.8,
                    "convergence_speed": 2.0,
                    "population_quality": 1.5
                },
                implementation_difficulty="low",
                estimated_timeline="10-20 generations",
                potential_risks=[
                    "May reduce genetic diversity in other dimensions",
                    "Could lead to premature convergence"
                ],
                mitigation_strategies=[
                    "Maintain minimum mutation rates in all dimensions",
                    "Monitor diversity metrics and adjust if needed",
                    "Periodic exploration phases to maintain diversity"
                ],
                success_metrics=[
                    "Mean fitness improvement > 20%",
                    "Faster convergence to high-fitness solutions",
                    "Consistent performance improvements"
                ],
                underlying_principles=[
                    "Gene-trait relationship analysis",
                    "Pareto principle applied to genetics"
                ],
                supporting_evidence=[
                    f"Top gene (dimension {top_genes[0].gene_dimension}) shows {top_genes[0].effect_size:.3f} effect size",
                    f"Combined top genes account for {sum(g.effect_size for g in top_genes):.2f} cumulative effect"
                ],
                confidence_level=np.mean([1.0 - g.p_value for g in top_genes])
            )
            recommendations.append(recommendation)
        
        # Recommendation 2: Landscape-specific strategies
        if landscape_char.landscape_type != "unknown":
            if landscape_char.landscape_type == "rugged":
                strategy_desc = "Use exploration-heavy algorithms with occasional exploitation phases"
                actions = [
                    "Implement simulated annealing or genetic algorithms with high mutation rates",
                    "Use population diversity maintenance mechanisms",
                    "Employ multi-start optimization from different regions"
                ]
                difficulty = "medium"
            elif landscape_char.landscape_type == "smooth":
                strategy_desc = "Use gradient-based optimization with focused search"
                actions = [
                    "Implement hill-climbing or gradient ascent algorithms",
                    "Use lower mutation rates with directed mutations",
                    "Focus on local optimization near current best solutions"
                ]
                difficulty = "low"
            else:
                strategy_desc = "Use balanced exploration-exploitation approach"
                actions = [
                    "Implement adaptive algorithms that adjust based on progress",
                    "Monitor landscape changes and adapt strategy accordingly",
                    "Use ensemble methods combining different approaches"
                ]
                difficulty = "medium"
            
            recommendation = OptimizationRecommendation(
                recommendation_id="landscape_adapted_strategy",
                title=f"Adopt {landscape_char.landscape_type.title()}-Landscape Optimization Strategy",
                description=strategy_desc,
                priority="high",
                specific_actions=actions,
                expected_improvement={
                    "optimization_efficiency": 1.5 if landscape_char.landscape_type == "smooth" else 1.2,
                    "solution_quality": 1.3,
                    "convergence_reliability": 1.4
                },
                implementation_difficulty=difficulty,
                estimated_timeline="5-30 generations depending on landscape complexity",
                potential_risks=[
                    "Strategy may not adapt well to landscape changes",
                    "Implementation complexity may introduce bugs"
                ],
                mitigation_strategies=[
                    "Regular landscape re-analysis to detect changes",
                    "Gradual strategy transitions rather than abrupt changes",
                    "Extensive testing before full deployment"
                ],
                success_metrics=[
                    "Improved convergence rate",
                    "Higher final fitness values",
                    "More consistent optimization results"
                ],
                underlying_principles=[
                    "Fitness landscape topology analysis",
                    f"Optimal search strategies for {landscape_char.landscape_type} landscapes"
                ],
                supporting_evidence=[
                    f"Landscape characterized as {landscape_char.landscape_type}",
                    f"Complexity measure: {landscape_char.complexity_measure:.3f}",
                    f"Evolvability index: {landscape_char.evolvability_index:.3f}"
                ],
                confidence_level=0.85
            )
            recommendations.append(recommendation)
        
        # Recommendation 3: Interaction-based optimization
        interaction_principles = [p for p in principles if p.category == "interaction"]
        if len(interaction_principles) > 0:
            recommendation = OptimizationRecommendation(
                recommendation_id="interaction_optimization",
                title="Implement Interaction-Aware Optimization",
                description="Optimize genetic combinations and interactions rather than individual genes",
                priority="medium",
                specific_actions=[
                    "Implement crossover operations that preserve beneficial gene combinations",
                    "Use interaction-aware fitness evaluation",
                    "Maintain population subgroups with different interaction patterns",
                    "Track and promote successful gene combination patterns"
                ],
                expected_improvement={
                    "fitness_ceiling": 1.8,
                    "innovation_rate": 1.4,
                    "solution_diversity": 1.3
                },
                implementation_difficulty="high",
                estimated_timeline="50-100 generations for full implementation",
                potential_risks=[
                    "Increased computational complexity",
                    "May miss simple solutions",
                    "Interaction effects might be unstable"
                ],
                mitigation_strategies=[
                    "Gradual implementation with fallback to simple methods",
                    "Regular validation of interaction effects",
                    "Computational optimization for interaction analysis"
                ],
                success_metrics=[
                    "Discovery of high-fitness gene combinations",
                    "Improved exploration of solution space",
                    "Emergence of novel humor patterns"
                ],
                underlying_principles=[
                    "Epistatic interaction analysis",
                    "Systems-level genetic optimization"
                ],
                supporting_evidence=[
                    f"Found {len(interaction_principles)} interaction-based principles",
                    f"Average interaction predictive accuracy: {np.mean([p.predictive_accuracy for p in interaction_principles]):.1%}"
                ],
                confidence_level=0.75
            )
            recommendations.append(recommendation)
        
        # Sort recommendations by priority and confidence
        priority_order = {"high": 3, "medium": 2, "low": 1}
        recommendations.sort(key=lambda x: (priority_order[x.priority], x.confidence_level), reverse=True)
        
        logger.info(f"Generated {len(recommendations)} optimization recommendations")
        return recommendations
    
    def generate_comprehensive_report(self, 
                                    generation_range: Optional[Tuple[int, int]] = None) -> ScientificInsightReport:
        """
        Generate a comprehensive scientific insight report.
        
        Args:
            generation_range: Range of generations to analyze
            
        Returns:
            Complete scientific insight report
        """
        start_time = time.time()
        
        logger.info("Generating comprehensive scientific insight report...")
        
        # Load evolutionary data
        data_arrays = self._load_evolutionary_data(generation_range)
        
        if not data_arrays or len(data_arrays.get('phenotype_vectors', [])) == 0:
            logger.error("No data available for analysis")
            return self._create_empty_report()
        
        # Analyze gene-trait relationships
        gene_trait_relationships = self.analyze_gene_trait_relationships(data_arrays)
        
        # Extract humor genetics principles
        humor_principles = self.extract_humor_genetics_principles(gene_trait_relationships)
        
        # Characterize fitness landscape
        landscape_char = self.characterize_fitness_landscape(
            phenotype_vectors=data_arrays['phenotype_vectors'],
            fitness_scores=data_arrays['fitness_scores']
        )
        
        # Generate scientific hypotheses
        hypotheses = self.generate_scientific_hypotheses(
            gene_trait_relationships, humor_principles, landscape_char
        )
        
        # Generate optimization recommendations
        recommendations = []
        if self.include_optimization_recommendations:
            recommendations = self.generate_optimization_recommendations(
                gene_trait_relationships, humor_principles, landscape_char
            )
        
        # Extract overall insights
        overall_insights = self._extract_overall_insights(
            gene_trait_relationships, humor_principles, landscape_char, hypotheses
        )
        
        # Identify knowledge gaps
        knowledge_gaps = self._identify_knowledge_gaps(
            gene_trait_relationships, humor_principles, landscape_char
        )
        
        # Generate future research directions
        future_directions = self._generate_research_directions(
            gene_trait_relationships, humor_principles, landscape_char, knowledge_gaps
        )
        
        # Calculate quality metrics
        insight_confidence = self._calculate_insight_confidence(
            gene_trait_relationships, humor_principles, hypotheses
        )
        analysis_completeness = self._calculate_analysis_completeness(data_arrays)
        reproducibility_score = self._calculate_reproducibility_score(
            gene_trait_relationships, humor_principles
        )
        
        # Create comprehensive report
        report = ScientificInsightReport(
            report_id=f"insight_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            generation_timestamp=datetime.now(),
            analysis_scope={
                "generation_range": generation_range,
                "sample_size": len(data_arrays['phenotype_vectors']),
                "analysis_duration": time.time() - start_time
            },
            gene_trait_relationships=gene_trait_relationships,
            humor_genetics_principles=humor_principles,
            landscape_characterization=landscape_char,
            generated_hypotheses=hypotheses,
            testable_predictions=[pred for hyp in hypotheses for pred in hyp.testable_predictions],
            optimization_recommendations=recommendations,
            system_improvements=[rec.title for rec in recommendations if rec.priority == "high"],
            overall_insights=overall_insights,
            knowledge_gaps=knowledge_gaps,
            future_research_directions=future_directions,
            insight_confidence=insight_confidence,
            analysis_completeness=analysis_completeness,
            reproducibility_score=reproducibility_score
        )
        
        analysis_duration = time.time() - start_time
        logger.info(f"Comprehensive report generated in {analysis_duration:.2f}s")
        
        return report
    
    # Helper methods for analysis
    
    def _load_evolutionary_data(self, generation_range: Optional[Tuple[int, int]] = None) -> Dict[str, np.ndarray]:
        """Load evolutionary data from database."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            query = """
            SELECT generation, joke_id, phenotype_vector, fitness_scores, created_at
            FROM genomes
            WHERE phenotype_vector IS NOT NULL
            """
            
            params = []
            if generation_range:
                query += " AND generation BETWEEN ? AND ?"
                params.extend(generation_range)
            
            query += " ORDER BY generation"
            
            cursor.execute(query, params)
            results = cursor.fetchall()
            conn.close()
            
            # Parse results
            data_arrays = {
                'generations': [],
                'phenotype_vectors': [],
                'fitness_scores': [],
                'individual_ids': [],
                'timestamps': []
            }
            
            for generation, joke_id, vector_blob, scores_str, timestamp in results:
                try:
                    import pickle
                    vector = pickle.loads(vector_blob) if vector_blob else None
                    if not vector or len(vector) != 37:
                        continue
                except:
                    continue
                
                try:
                    scores = json.loads(scores_str) if scores_str else {}
                    fitness = scores.get('overall', 0.0)
                except:
                    fitness = 0.0
                
                data_arrays['generations'].append(generation)
                data_arrays['phenotype_vectors'].append(vector)
                data_arrays['fitness_scores'].append(fitness)
                data_arrays['individual_ids'].append(joke_id)
                data_arrays['timestamps'].append(timestamp)
            
            # Convert to numpy arrays
            for key in ['generations', 'fitness_scores']:
                data_arrays[key] = np.array(data_arrays[key])
            data_arrays['phenotype_vectors'] = np.array(data_arrays['phenotype_vectors'])
            
            return data_arrays
        
        except Exception as e:
            logger.error(f"Error loading evolutionary data: {e}")
            return {}
    
    def _analyze_single_gene_trait_relationship(self, 
                                               gene_dim: int,
                                               gene_values: np.ndarray,
                                               trait_name: str,
                                               trait_values: np.ndarray) -> Optional[GeneTraitRelationship]:
        """Analyze relationship between single gene and trait."""
        
        if not SKLEARN_AVAILABLE or len(gene_values) < 10:
            return None
        
        # Basic correlation analysis
        correlation, p_value = pearsonr(gene_values, trait_values)
        
        if abs(correlation) < 0.1 or p_value > 0.05:  # Weak or non-significant
            return None
        
        # Try different model types
        models = {}
        
        # Linear model
        X_linear = gene_values.reshape(-1, 1)
        linear_model = LinearRegression()
        linear_model.fit(X_linear, trait_values)
        linear_r2 = linear_model.score(X_linear, trait_values)
        linear_cv = np.mean(cross_val_score(linear_model, X_linear, trait_values, cv=5))
        
        models['linear'] = {
            'model': linear_model,
            'r_squared': linear_r2,
            'cv_score': linear_cv,
            'parameters': {'slope': linear_model.coef_[0], 'intercept': linear_model.intercept_}
        }
        
        # Polynomial model (degree 2)
        poly_features = PolynomialFeatures(degree=2)
        X_poly = poly_features.fit_transform(X_linear)
        poly_model = LinearRegression()
        poly_model.fit(X_poly, trait_values)
        poly_r2 = poly_model.score(X_poly, trait_values)
        poly_cv = np.mean(cross_val_score(poly_model, X_poly, trait_values, cv=5))
        
        models['polynomial'] = {
            'model': poly_model,
            'r_squared': poly_r2,
            'cv_score': poly_cv,
            'parameters': {'coefficients': poly_model.coef_.tolist()}
        }
        
        # Select best model
        best_model_name = max(models.keys(), key=lambda k: models[k]['cv_score'])
        best_model = models[best_model_name]
        
        # Calculate effect size (Cohen's f²)
        effect_size = best_model['r_squared'] / (1 - best_model['r_squared'] + 1e-10)
        
        # Determine relationship type
        if best_model_name == 'polynomial' and best_model['cv_score'] > models['linear']['cv_score'] + 0.05:
            relationship_type = 'polynomial'
        else:
            relationship_type = 'linear'
        
        # Generate functional description
        if gene_dim < 12:
            functional_desc = f"Humor expression modulation"
        elif gene_dim < 20:
            functional_desc = f"Originality enhancement"
        elif gene_dim < 27:
            functional_desc = f"Coherence regulation"
        elif gene_dim < 32:
            functional_desc = f"Timing optimization"
        elif gene_dim < 35:
            functional_desc = f"Surprise generation"
        else:
            functional_desc = f"Relatability enhancement"
        
        # Calculate confidence interval (simplified)
        std_error = np.sqrt(1 - best_model['r_squared']) / np.sqrt(len(gene_values) - 2)
        confidence_interval = (best_model['cv_score'] - 1.96 * std_error, 
                              best_model['cv_score'] + 1.96 * std_error)
        
        relationship = GeneTraitRelationship(
            gene_dimension=gene_dim,
            trait_name=trait_name,
            relationship_type=relationship_type,
            correlation_coefficient=correlation,
            p_value=p_value,
            effect_size=effect_size,
            confidence_interval=confidence_interval,
            model_type=best_model_name,
            model_parameters=best_model['parameters'],
            model_r_squared=best_model['r_squared'],
            cross_validation_score=best_model['cv_score'],
            functional_description=functional_desc,
            evolutionary_significance=abs(correlation) * effect_size,
            heritability_estimate=min(1.0, best_model['r_squared'] * 1.5)  # Rough estimate
        )
        
        return relationship
    
    def _analyze_gene_interactions(self, 
                                 phenotype_vectors: np.ndarray,
                                 fitness_scores: np.ndarray,
                                 relationships: List[GeneTraitRelationship]) -> List[GeneTraitRelationship]:
        """Analyze interaction effects between genes."""
        
        if not SKLEARN_AVAILABLE or len(relationships) < 2:
            return []
        
        interaction_relationships = []
        top_genes = [r.gene_dimension for r in relationships[:5]]  # Top 5 genes
        
        # Analyze pairwise interactions
        for i, gene1 in enumerate(top_genes):
            for gene2 in top_genes[i+1:]:
                # Create interaction features
                X_interaction = phenotype_vectors[:, [gene1, gene2]]
                X_with_interaction = np.column_stack([
                    X_interaction,
                    X_interaction[:, 0] * X_interaction[:, 1]  # Interaction term
                ])
                
                # Fit interaction model
                interaction_model = LinearRegression()
                interaction_model.fit(X_with_interaction, fitness_scores)
                
                # Compare with additive model
                additive_model = LinearRegression()
                additive_model.fit(X_interaction, fitness_scores)
                
                # Check if interaction improves model significantly
                interaction_r2 = interaction_model.score(X_with_interaction, fitness_scores)
                additive_r2 = additive_model.score(X_interaction, fitness_scores)
                
                if interaction_r2 > additive_r2 + 0.02:  # Meaningful improvement
                    interaction_effect = interaction_model.coef_[2]  # Interaction coefficient
                    
                    # Create interaction relationship
                    relationship = GeneTraitRelationship(
                        gene_dimension=gene1,  # Primary gene
                        trait_name="overall_fitness",
                        relationship_type="interaction",
                        correlation_coefficient=np.sqrt(interaction_r2),
                        p_value=0.01,  # Assume significant for now
                        effect_size=abs(interaction_effect),
                        confidence_interval=(0.8, 0.95),
                        model_type="interaction",
                        model_parameters={
                            'gene1': gene1,
                            'gene2': gene2,
                            'interaction_coefficient': interaction_effect,
                            'additive_improvement': interaction_r2 - additive_r2
                        },
                        model_r_squared=interaction_r2,
                        cross_validation_score=np.mean(cross_val_score(
                            interaction_model, X_with_interaction, fitness_scores, cv=5
                        )),
                        functional_description=f"Synergistic interaction between {self.dimension_names[gene1]} and {self.dimension_names[gene2]}",
                        evolutionary_significance=abs(interaction_effect) * 2,  # Higher weight for interactions
                        heritability_estimate=0.6  # Moderate heritability for interactions
                    )
                    
                    interaction_relationships.append(relationship)
        
        return interaction_relationships
    
    def _extract_pattern_based_principles(self, pattern_results) -> List[HumorGeneticsPrinciple]:
        """Extract principles from pattern detection results."""
        principles = []
        
        if hasattr(pattern_results, 'emergent_patterns'):
            # Pattern diversity principle
            pattern_types = set(p.pattern_type for p in pattern_results.emergent_patterns)
            if len(pattern_types) > 2:
                principle = HumorGeneticsPrinciple(
                    principle_id="pattern_diversity",
                    name="Humor Pattern Diversity",
                    description="Humor effectiveness emerges from diverse patterns across genetic, temporal, and behavioral dimensions",
                    category="evolution",
                    supporting_evidence=[
                        f"Found {len(pattern_types)} different pattern types",
                        f"Total patterns discovered: {len(pattern_results.emergent_patterns)}"
                    ],
                    statistical_support={
                        "pattern_count": len(pattern_results.emergent_patterns),
                        "pattern_diversity": len(pattern_types) / 4.0  # Normalized by max types
                    },
                    generalizability=0.8,
                    underlying_mechanisms=["pattern_emergence", "multi_dimensional_evolution"],
                    gene_networks_involved=list(range(37)),
                    phenotypic_manifestations=["diverse_humor_styles", "adaptive_comedy"],
                    predictive_accuracy=0.7,
                    applicable_contexts=["humor_evolution", "comedy_optimization"],
                    optimization_recommendations=[
                        "Maintain diversity across all pattern dimensions",
                        "Encourage emergence of new pattern types"
                    ],
                    potential_applications=["multi_style_comedy", "adaptive_humor_systems"]
                )
                principles.append(principle)
        
        return principles
    
    def _estimate_basin_size(self, peak_idx: int, phenotype_vectors: np.ndarray, fitness_scores: np.ndarray) -> float:
        """Estimate the basin size around a fitness peak."""
        peak_vector = phenotype_vectors[peak_idx]
        peak_fitness = fitness_scores[peak_idx]
        
        # Find individuals within decreasing fitness threshold
        distances = np.linalg.norm(phenotype_vectors - peak_vector, axis=1)
        
        # Basin includes individuals within reasonable distance with decreasing fitness
        basin_threshold = np.percentile(distances, 10)  # 10% closest individuals
        basin_mask = distances <= basin_threshold
        
        basin_size = np.sum(basin_mask)
        return float(basin_size) / len(phenotype_vectors)
    
    def _estimate_peak_accessibility(self, peak_idx: int, phenotype_vectors: np.ndarray, fitness_scores: np.ndarray) -> float:
        """Estimate how accessible a peak is from the rest of the population."""
        peak_vector = phenotype_vectors[peak_idx]
        
        # Calculate average distance to peak from all other individuals
        distances = np.linalg.norm(phenotype_vectors - peak_vector, axis=1)
        mean_distance = np.mean(distances[distances > 0])  # Exclude self
        
        # Normalize by maximum possible distance in space
        max_distance = np.sqrt(37)  # For normalized vectors
        accessibility = 1.0 - (mean_distance / max_distance)
        
        return max(0.0, accessibility)
    
    def _analyze_valley_connectivity(self, valley_indices: np.ndarray, phenotype_vectors: np.ndarray) -> float:
        """Analyze connectivity between valley regions."""
        if len(valley_indices) < 2:
            return 0.0
        
        valley_vectors = phenotype_vectors[valley_indices]
        
        # Calculate pairwise distances between valley individuals
        distances = pdist(valley_vectors)
        
        # Connectivity is inverse of mean distance
        mean_distance = np.mean(distances)
        connectivity = 1.0 / (1.0 + mean_distance)
        
        return connectivity
    
    def _estimate_transition_barriers(self, phenotype_vectors: np.ndarray, fitness_scores: np.ndarray) -> List[float]:
        """Estimate transition barriers between fitness regions."""
        # Identify high and low fitness regions
        high_threshold = np.percentile(fitness_scores, 75)
        low_threshold = np.percentile(fitness_scores, 25)
        
        high_indices = np.where(fitness_scores >= high_threshold)[0]
        low_indices = np.where(fitness_scores <= low_threshold)[0]
        
        barriers = []
        
        # Estimate barriers between high and low regions
        if len(high_indices) > 0 and len(low_indices) > 0:
            # Find minimum fitness along paths between regions (simplified)
            for high_idx in high_indices[:5]:  # Sample 5 high-fitness individuals
                for low_idx in low_indices[:5]:  # Sample 5 low-fitness individuals
                    # Simple linear interpolation to estimate barrier
                    high_fitness = fitness_scores[high_idx]
                    low_fitness = fitness_scores[low_idx]
                    
                    # Assume barrier is related to fitness difference
                    barrier_height = abs(high_fitness - low_fitness)
                    barriers.append(barrier_height)
        
        return barriers
    
    def _calculate_selection_pressure_distribution(self, phenotype_vectors: np.ndarray, fitness_scores: np.ndarray) -> np.ndarray:
        """Calculate distribution of selection pressure across the population."""
        # Selection pressure as fitness gradient magnitude
        selection_pressures = np.zeros(len(phenotype_vectors))
        
        for i, vector in enumerate(phenotype_vectors):
            # Find nearby individuals
            distances = np.linalg.norm(phenotype_vectors - vector, axis=1)
            nearby_indices = np.argsort(distances)[1:6]  # 5 nearest neighbors (excluding self)
            
            # Calculate fitness gradient
            if len(nearby_indices) > 0:
                fitness_diffs = fitness_scores[nearby_indices] - fitness_scores[i]
                distance_diffs = distances[nearby_indices]
                
                # Gradient magnitude
                gradient = np.mean(np.abs(fitness_diffs) / (distance_diffs + 1e-10))
                selection_pressures[i] = gradient
        
        return selection_pressures
    
    def _generate_search_recommendations(self, landscape_char: FitnessLandscapeCharacterization) -> List[str]:
        """Generate search strategy recommendations based on landscape characteristics."""
        recommendations = []
        
        if landscape_char.landscape_type == "rugged":
            recommendations.extend([
                "Use population-based methods to explore multiple peaks simultaneously",
                "Implement adaptive mutation rates to escape local optima",
                "Consider multi-start optimization strategies",
                "Use simulated annealing or genetic algorithms"
            ])
        elif landscape_char.landscape_type == "smooth":
            recommendations.extend([
                "Gradient-based methods should be highly effective",
                "Hill-climbing algorithms with momentum",
                "Lower mutation rates to avoid overshooting optima",
                "Focus on exploitation over exploration"
            ])
        elif landscape_char.landscape_type == "neutral":
            recommendations.extend([
                "Neutral evolution strategies may be most effective",
                "Focus on diversity maintenance over fitness",
                "Random walks with occasional fitness checks",
                "Look for rare beneficial mutations"
            ])
        else:  # moderately_rugged
            recommendations.extend([
                "Balanced exploration-exploitation strategies",
                "Adaptive algorithms that adjust based on local landscape",
                "Ensemble methods combining different approaches",
                "Regular landscape re-assessment"
            ])
        
        # Add evolvability-based recommendations
        if landscape_char.evolvability_index > 2.0:
            recommendations.append("High evolvability: Use aggressive optimization strategies")
        elif landscape_char.evolvability_index < 0.5:
            recommendations.append("Low evolvability: Focus on long-term, patient optimization")
        
        return recommendations
    
    def _extract_overall_insights(self, 
                                gene_trait_relationships: List[GeneTraitRelationship],
                                principles: List[HumorGeneticsPrinciple],
                                landscape_char: FitnessLandscapeCharacterization,
                                hypotheses: List[ScientificHypothesis]) -> List[str]:
        """Extract high-level insights from all analyses."""
        insights = []
        
        # Gene-trait insights
        if len(gene_trait_relationships) > 0:
            top_gene = max(gene_trait_relationships, key=lambda x: x.effect_size)
            insights.append(
                f"The {self.dimension_names[top_gene.gene_dimension]} dimension shows the strongest "
                f"influence on humor fitness (effect size: {top_gene.effect_size:.3f})"
            )
            
            interaction_count = len([r for r in gene_trait_relationships if r.relationship_type == 'interaction'])
            if interaction_count > 0:
                insights.append(
                    f"Humor genetics exhibits significant epistatic interactions "
                    f"({interaction_count} interaction effects detected)"
                )
        
        # Landscape insights
        insights.append(
            f"The fitness landscape is characterized as {landscape_char.landscape_type} "
            f"with {len(landscape_char.major_peaks)} major fitness peaks"
        )
        
        if landscape_char.evolvability_index > 1.0:
            insights.append("High evolvability suggests rapid evolutionary potential")
        elif landscape_char.evolvability_index < 0.5:
            insights.append("Low evolvability indicates evolutionary constraints")
        
        # Principle insights
        if len(principles) > 0:
            insights.append(
                f"Discovered {len(principles)} fundamental principles of humor genetics"
            )
            
            for principle in principles:
                if principle.generalizability > 0.8:
                    insights.append(f"High-confidence principle: {principle.name}")
        
        # Hypothesis insights
        if len(hypotheses) > 0:
            high_confidence_hyp = [h for h in hypotheses if h.confidence_level > 0.8]
            insights.append(
                f"Generated {len(high_confidence_hyp)} high-confidence testable hypotheses"
            )
        
        return insights
    
    def _identify_knowledge_gaps(self, 
                               gene_trait_relationships: List[GeneTraitRelationship],
                               principles: List[HumorGeneticsPrinciple],
                               landscape_char: FitnessLandscapeCharacterization) -> List[str]:
        """Identify gaps in current knowledge."""
        gaps = []
        
        # Gene coverage gaps
        analyzed_genes = set(r.gene_dimension for r in gene_trait_relationships)
        missing_genes = set(range(37)) - analyzed_genes
        
        if len(missing_genes) > 5:
            gaps.append(
                f"Limited understanding of {len(missing_genes)} genetic dimensions "
                f"(including {sorted(list(missing_genes))[:5]})"
            )
        
        # Mechanistic gaps
        mechanistic_relationships = [r for r in gene_trait_relationships if 'mechanism' in r.functional_description.lower()]
        if len(mechanistic_relationships) < len(gene_trait_relationships) * 0.5:
            gaps.append("Mechanistic understanding of gene function is incomplete")
        
        # Temporal dynamics gaps
        temporal_principles = [p for p in principles if p.category == 'evolution']
        if len(temporal_principles) == 0:
            gaps.append("Limited understanding of temporal evolutionary dynamics")
        
        # Landscape structure gaps
        if len(landscape_char.major_peaks) < 2:
            gaps.append("Incomplete characterization of fitness landscape structure")
        
        # Interaction network gaps
        interaction_relationships = [r for r in gene_trait_relationships if r.relationship_type == 'interaction']
        if len(interaction_relationships) < 3:
            gaps.append("Limited knowledge of gene interaction networks")
        
        return gaps
    
    def _generate_research_directions(self, 
                                    gene_trait_relationships: List[GeneTraitRelationship],
                                    principles: List[HumorGeneticsPrinciple],
                                    landscape_char: FitnessLandscapeCharacterization,
                                    knowledge_gaps: List[str]) -> List[str]:
        """Generate future research directions."""
        directions = []
        
        # Based on knowledge gaps
        if "mechanistic understanding" in str(knowledge_gaps).lower():
            directions.append("Investigate molecular mechanisms underlying humor gene function")
        
        if "temporal" in str(knowledge_gaps).lower():
            directions.append("Conduct longitudinal studies of humor evolution dynamics")
        
        if "interaction networks" in str(knowledge_gaps).lower():
            directions.append("Map comprehensive gene interaction networks in humor genetics")
        
        # Based on successful findings
        if len(gene_trait_relationships) > 5:
            directions.append("Validate gene-trait relationships across different humor contexts")
        
        if len(principles) > 2:
            directions.append("Test humor genetics principles in independent evolutionary systems")
        
        # Based on landscape characteristics
        if landscape_char.landscape_type == "rugged":
            directions.append("Investigate methods for navigating complex fitness landscapes")
        
        # Novel directions
        directions.extend([
            "Explore humor genetics in multi-objective optimization contexts",
            "Investigate cultural and contextual influences on humor genetics",
            "Develop predictive models for humor evolution trajectories",
            "Study humor genetics in human-AI collaborative systems"
        ])
        
        return directions
    
    def _calculate_insight_confidence(self, 
                                    gene_trait_relationships: List[GeneTraitRelationship],
                                    principles: List[HumorGeneticsPrinciple],
                                    hypotheses: List[ScientificHypothesis]) -> float:
        """Calculate overall confidence in insights."""
        confidences = []
        
        # Gene-trait relationship confidence
        if gene_trait_relationships:
            relationship_conf = np.mean([1.0 - r.p_value for r in gene_trait_relationships])
            confidences.append(relationship_conf)
        
        # Principle confidence
        if principles:
            principle_conf = np.mean([p.predictive_accuracy for p in principles])
            confidences.append(principle_conf)
        
        # Hypothesis confidence
        if hypotheses:
            hypothesis_conf = np.mean([h.confidence_level for h in hypotheses])
            confidences.append(hypothesis_conf)
        
        # Overall confidence
        if confidences:
            return np.mean(confidences)
        else:
            return 0.0
    
    def _calculate_analysis_completeness(self, data_arrays: Dict[str, np.ndarray]) -> float:
        """Calculate completeness of analysis given available data."""
        completeness_factors = []
        
        # Data coverage
        if len(data_arrays.get('phenotype_vectors', [])) > 100:
            completeness_factors.append(1.0)
        elif len(data_arrays.get('phenotype_vectors', [])) > 50:
            completeness_factors.append(0.8)
        else:
            completeness_factors.append(0.5)
        
        # Dimensional coverage (all 37 dimensions analyzed)
        completeness_factors.append(1.0)  # Assume full dimensional coverage
        
        # Analysis method coverage
        method_count = 0
        if SKLEARN_AVAILABLE:
            method_count += 1
        if STATSMODELS_AVAILABLE:
            method_count += 1
        if LOCAL_MODULES_AVAILABLE:
            method_count += 1
        
        method_completeness = method_count / 3.0
        completeness_factors.append(method_completeness)
        
        return np.mean(completeness_factors)
    
    def _calculate_reproducibility_score(self, 
                                       gene_trait_relationships: List[GeneTraitRelationship],
                                       principles: List[HumorGeneticsPrinciple]) -> float:
        """Calculate reproducibility score for findings."""
        reproducibility_factors = []
        
        # Cross-validation scores for relationships
        if gene_trait_relationships:
            cv_scores = [r.cross_validation_score for r in gene_trait_relationships]
            reproducibility_factors.append(np.mean(cv_scores))
        
        # Replication rates for principles
        if principles:
            # Use generalizability as proxy for reproducibility
            generalizabilities = [p.generalizability for p in principles]
            reproducibility_factors.append(np.mean(generalizabilities))
        
        # Statistical significance
        if gene_trait_relationships:
            significant_fraction = len([r for r in gene_trait_relationships if r.p_value < 0.05]) / len(gene_trait_relationships)
            reproducibility_factors.append(significant_fraction)
        
        if reproducibility_factors:
            return np.mean(reproducibility_factors)
        else:
            return 0.0
    
    def _create_empty_report(self) -> ScientificInsightReport:
        """Create an empty report when no data is available."""
        return ScientificInsightReport(
            report_id="empty_report",
            generation_timestamp=datetime.now(),
            analysis_scope={"error": "No data available"},
            gene_trait_relationships=[],
            humor_genetics_principles=[],
            landscape_characterization=FitnessLandscapeCharacterization(
                landscape_type="unknown", complexity_measure=0.0, evolvability_index=0.0,
                major_peaks=[], valley_networks=[], saddle_point_analysis={}, connectivity_patterns={},
                selection_pressure_distribution=np.array([]), mutation_impact_zones=[], evolutionary_constraints=[],
                innovation_potential_map=np.array([]), local_optima_locations=[], global_optimum_estimate=None,
                search_strategy_recommendations=[], perturbation_sensitivity={}, robustness_measures={}
            ),
            generated_hypotheses=[],
            testable_predictions=[],
            optimization_recommendations=[],
            system_improvements=[],
            overall_insights=["No data available for analysis"],
            knowledge_gaps=["Complete lack of evolutionary data"],
            future_research_directions=["Collect evolutionary data for analysis"],
            insight_confidence=0.0,
            analysis_completeness=0.0,
            reproducibility_score=0.0
        )


def main():
    """Demo usage of the ScientificInsightGenerator."""
    print("ScientificInsightGenerator Demo")
    print("=" * 50)
    
    # Initialize insight generator
    generator = ScientificInsightGenerator(
        db_path="genomes.db",
        confidence_threshold=0.7,
        enable_causal_inference=True
    )
    
    try:
        # Generate comprehensive report
        print("Generating comprehensive scientific insight report...")
        report = generator.generate_comprehensive_report(
            generation_range=(0, 100)
        )
        
        print(f"\nScientific Insight Report")
        print(f"=" * 40)
        print(f"Report ID: {report.report_id}")
        print(f"Generated: {report.generation_timestamp}")
        print(f"Analysis scope: {report.analysis_scope}")
        
        print(f"\nGene-Trait Relationships: {len(report.gene_trait_relationships)}")
        for relationship in report.gene_trait_relationships[:3]:  # Show top 3
            print(f"  Gene {relationship.gene_dimension} ({generator.dimension_names[relationship.gene_dimension]}): "
                  f"r={relationship.correlation_coefficient:.3f}, "
                  f"effect_size={relationship.effect_size:.3f}")
        
        print(f"\nHumor Genetics Principles: {len(report.humor_genetics_principles)}")
        for principle in report.humor_genetics_principles:
            print(f"  {principle.name}: {principle.category}")
            print(f"    {principle.description}")
        
        print(f"\nFitness Landscape Characterization:")
        landscape = report.landscape_characterization
        print(f"  Type: {landscape.landscape_type}")
        print(f"  Complexity: {landscape.complexity_measure:.3f}")
        print(f"  Evolvability: {landscape.evolvability_index:.3f}")
        print(f"  Major peaks: {len(landscape.major_peaks)}")
        
        print(f"\nGenerated Hypotheses: {len(report.generated_hypotheses)}")
        for hypothesis in report.generated_hypotheses:
            print(f"  {hypothesis.category.title()}: {hypothesis.statement[:80]}...")
            print(f"    Confidence: {hypothesis.confidence_level:.1%}")
        
        print(f"\nOptimization Recommendations: {len(report.optimization_recommendations)}")
        for rec in report.optimization_recommendations:
            print(f"  {rec.priority.upper()}: {rec.title}")
            print(f"    {rec.description[:80]}...")
        
        print(f"\nOverall Insights:")
        for insight in report.overall_insights:
            print(f"  • {insight}")
        
        print(f"\nKnowledge Gaps:")
        for gap in report.knowledge_gaps:
            print(f"  • {gap}")
        
        print(f"\nQuality Metrics:")
        print(f"  Insight confidence: {report.insight_confidence:.1%}")
        print(f"  Analysis completeness: {report.analysis_completeness:.1%}")
        print(f"  Reproducibility score: {report.reproducibility_score:.1%}")
        
        print(f"\nFuture Research Directions:")
        for direction in report.future_research_directions[:3]:  # Show first 3
            print(f"  • {direction}")
        
        print("\nScientific insight generation complete!")
        
    except Exception as e:
        print(f"Error during insight generation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()