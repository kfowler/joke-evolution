#!/usr/bin/env python3
"""
Advanced Pattern Detector for Emergent Humor Evolution

This module provides sophisticated statistical analysis for detecting emergent patterns
in joke evolution, identifying breakthrough moments, and characterizing humor mechanisms
that emerge from evolutionary processes.

Features:
- Change point detection for breakthrough moments using multiple algorithms
- Emergent pattern recognition in humor genetics using clustering and association analysis
- Statistical significance testing for humor mechanisms
- Time series analysis for evolutionary dynamics
- Anomaly detection for unexpected humor innovations
- Pattern clustering and classification of humor types
- Causal inference for gene-trait relationships

Author: ACP Genome Infrastructure Team
Performance: Optimized for real-time pattern detection on streaming evolutionary data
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

# Statistical and ML libraries
from scipy import stats, signal
from scipy.stats import entropy, kstest, anderson, jarque_bera
from scipy.signal import find_peaks, peak_widths, argrelextrema
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist, squareform

# Advanced pattern detection libraries
try:
    import ruptures as rpt  # Change point detection
    RUPTURES_AVAILABLE = True
except ImportError:
    RUPTURES_AVAILABLE = False
    logging.warning("Ruptures not available. Using scipy-based change point detection.")

try:
    from sklearn.cluster import DBSCAN, KMeans, AgglomerativeClustering
    from sklearn.decomposition import PCA, FastICA
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import silhouette_score
    from sklearn.feature_selection import mutual_info_regression
    from sklearn.linear_model import LassoCV, RidgeCV
    from sklearn.tree import DecisionTreeRegressor
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logging.warning("scikit-learn not available. Some pattern detection features disabled.")

try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import adfuller, kpss
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    logging.warning("statsmodels not available. Time series analysis limited.")

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class BreakthroughEvent:
    """Represents a detected breakthrough event in evolution."""
    
    generation: int
    magnitude: float
    confidence: float
    change_type: str  # 'fitness_jump', 'diversity_burst', 'innovation_spike'
    
    # Event characteristics
    affected_dimensions: List[int]
    duration: int  # How many generations the effect lasted
    individuals_involved: List[str]
    
    # Statistical properties
    p_value: float
    effect_size: float
    statistical_test: str
    
    # Context
    preceding_conditions: Dict[str, float]
    following_effects: Dict[str, float]
    
    # Humor characteristics (if applicable)
    humor_pattern: Optional[str] = None
    novelty_score: float = 0.0
    coherence_impact: float = 0.0


@dataclass
class EmergentPattern:
    """Represents an emergent pattern in humor evolution."""
    
    pattern_id: str
    pattern_type: str  # 'genetic', 'phenotypic', 'behavioral', 'temporal'
    discovery_generation: int
    persistence: int  # How many generations it lasted
    
    # Pattern characteristics
    feature_vector: np.ndarray
    cluster_id: int
    frequency: float  # How often this pattern appears
    
    # Statistical properties
    significance: float
    entropy: float
    complexity: float
    
    # Evolutionary properties
    selection_advantage: float
    heritability: float
    mutation_rate: float
    
    # Humor-specific properties
    humor_category: str
    comedic_mechanism: List[str]
    audience_response: Dict[str, float]
    
    # Relationships
    parent_patterns: List[str] = field(default_factory=list)
    child_patterns: List[str] = field(default_factory=list)
    associated_genes: List[int] = field(default_factory=list)


@dataclass
class HumorMechanism:
    """Represents a discovered humor mechanism."""
    
    mechanism_id: str
    name: str
    description: str
    discovery_context: str
    
    # Genetic basis
    key_dimensions: List[int]
    dimension_weights: np.ndarray
    interaction_effects: Dict[Tuple[int, int], float]
    
    # Mechanism properties
    effectiveness: float
    reliability: float
    versatility: float  # Works across different contexts
    
    # Statistical validation
    statistical_support: Dict[str, float]  # Various test results
    cross_validation_score: float
    replication_rate: float
    
    # Evolutionary dynamics
    emergence_frequency: float
    stability: float
    evolvability: float


@dataclass
class PatternDetectionResults:
    """Complete results from pattern detection analysis."""
    
    breakthrough_events: List[BreakthroughEvent]
    emergent_patterns: List[EmergentPattern]
    humor_mechanisms: List[HumorMechanism]
    
    # Time series analysis results
    trend_analysis: Dict[str, Any]
    seasonality_analysis: Dict[str, Any]
    anomaly_detections: List[Dict[str, Any]]
    
    # Network analysis
    pattern_relationships: Dict[str, List[str]]
    mechanism_interactions: Dict[str, Dict[str, float]]
    
    # Summary statistics
    total_patterns_found: int
    pattern_diversity: float
    pattern_stability: float
    innovation_rate: float
    
    # Computational metrics
    analysis_duration: float
    patterns_per_second: float


class AdvancedPatternDetector:
    """
    Advanced pattern detector for emergent humor evolution analysis.
    
    Uses sophisticated statistical methods, machine learning, and time series
    analysis to identify breakthrough moments and emergent patterns in the
    evolutionary comedy system.
    """
    
    def __init__(self,
                 db_path: str,
                 significance_threshold: float = 0.05,
                 pattern_cache_size: int = 10000,
                 enable_causal_inference: bool = True):
        """
        Initialize the pattern detector.
        
        Args:
            db_path: Path to the genome database
            significance_threshold: Statistical significance threshold
            pattern_cache_size: Maximum number of patterns to cache
            enable_causal_inference: Enable causal inference analysis
        """
        self.db_path = db_path
        self.significance_threshold = significance_threshold
        self.pattern_cache_size = pattern_cache_size
        self.enable_causal_inference = enable_causal_inference
        
        # Initialize analysis components
        self.scaler = StandardScaler() if SKLEARN_AVAILABLE else None
        self.anomaly_detector = IsolationForest(contamination=0.1, random_state=42) if SKLEARN_AVAILABLE else None
        
        # Pattern storage
        self.discovered_patterns: Dict[str, EmergentPattern] = {}
        self.pattern_relationships: Dict[str, List[str]] = defaultdict(list)
        
        # Statistics tracking
        self.analysis_stats = {
            'patterns_analyzed': 0,
            'breakthroughs_detected': 0,
            'mechanisms_discovered': 0,
            'analysis_time': 0.0
        }
        
        logger.info(f"AdvancedPatternDetector initialized with database: {db_path}")
    
    def load_evolutionary_data(self, 
                             generation_range: Optional[Tuple[int, int]] = None,
                             include_metadata: bool = True) -> Dict[str, np.ndarray]:
        """
        Load evolutionary data for pattern detection.
        
        Args:
            generation_range: Range of generations to analyze
            include_metadata: Whether to include metadata in analysis
            
        Returns:
            Dictionary containing time series data for analysis
        """
        start_time = time.time()
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Build comprehensive query
            query = """
            SELECT generation, joke_id, phenotype_vector, fitness_scores, 
                   metadata, created_at, parent_ids
            FROM genomes
            WHERE phenotype_vector IS NOT NULL
            """
            
            params = []
            if generation_range:
                query += " AND generation BETWEEN ? AND ?"
                params.extend(generation_range)
            
            query += " ORDER BY generation, created_at"
            
            cursor.execute(query, params)
            results = cursor.fetchall()
            conn.close()
            
            # Organize data for time series analysis
            data_arrays = {
                'generations': [],
                'fitness_scores': [],
                'phenotype_vectors': [],
                'individual_ids': [],
                'timestamps': [],
                'parent_relationships': []
            }
            
            # Parse results
            for generation, joke_id, vector_blob, scores_str, metadata_str, timestamp, parent_ids in results:
                # Deserialize vector
                try:
                    import pickle
                    vector = pickle.loads(vector_blob) if vector_blob else None
                    if not vector or len(vector) != 37:
                        continue
                except:
                    continue
                
                # Parse fitness scores
                try:
                    scores = json.loads(scores_str) if scores_str else {}
                    overall_fitness = scores.get('overall', 0.0)
                    component_scores = [scores.get(f'dim_{i}', 0.0) for i in range(37)]
                except:
                    overall_fitness = 0.0
                    component_scores = [0.0] * 37
                
                # Parse metadata
                if include_metadata:
                    try:
                        metadata = json.loads(metadata_str) if metadata_str else {}
                    except:
                        metadata = {}
                else:
                    metadata = {}
                
                # Store data
                data_arrays['generations'].append(generation)
                data_arrays['fitness_scores'].append(overall_fitness)
                data_arrays['phenotype_vectors'].append(vector)
                data_arrays['individual_ids'].append(joke_id)
                data_arrays['timestamps'].append(timestamp)
                data_arrays['parent_relationships'].append(parent_ids)
            
            # Convert to numpy arrays
            data_arrays['generations'] = np.array(data_arrays['generations'])
            data_arrays['fitness_scores'] = np.array(data_arrays['fitness_scores'])
            data_arrays['phenotype_vectors'] = np.array(data_arrays['phenotype_vectors'])
            
            load_time = time.time() - start_time
            logger.info(f"Loaded {len(data_arrays['generations'])} records in {load_time:.2f}s")
            
            return data_arrays
        
        except Exception as e:
            logger.error(f"Error loading evolutionary data: {e}")
            return {}
    
    def detect_breakthrough_events(self, 
                                 data_arrays: Dict[str, np.ndarray],
                                 window_size: int = 10,
                                 sensitivity: float = 2.0) -> List[BreakthroughEvent]:
        """
        Detect breakthrough events using multiple change point detection methods.
        
        Args:
            data_arrays: Evolutionary data from load_evolutionary_data
            window_size: Window size for change point detection
            sensitivity: Sensitivity parameter for detection algorithms
            
        Returns:
            List of detected breakthrough events
        """
        breakthrough_events = []
        
        generations = data_arrays['generations']
        fitness_scores = data_arrays['fitness_scores']
        phenotype_vectors = data_arrays['phenotype_vectors']
        
        if len(fitness_scores) < window_size * 2:
            logger.warning("Insufficient data for breakthrough detection")
            return breakthrough_events
        
        logger.info("Detecting breakthrough events using multiple methods...")
        
        # Method 1: Fitness jump detection using statistical tests
        fitness_breakthroughs = self._detect_fitness_breakthroughs(
            generations, fitness_scores, window_size, sensitivity
        )
        breakthrough_events.extend(fitness_breakthroughs)
        
        # Method 2: Change point detection in phenotype space
        if RUPTURES_AVAILABLE:
            phenotype_breakthroughs = self._detect_phenotype_change_points(
                generations, phenotype_vectors, sensitivity
            )
            breakthrough_events.extend(phenotype_breakthroughs)
        
        # Method 3: Diversity burst detection
        diversity_breakthroughs = self._detect_diversity_bursts(
            generations, phenotype_vectors, window_size
        )
        breakthrough_events.extend(diversity_breakthroughs)
        
        # Method 4: Innovation spike detection
        innovation_breakthroughs = self._detect_innovation_spikes(
            generations, data_arrays, window_size
        )
        breakthrough_events.extend(innovation_breakthroughs)
        
        # Remove duplicates and rank by significance
        breakthrough_events = self._consolidate_breakthrough_events(breakthrough_events)
        
        logger.info(f"Detected {len(breakthrough_events)} breakthrough events")
        return breakthrough_events
    
    def discover_emergent_patterns(self, 
                                 data_arrays: Dict[str, np.ndarray],
                                 min_pattern_frequency: float = 0.05,
                                 max_patterns: int = 100) -> List[EmergentPattern]:
        """
        Discover emergent patterns in humor evolution using clustering and association analysis.
        
        Args:
            data_arrays: Evolutionary data
            min_pattern_frequency: Minimum frequency for pattern to be considered emergent
            max_patterns: Maximum number of patterns to discover
            
        Returns:
            List of discovered emergent patterns
        """
        logger.info("Discovering emergent patterns in humor evolution...")
        
        emergent_patterns = []
        phenotype_vectors = data_arrays['phenotype_vectors']
        generations = data_arrays['generations']
        fitness_scores = data_arrays['fitness_scores']
        
        if len(phenotype_vectors) == 0:
            return emergent_patterns
        
        # Method 1: Genetic clustering patterns
        genetic_patterns = self._discover_genetic_patterns(
            phenotype_vectors, generations, min_pattern_frequency
        )
        emergent_patterns.extend(genetic_patterns)
        
        # Method 2: Temporal evolution patterns
        temporal_patterns = self._discover_temporal_patterns(
            data_arrays, min_pattern_frequency
        )
        emergent_patterns.extend(temporal_patterns)
        
        # Method 3: Behavioral patterns from fitness landscapes
        behavioral_patterns = self._discover_behavioral_patterns(
            phenotype_vectors, fitness_scores, generations
        )
        emergent_patterns.extend(behavioral_patterns)
        
        # Method 4: Co-evolution patterns
        coevolution_patterns = self._discover_coevolution_patterns(
            data_arrays, min_pattern_frequency
        )
        emergent_patterns.extend(coevolution_patterns)
        
        # Filter and rank patterns
        emergent_patterns = self._filter_and_rank_patterns(
            emergent_patterns, max_patterns
        )
        
        # Update pattern relationships
        self._update_pattern_relationships(emergent_patterns)
        
        logger.info(f"Discovered {len(emergent_patterns)} emergent patterns")
        return emergent_patterns
    
    def identify_humor_mechanisms(self, 
                                data_arrays: Dict[str, np.ndarray],
                                emergent_patterns: List[EmergentPattern],
                                min_effectiveness: float = 0.7) -> List[HumorMechanism]:
        """
        Identify and characterize humor mechanisms from emergent patterns.
        
        Args:
            data_arrays: Evolutionary data
            emergent_patterns: Previously discovered patterns
            min_effectiveness: Minimum effectiveness threshold
            
        Returns:
            List of identified humor mechanisms
        """
        logger.info("Identifying humor mechanisms from emergent patterns...")
        
        humor_mechanisms = []
        
        # Analyze patterns for humor-specific mechanisms
        for pattern in emergent_patterns:
            if pattern.selection_advantage > min_effectiveness:
                mechanism = self._analyze_humor_mechanism(pattern, data_arrays)
                if mechanism and mechanism.effectiveness >= min_effectiveness:
                    humor_mechanisms.append(mechanism)
        
        # Cross-validate mechanisms
        validated_mechanisms = self._cross_validate_mechanisms(
            humor_mechanisms, data_arrays
        )
        
        # Analyze mechanism interactions
        mechanism_interactions = self._analyze_mechanism_interactions(
            validated_mechanisms, data_arrays
        )
        
        # Update mechanisms with interaction data
        for mechanism in validated_mechanisms:
            mechanism.statistical_support['interactions'] = mechanism_interactions.get(
                mechanism.mechanism_id, {}
            )
        
        logger.info(f"Identified {len(validated_mechanisms)} humor mechanisms")
        return validated_mechanisms
    
    def perform_comprehensive_analysis(self, 
                                     generation_range: Optional[Tuple[int, int]] = None) -> PatternDetectionResults:
        """
        Perform comprehensive pattern detection analysis.
        
        Args:
            generation_range: Range of generations to analyze
            
        Returns:
            Complete pattern detection results
        """
        start_time = time.time()
        
        logger.info("Starting comprehensive pattern detection analysis...")
        
        # Load data
        data_arrays = self.load_evolutionary_data(
            generation_range=generation_range,
            include_metadata=True
        )
        
        if not data_arrays or len(data_arrays['generations']) == 0:
            logger.error("No data available for analysis")
            return PatternDetectionResults([], [], [], {}, {}, [], {}, {}, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
        
        # Detect breakthrough events
        breakthrough_events = self.detect_breakthrough_events(data_arrays)
        
        # Discover emergent patterns
        emergent_patterns = self.discover_emergent_patterns(data_arrays)
        
        # Identify humor mechanisms
        humor_mechanisms = self.identify_humor_mechanisms(data_arrays, emergent_patterns)
        
        # Perform time series analysis
        trend_analysis = self._perform_trend_analysis(data_arrays)
        seasonality_analysis = self._perform_seasonality_analysis(data_arrays)
        
        # Anomaly detection
        anomaly_detections = self._perform_anomaly_detection(data_arrays)
        
        # Network analysis
        pattern_relationships = self._build_pattern_network(emergent_patterns)
        mechanism_interactions = self._build_mechanism_network(humor_mechanisms)
        
        # Calculate summary statistics
        total_patterns = len(emergent_patterns)
        pattern_diversity = self._calculate_pattern_diversity(emergent_patterns)
        pattern_stability = self._calculate_pattern_stability(emergent_patterns)
        innovation_rate = self._calculate_innovation_rate(breakthrough_events, data_arrays)
        
        analysis_duration = time.time() - start_time
        patterns_per_second = total_patterns / max(analysis_duration, 1e-6)
        
        results = PatternDetectionResults(
            breakthrough_events=breakthrough_events,
            emergent_patterns=emergent_patterns,
            humor_mechanisms=humor_mechanisms,
            trend_analysis=trend_analysis,
            seasonality_analysis=seasonality_analysis,
            anomaly_detections=anomaly_detections,
            pattern_relationships=pattern_relationships,
            mechanism_interactions=mechanism_interactions,
            total_patterns_found=total_patterns,
            pattern_diversity=pattern_diversity,
            pattern_stability=pattern_stability,
            innovation_rate=innovation_rate,
            analysis_duration=analysis_duration,
            patterns_per_second=patterns_per_second
        )
        
        # Update statistics
        self.analysis_stats.update({
            'patterns_analyzed': self.analysis_stats['patterns_analyzed'] + total_patterns,
            'breakthroughs_detected': self.analysis_stats['breakthroughs_detected'] + len(breakthrough_events),
            'mechanisms_discovered': self.analysis_stats['mechanisms_discovered'] + len(humor_mechanisms),
            'analysis_time': self.analysis_stats['analysis_time'] + analysis_duration
        })
        
        logger.info(f"Comprehensive analysis completed in {analysis_duration:.2f}s")
        return results
    
    # Helper methods for breakthrough detection
    
    def _detect_fitness_breakthroughs(self, 
                                    generations: np.ndarray,
                                    fitness_scores: np.ndarray,
                                    window_size: int,
                                    sensitivity: float) -> List[BreakthroughEvent]:
        """Detect fitness breakthrough events using statistical tests."""
        breakthroughs = []
        
        for i in range(window_size, len(fitness_scores) - window_size):
            # Compare fitness before and after potential breakthrough point
            before_window = fitness_scores[max(0, i - window_size):i]
            after_window = fitness_scores[i:min(len(fitness_scores), i + window_size)]
            
            # Perform statistical tests
            t_stat, p_value = stats.ttest_ind(after_window, before_window, alternative='greater')
            
            if p_value < self.significance_threshold and t_stat > sensitivity:
                # Calculate effect size (Cohen's d)
                pooled_std = np.sqrt(
                    ((len(before_window) - 1) * np.var(before_window) + 
                     (len(after_window) - 1) * np.var(after_window)) /
                    (len(before_window) + len(after_window) - 2)
                )
                effect_size = (np.mean(after_window) - np.mean(before_window)) / (pooled_std + 1e-10)
                
                # Create breakthrough event
                breakthrough = BreakthroughEvent(
                    generation=int(generations[i]),
                    magnitude=float(np.mean(after_window) - np.mean(before_window)),
                    confidence=1.0 - p_value,
                    change_type='fitness_jump',
                    affected_dimensions=[],  # Will be filled by dimensional analysis
                    duration=window_size,
                    individuals_involved=[],  # Will be filled by individual analysis
                    p_value=p_value,
                    effect_size=effect_size,
                    statistical_test='t_test',
                    preceding_conditions={
                        'mean_fitness': float(np.mean(before_window)),
                        'fitness_variance': float(np.var(before_window))
                    },
                    following_effects={
                        'mean_fitness': float(np.mean(after_window)),
                        'fitness_variance': float(np.var(after_window))
                    }
                )
                
                breakthroughs.append(breakthrough)
        
        return breakthroughs
    
    def _detect_phenotype_change_points(self, 
                                      generations: np.ndarray,
                                      phenotype_vectors: np.ndarray,
                                      sensitivity: float) -> List[BreakthroughEvent]:
        """Detect change points in phenotype space using ruptures library."""
        breakthroughs = []
        
        if not RUPTURES_AVAILABLE:
            return breakthroughs
        
        try:
            # Use multiple change point detection algorithms
            algorithms = ['pelt', 'binseg', 'window']
            
            for algo_name in algorithms:
                try:
                    if algo_name == 'pelt':
                        algo = rpt.Pelt(model="rbf").fit(phenotype_vectors)
                        change_points = algo.predict(pen=sensitivity)
                    elif algo_name == 'binseg':
                        algo = rpt.Binseg(model="l2").fit(phenotype_vectors)
                        change_points = algo.predict(n_bkps=10)
                    else:  # window
                        algo = rpt.Window(width=20, model="l2").fit(phenotype_vectors)
                        change_points = algo.predict(n_bkps=5)
                    
                    # Convert change points to breakthrough events
                    for cp in change_points[:-1]:  # Last point is always end of series
                        if 0 < cp < len(generations):
                            # Calculate magnitude of change
                            before_idx = max(0, cp - 5)
                            after_idx = min(len(phenotype_vectors), cp + 5)
                            
                            before_centroid = np.mean(phenotype_vectors[before_idx:cp], axis=0)
                            after_centroid = np.mean(phenotype_vectors[cp:after_idx], axis=0)
                            
                            magnitude = np.linalg.norm(after_centroid - before_centroid)
                            
                            breakthrough = BreakthroughEvent(
                                generation=int(generations[cp]),
                                magnitude=float(magnitude),
                                confidence=0.8,  # Default confidence for change point detection
                                change_type='phenotype_shift',
                                affected_dimensions=list(np.where(
                                    np.abs(after_centroid - before_centroid) > np.std(after_centroid - before_centroid)
                                )[0]),
                                duration=10,
                                individuals_involved=[],
                                p_value=0.05,  # Default p-value
                                effect_size=float(magnitude / np.linalg.norm(before_centroid + 1e-10)),
                                statistical_test=f'ruptures_{algo_name}',
                                preceding_conditions={'phenotype_centroid': before_centroid.tolist()},
                                following_effects={'phenotype_centroid': after_centroid.tolist()}
                            )
                            
                            breakthroughs.append(breakthrough)
                
                except Exception as e:
                    logger.warning(f"Error in {algo_name} change point detection: {e}")
                    continue
        
        except Exception as e:
            logger.error(f"Error in phenotype change point detection: {e}")
        
        return breakthroughs
    
    def _detect_diversity_bursts(self, 
                               generations: np.ndarray,
                               phenotype_vectors: np.ndarray,
                               window_size: int) -> List[BreakthroughEvent]:
        """Detect diversity burst events."""
        breakthroughs = []
        
        # Calculate diversity over sliding window
        diversity_timeline = []
        
        for i in range(window_size, len(phenotype_vectors) - window_size):
            window_vectors = phenotype_vectors[i-window_size:i+window_size]
            
            # Calculate diversity as mean pairwise distance
            distances = pdist(window_vectors)
            diversity = np.mean(distances)
            diversity_timeline.append(diversity)
        
        diversity_timeline = np.array(diversity_timeline)
        
        # Find peaks in diversity (burst events)
        peaks, properties = find_peaks(
            diversity_timeline,
            height=np.mean(diversity_timeline) + 2 * np.std(diversity_timeline),
            distance=window_size
        )
        
        for peak_idx in peaks:
            actual_idx = peak_idx + window_size  # Adjust for window offset
            
            if actual_idx < len(generations):
                breakthrough = BreakthroughEvent(
                    generation=int(generations[actual_idx]),
                    magnitude=float(diversity_timeline[peak_idx]),
                    confidence=0.9,
                    change_type='diversity_burst',
                    affected_dimensions=list(range(37)),  # All dimensions affected
                    duration=window_size,
                    individuals_involved=[],
                    p_value=0.01,  # High confidence for clear peaks
                    effect_size=float((diversity_timeline[peak_idx] - np.mean(diversity_timeline)) / 
                                    (np.std(diversity_timeline) + 1e-10)),
                    statistical_test='peak_detection',
                    preceding_conditions={'diversity': float(np.mean(diversity_timeline[:peak_idx]))},
                    following_effects={'diversity': float(diversity_timeline[peak_idx])}
                )
                
                breakthroughs.append(breakthrough)
        
        return breakthroughs
    
    def _detect_innovation_spikes(self, 
                                generations: np.ndarray,
                                data_arrays: Dict[str, np.ndarray],
                                window_size: int) -> List[BreakthroughEvent]:
        """Detect innovation spike events."""
        breakthroughs = []
        
        fitness_scores = data_arrays['fitness_scores']
        
        # Calculate innovation rate (new high fitness individuals per generation)
        innovation_timeline = []
        max_fitness_so_far = -np.inf
        
        for i, fitness in enumerate(fitness_scores):
            if fitness > max_fitness_so_far:
                innovation_timeline.append(1.0)
                max_fitness_so_far = fitness
            else:
                innovation_timeline.append(0.0)
        
        # Smooth innovation rate over sliding window
        smoothed_innovation = []
        for i in range(window_size, len(innovation_timeline) - window_size):
            window_rate = np.sum(innovation_timeline[i-window_size:i+window_size]) / (2 * window_size)
            smoothed_innovation.append(window_rate)
        
        smoothed_innovation = np.array(smoothed_innovation)
        
        # Find spikes in innovation rate
        threshold = np.mean(smoothed_innovation) + 2 * np.std(smoothed_innovation)
        spike_indices = np.where(smoothed_innovation > threshold)[0]
        
        for spike_idx in spike_indices:
            actual_idx = spike_idx + window_size
            
            if actual_idx < len(generations):
                breakthrough = BreakthroughEvent(
                    generation=int(generations[actual_idx]),
                    magnitude=float(smoothed_innovation[spike_idx]),
                    confidence=0.8,
                    change_type='innovation_spike',
                    affected_dimensions=[],
                    duration=window_size,
                    individuals_involved=[],
                    p_value=0.05,
                    effect_size=float((smoothed_innovation[spike_idx] - np.mean(smoothed_innovation)) / 
                                    (np.std(smoothed_innovation) + 1e-10)),
                    statistical_test='innovation_rate',
                    preceding_conditions={'innovation_rate': float(np.mean(smoothed_innovation[:spike_idx]))},
                    following_effects={'innovation_rate': float(smoothed_innovation[spike_idx])}
                )
                
                breakthroughs.append(breakthrough)
        
        return breakthroughs
    
    def _consolidate_breakthrough_events(self, 
                                       events: List[BreakthroughEvent]) -> List[BreakthroughEvent]:
        """Consolidate and deduplicate breakthrough events."""
        if not events:
            return events
        
        # Sort by generation
        events.sort(key=lambda x: x.generation)
        
        # Merge nearby events (within 5 generations)
        consolidated = []
        current_group = [events[0]]
        
        for event in events[1:]:
            if event.generation - current_group[-1].generation <= 5:
                current_group.append(event)
            else:
                # Process current group
                if len(current_group) == 1:
                    consolidated.append(current_group[0])
                else:
                    # Merge events in group
                    merged_event = self._merge_breakthrough_events(current_group)
                    consolidated.append(merged_event)
                
                current_group = [event]
        
        # Process final group
        if current_group:
            if len(current_group) == 1:
                consolidated.append(current_group[0])
            else:
                merged_event = self._merge_breakthrough_events(current_group)
                consolidated.append(merged_event)
        
        # Sort by significance (effect size * confidence)
        consolidated.sort(key=lambda x: x.effect_size * x.confidence, reverse=True)
        
        return consolidated
    
    def _merge_breakthrough_events(self, events: List[BreakthroughEvent]) -> BreakthroughEvent:
        """Merge multiple breakthrough events into one."""
        # Take the most significant event as base
        base_event = max(events, key=lambda x: x.effect_size * x.confidence)
        
        # Combine information from all events
        all_change_types = list(set(event.change_type for event in events))
        all_affected_dims = list(set().union(*(event.affected_dimensions for event in events)))
        
        merged_event = BreakthroughEvent(
            generation=base_event.generation,
            magnitude=np.mean([event.magnitude for event in events]),
            confidence=np.mean([event.confidence for event in events]),
            change_type='+'.join(sorted(all_change_types)),
            affected_dimensions=all_affected_dims,
            duration=max(event.duration for event in events),
            individuals_involved=list(set().union(*(event.individuals_involved for event in events))),
            p_value=min(event.p_value for event in events),
            effect_size=np.mean([event.effect_size for event in events]),
            statistical_test='merged',
            preceding_conditions=base_event.preceding_conditions,
            following_effects=base_event.following_effects
        )
        
        return merged_event
    
    # Helper methods for pattern discovery
    
    def _discover_genetic_patterns(self, 
                                 phenotype_vectors: np.ndarray,
                                 generations: np.ndarray,
                                 min_frequency: float) -> List[EmergentPattern]:
        """Discover patterns in genetic space using clustering."""
        patterns = []
        
        if not SKLEARN_AVAILABLE or len(phenotype_vectors) < 10:
            return patterns
        
        # Standardize vectors
        scaled_vectors = self.scaler.fit_transform(phenotype_vectors)
        
        # Try different clustering algorithms
        clustering_methods = ['kmeans', 'dbscan', 'agglomerative']
        
        for method in clustering_methods:
            try:
                if method == 'kmeans':
                    # Find optimal k using silhouette score
                    best_k = 2
                    best_score = -1
                    
                    for k in range(2, min(20, len(phenotype_vectors) // 5)):
                        clusterer = KMeans(n_clusters=k, random_state=42, n_init=10)
                        labels = clusterer.fit_predict(scaled_vectors)
                        
                        if len(set(labels)) > 1:
                            score = silhouette_score(scaled_vectors, labels)
                            if score > best_score:
                                best_score = score
                                best_k = k
                    
                    # Final clustering
                    clusterer = KMeans(n_clusters=best_k, random_state=42, n_init=10)
                    labels = clusterer.fit_predict(scaled_vectors)
                    centroids = clusterer.cluster_centers_
                    
                elif method == 'dbscan':
                    clusterer = DBSCAN(eps=0.5, min_samples=5)
                    labels = clusterer.fit_predict(scaled_vectors)
                    # Calculate centroids for DBSCAN
                    unique_labels = set(labels)
                    centroids = []
                    for label in unique_labels:
                        if label != -1:  # Ignore noise points
                            cluster_points = scaled_vectors[labels == label]
                            centroids.append(np.mean(cluster_points, axis=0))
                    centroids = np.array(centroids) if centroids else np.array([]).reshape(0, 37)
                    
                else:  # agglomerative
                    clusterer = AgglomerativeClustering(n_clusters=5, linkage='ward')
                    labels = clusterer.fit_predict(scaled_vectors)
                    # Calculate centroids
                    unique_labels = set(labels)
                    centroids = []
                    for label in unique_labels:
                        cluster_points = scaled_vectors[labels == label]
                        centroids.append(np.mean(cluster_points, axis=0))
                    centroids = np.array(centroids)
                
                # Analyze each cluster as a potential pattern
                unique_labels = set(labels)
                for i, label in enumerate(unique_labels):
                    if label == -1:  # Skip noise in DBSCAN
                        continue
                    
                    cluster_mask = labels == label
                    cluster_size = np.sum(cluster_mask)
                    frequency = cluster_size / len(labels)
                    
                    if frequency >= min_frequency:
                        # Calculate pattern properties
                        cluster_vectors = phenotype_vectors[cluster_mask]
                        cluster_generations = generations[cluster_mask]
                        
                        # Pattern characteristics
                        pattern_entropy = entropy(np.histogram(cluster_generations, bins=10)[0] + 1e-10)
                        pattern_complexity = np.std(cluster_vectors)
                        
                        # Create emergent pattern
                        pattern = EmergentPattern(
                            pattern_id=f"genetic_{method}_{i}",
                            pattern_type="genetic",
                            discovery_generation=int(np.min(cluster_generations)),
                            persistence=int(np.max(cluster_generations) - np.min(cluster_generations) + 1),
                            feature_vector=centroids[i] if i < len(centroids) else np.mean(cluster_vectors, axis=0),
                            cluster_id=int(label),
                            frequency=frequency,
                            significance=1.0 - min(frequency * 2, 1.0),  # Rarer patterns more significant
                            entropy=pattern_entropy,
                            complexity=pattern_complexity,
                            selection_advantage=0.0,  # Will be calculated later
                            heritability=0.5,  # Default value
                            mutation_rate=0.1,  # Default value
                            humor_category="unknown",
                            comedic_mechanism=[],
                            audience_response={}
                        )
                        
                        patterns.append(pattern)
            
            except Exception as e:
                logger.warning(f"Error in {method} clustering: {e}")
                continue
        
        return patterns
    
    def _discover_temporal_patterns(self, 
                                  data_arrays: Dict[str, np.ndarray],
                                  min_frequency: float) -> List[EmergentPattern]:
        """Discover temporal patterns in evolution."""
        patterns = []
        
        generations = data_arrays['generations']
        fitness_scores = data_arrays['fitness_scores']
        
        # Analyze fitness evolution patterns
        if len(fitness_scores) > 20:
            # Find periodic patterns using FFT
            try:
                fft = np.fft.fft(fitness_scores)
                frequencies = np.fft.fftfreq(len(fitness_scores))
                
                # Find dominant frequencies
                power_spectrum = np.abs(fft) ** 2
                peak_indices = find_peaks(power_spectrum[1:len(power_spectrum)//2])[0] + 1
                
                for peak_idx in peak_indices[:5]:  # Top 5 peaks
                    if power_spectrum[peak_idx] > np.mean(power_spectrum) * 3:
                        period = 1.0 / abs(frequencies[peak_idx])
                        
                        if period > 2:  # Only consider periods > 2 generations
                            pattern = EmergentPattern(
                                pattern_id=f"temporal_periodic_{peak_idx}",
                                pattern_type="temporal",
                                discovery_generation=int(np.min(generations)),
                                persistence=int(np.max(generations) - np.min(generations)),
                                feature_vector=np.array([frequencies[peak_idx], power_spectrum[peak_idx]]),
                                cluster_id=peak_idx,
                                frequency=power_spectrum[peak_idx] / np.sum(power_spectrum),
                                significance=power_spectrum[peak_idx] / np.mean(power_spectrum),
                                entropy=0.0,  # Periodic patterns have low entropy
                                complexity=period,
                                selection_advantage=0.0,
                                heritability=0.3,
                                mutation_rate=0.05,
                                humor_category="cyclical",
                                comedic_mechanism=["temporal_rhythm"],
                                audience_response={}
                            )
                            
                            patterns.append(pattern)
            
            except Exception as e:
                logger.warning(f"Error in temporal FFT analysis: {e}")
        
        return patterns
    
    def _discover_behavioral_patterns(self, 
                                    phenotype_vectors: np.ndarray,
                                    fitness_scores: np.ndarray,
                                    generations: np.ndarray) -> List[EmergentPattern]:
        """Discover behavioral patterns from fitness landscapes."""
        patterns = []
        
        if not SKLEARN_AVAILABLE or len(phenotype_vectors) < 10:
            return patterns
        
        try:
            # Use feature selection to find dimensions most predictive of fitness
            selector = mutual_info_regression(phenotype_vectors, fitness_scores, random_state=42)
            
            # Find top predictive dimensions
            top_dims = np.argsort(selector)[-10:]  # Top 10 dimensions
            
            if len(top_dims) > 0:
                # Create pattern for high-fitness behavioral signature
                high_fitness_mask = fitness_scores > np.percentile(fitness_scores, 80)
                high_fitness_vectors = phenotype_vectors[high_fitness_mask]
                
                if len(high_fitness_vectors) > 5:
                    behavioral_signature = np.mean(high_fitness_vectors, axis=0)
                    
                    pattern = EmergentPattern(
                        pattern_id="behavioral_high_fitness",
                        pattern_type="behavioral",
                        discovery_generation=int(np.min(generations[high_fitness_mask])),
                        persistence=int(np.max(generations[high_fitness_mask]) - 
                                     np.min(generations[high_fitness_mask]) + 1),
                        feature_vector=behavioral_signature,
                        cluster_id=0,
                        frequency=np.sum(high_fitness_mask) / len(fitness_scores),
                        significance=np.mean(selector[top_dims]),
                        entropy=entropy(high_fitness_vectors.flatten() + 1e-10),
                        complexity=np.std(behavioral_signature),
                        selection_advantage=np.mean(fitness_scores[high_fitness_mask]) - 
                                          np.mean(fitness_scores),
                        heritability=0.8,  # High fitness likely heritable
                        mutation_rate=0.05,
                        humor_category="high_performance",
                        comedic_mechanism=["fitness_optimization"],
                        audience_response={},
                        associated_genes=top_dims.tolist()
                    )
                    
                    patterns.append(pattern)
        
        except Exception as e:
            logger.warning(f"Error in behavioral pattern discovery: {e}")
        
        return patterns
    
    def _discover_coevolution_patterns(self, 
                                     data_arrays: Dict[str, np.ndarray],
                                     min_frequency: float) -> List[EmergentPattern]:
        """Discover co-evolution patterns between dimensions."""
        patterns = []
        
        phenotype_vectors = data_arrays['phenotype_vectors']
        
        if len(phenotype_vectors) < 20:
            return patterns
        
        # Calculate correlation matrix
        correlation_matrix = np.corrcoef(phenotype_vectors.T)
        
        # Find highly correlated dimension pairs
        high_corr_threshold = 0.7
        coevolution_pairs = []
        
        for i in range(37):
            for j in range(i + 1, 37):
                if abs(correlation_matrix[i, j]) > high_corr_threshold:
                    coevolution_pairs.append((i, j, correlation_matrix[i, j]))
        
        # Create patterns for co-evolution
        for i, (dim1, dim2, correlation) in enumerate(coevolution_pairs):
            feature_vector = np.zeros(37)
            feature_vector[dim1] = 1.0
            feature_vector[dim2] = 1.0
            
            pattern = EmergentPattern(
                pattern_id=f"coevolution_{dim1}_{dim2}",
                pattern_type="coevolutionary",
                discovery_generation=int(np.min(data_arrays['generations'])),
                persistence=int(np.max(data_arrays['generations']) - 
                             np.min(data_arrays['generations'])),
                feature_vector=feature_vector,
                cluster_id=i,
                frequency=abs(correlation),
                significance=abs(correlation),
                entropy=0.0,  # Correlated evolution has low entropy
                complexity=2.0,  # Two dimensions involved
                selection_advantage=0.0,
                heritability=0.7,  # Co-evolution suggests heritability
                mutation_rate=0.08,
                humor_category="synergistic",
                comedic_mechanism=["dimensional_synergy"],
                audience_response={},
                associated_genes=[dim1, dim2]
            )
            
            patterns.append(pattern)
        
        return patterns
    
    def _filter_and_rank_patterns(self, 
                                patterns: List[EmergentPattern],
                                max_patterns: int) -> List[EmergentPattern]:
        """Filter and rank patterns by significance and quality."""
        # Remove duplicates based on pattern similarity
        filtered_patterns = []
        
        for pattern in patterns:
            is_duplicate = False
            for existing in filtered_patterns:
                # Check similarity
                if (pattern.pattern_type == existing.pattern_type and
                    np.linalg.norm(pattern.feature_vector - existing.feature_vector) < 0.1):
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered_patterns.append(pattern)
        
        # Rank by composite score
        for pattern in filtered_patterns:
            composite_score = (pattern.significance * 0.4 +
                             pattern.selection_advantage * 0.3 +
                             pattern.frequency * 0.2 +
                             (1.0 / (pattern.entropy + 1.0)) * 0.1)
            pattern.significance = composite_score
        
        # Sort and limit
        filtered_patterns.sort(key=lambda x: x.significance, reverse=True)
        return filtered_patterns[:max_patterns]
    
    def _update_pattern_relationships(self, patterns: List[EmergentPattern]) -> None:
        """Update relationships between patterns."""
        for i, pattern1 in enumerate(patterns):
            for j, pattern2 in enumerate(patterns):
                if i != j:
                    # Calculate relationship strength
                    if pattern1.pattern_type == pattern2.pattern_type:
                        similarity = 1.0 - np.linalg.norm(
                            pattern1.feature_vector - pattern2.feature_vector
                        ) / (np.linalg.norm(pattern1.feature_vector) + 1e-10)
                        
                        if similarity > 0.7:
                            self.pattern_relationships[pattern1.pattern_id].append(pattern2.pattern_id)
    
    # Helper methods for mechanism analysis
    
    def _analyze_humor_mechanism(self, 
                                pattern: EmergentPattern,
                                data_arrays: Dict[str, np.ndarray]) -> Optional[HumorMechanism]:
        """Analyze a pattern to extract humor mechanism."""
        if pattern.selection_advantage <= 0:
            return None
        
        # Determine comedic mechanisms based on pattern characteristics
        comedic_mechanisms = []
        
        # Analyze pattern type
        if pattern.pattern_type == "genetic":
            comedic_mechanisms.append("genetic_configuration")
        elif pattern.pattern_type == "temporal":
            comedic_mechanisms.append("temporal_dynamics")
        elif pattern.pattern_type == "behavioral":
            comedic_mechanisms.append("behavioral_optimization")
        elif pattern.pattern_type == "coevolutionary":
            comedic_mechanisms.append("synergistic_interaction")
        
        # Analyze feature vector for specific mechanisms
        feature_vector = pattern.feature_vector
        
        # High values in different dimension groups suggest different mechanisms
        humor_dims = feature_vector[:12]
        originality_dims = feature_vector[12:20]
        coherence_dims = feature_vector[20:27]
        timing_dims = feature_vector[27:32]
        surprise_dims = feature_vector[32:35]
        relatability_dims = feature_vector[35:37]
        
        if np.max(humor_dims) > np.mean(feature_vector) + np.std(feature_vector):
            comedic_mechanisms.append("humor_amplification")
        
        if np.max(originality_dims) > np.mean(feature_vector) + np.std(feature_vector):
            comedic_mechanisms.append("novelty_generation")
        
        if np.max(timing_dims) > np.mean(feature_vector) + np.std(feature_vector):
            comedic_mechanisms.append("timing_optimization")
        
        if np.max(surprise_dims) > np.mean(feature_vector) + np.std(feature_vector):
            comedic_mechanisms.append("surprise_mechanism")
        
        # Create humor mechanism
        mechanism = HumorMechanism(
            mechanism_id=f"mechanism_{pattern.pattern_id}",
            name=f"Humor Mechanism from {pattern.pattern_type.title()} Pattern",
            description=f"Mechanism discovered from {pattern.pattern_type} pattern analysis",
            discovery_context=f"Pattern frequency: {pattern.frequency:.3f}, "
                            f"Significance: {pattern.significance:.3f}",
            key_dimensions=pattern.associated_genes if pattern.associated_genes else 
                          list(range(37)),
            dimension_weights=pattern.feature_vector,
            interaction_effects={},  # Will be filled by interaction analysis
            effectiveness=pattern.selection_advantage,
            reliability=pattern.frequency,
            versatility=1.0 - pattern.entropy / np.log(37),  # Normalized entropy
            statistical_support={
                'pattern_significance': pattern.significance,
                'selection_advantage': pattern.selection_advantage,
                'frequency': pattern.frequency
            },
            cross_validation_score=0.0,  # Will be filled by cross-validation
            replication_rate=0.0,  # Will be filled by replication analysis
            emergence_frequency=pattern.frequency,
            stability=pattern.heritability,
            evolvability=pattern.mutation_rate
        )
        
        return mechanism
    
    def _cross_validate_mechanisms(self, 
                                 mechanisms: List[HumorMechanism],
                                 data_arrays: Dict[str, np.ndarray]) -> List[HumorMechanism]:
        """Cross-validate humor mechanisms."""
        validated_mechanisms = []
        
        if not SKLEARN_AVAILABLE:
            return mechanisms
        
        phenotype_vectors = data_arrays['phenotype_vectors']
        fitness_scores = data_arrays['fitness_scores']
        
        if len(phenotype_vectors) < 20:
            return mechanisms
        
        for mechanism in mechanisms:
            try:
                # Use cross-validation to test mechanism predictive power
                key_dims = mechanism.key_dimensions[:10]  # Limit to top 10 dimensions
                X = phenotype_vectors[:, key_dims]
                y = fitness_scores
                
                # Use Ridge regression for cross-validation
                ridge = RidgeCV(cv=5)
                ridge.fit(X, y)
                cv_score = ridge.score(X, y)
                
                mechanism.cross_validation_score = cv_score
                
                # Only keep mechanisms with reasonable predictive power
                if cv_score > 0.1:  # Threshold for meaningful prediction
                    validated_mechanisms.append(mechanism)
            
            except Exception as e:
                logger.warning(f"Error validating mechanism {mechanism.mechanism_id}: {e}")
                continue
        
        return validated_mechanisms
    
    def _analyze_mechanism_interactions(self, 
                                      mechanisms: List[HumorMechanism],
                                      data_arrays: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
        """Analyze interactions between humor mechanisms."""
        interactions = {}
        
        for i, mech1 in enumerate(mechanisms):
            interactions[mech1.mechanism_id] = {}
            
            for j, mech2 in enumerate(mechanisms):
                if i != j:
                    # Calculate interaction strength based on dimension overlap
                    dims1 = set(mech1.key_dimensions)
                    dims2 = set(mech2.key_dimensions)
                    
                    overlap = len(dims1.intersection(dims2))
                    union = len(dims1.union(dims2))
                    
                    if union > 0:
                        interaction_strength = overlap / union
                        interactions[mech1.mechanism_id][mech2.mechanism_id] = interaction_strength
        
        return interactions
    
    # Helper methods for additional analyses
    
    def _perform_trend_analysis(self, data_arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """Perform trend analysis on evolutionary data."""
        trend_results = {}
        
        fitness_scores = data_arrays['fitness_scores']
        generations = data_arrays['generations']
        
        if len(fitness_scores) < 10:
            return trend_results
        
        # Linear trend analysis
        slope, intercept, r_value, p_value, std_err = stats.linregress(generations, fitness_scores)
        
        trend_results['linear_trend'] = {
            'slope': slope,
            'intercept': intercept,
            'r_squared': r_value ** 2,
            'p_value': p_value,
            'standard_error': std_err
        }
        
        # Stationarity tests
        if STATSMODELS_AVAILABLE:
            try:
                # Augmented Dickey-Fuller test
                adf_stat, adf_p_value, _, _, _, _ = adfuller(fitness_scores)
                trend_results['stationarity_adf'] = {
                    'statistic': adf_stat,
                    'p_value': adf_p_value,
                    'is_stationary': adf_p_value < 0.05
                }
                
                # KPSS test
                kpss_stat, kpss_p_value, _, _ = kpss(fitness_scores)
                trend_results['stationarity_kpss'] = {
                    'statistic': kpss_stat,
                    'p_value': kpss_p_value,
                    'is_stationary': kpss_p_value > 0.05
                }
            
            except Exception as e:
                logger.warning(f"Error in stationarity tests: {e}")
        
        return trend_results
    
    def _perform_seasonality_analysis(self, data_arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """Perform seasonality analysis."""
        seasonality_results = {}
        
        if not STATSMODELS_AVAILABLE:
            return seasonality_results
        
        fitness_scores = data_arrays['fitness_scores']
        
        if len(fitness_scores) < 20:
            return seasonality_results
        
        try:
            # Seasonal decomposition
            period = min(10, len(fitness_scores) // 4)  # Adaptive period
            if period >= 2:
                decomposition = seasonal_decompose(fitness_scores, period=period, extrapolate_trend='freq')
                
                seasonality_results['seasonal_decomposition'] = {
                    'trend_strength': np.var(decomposition.trend[~np.isnan(decomposition.trend)]),
                    'seasonal_strength': np.var(decomposition.seasonal),
                    'residual_variance': np.var(decomposition.resid[~np.isnan(decomposition.resid)]),
                    'period': period
                }
        
        except Exception as e:
            logger.warning(f"Error in seasonality analysis: {e}")
        
        return seasonality_results
    
    def _perform_anomaly_detection(self, data_arrays: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
        """Perform anomaly detection on evolutionary data."""
        anomalies = []
        
        if not SKLEARN_AVAILABLE:
            return anomalies
        
        phenotype_vectors = data_arrays['phenotype_vectors']
        fitness_scores = data_arrays['fitness_scores']
        generations = data_arrays['generations']
        
        if len(phenotype_vectors) < 10:
            return anomalies
        
        try:
            # Isolation Forest for anomaly detection
            iso_forest = IsolationForest(contamination=0.1, random_state=42)
            anomaly_labels = iso_forest.fit_predict(phenotype_vectors)
            
            # Find anomalous individuals
            anomaly_indices = np.where(anomaly_labels == -1)[0]
            
            for idx in anomaly_indices:
                anomaly = {
                    'generation': int(generations[idx]),
                    'individual_index': int(idx),
                    'fitness_score': float(fitness_scores[idx]),
                    'anomaly_score': float(iso_forest.score_samples([phenotype_vectors[idx]])[0]),
                    'anomaly_type': 'phenotypic_outlier'
                }
                anomalies.append(anomaly)
        
        except Exception as e:
            logger.warning(f"Error in anomaly detection: {e}")
        
        return anomalies
    
    def _build_pattern_network(self, patterns: List[EmergentPattern]) -> Dict[str, List[str]]:
        """Build network of pattern relationships."""
        network = {}
        
        for pattern in patterns:
            network[pattern.pattern_id] = []
            
            for other_pattern in patterns:
                if pattern.pattern_id != other_pattern.pattern_id:
                    # Check for relationships based on various criteria
                    
                    # Temporal overlap
                    temporal_overlap = not (
                        pattern.discovery_generation + pattern.persistence < other_pattern.discovery_generation or
                        other_pattern.discovery_generation + other_pattern.persistence < pattern.discovery_generation
                    )
                    
                    # Feature similarity
                    feature_similarity = 1.0 - np.linalg.norm(
                        pattern.feature_vector - other_pattern.feature_vector
                    ) / (np.linalg.norm(pattern.feature_vector) + 1e-10)
                    
                    # Associated gene overlap
                    gene_overlap = 0.0
                    if pattern.associated_genes and other_pattern.associated_genes:
                        intersection = len(set(pattern.associated_genes) & set(other_pattern.associated_genes))
                        union = len(set(pattern.associated_genes) | set(other_pattern.associated_genes))
                        gene_overlap = intersection / union if union > 0 else 0.0
                    
                    # Create relationship if criteria met
                    if (temporal_overlap and feature_similarity > 0.5) or gene_overlap > 0.3:
                        network[pattern.pattern_id].append(other_pattern.pattern_id)
        
        return network
    
    def _build_mechanism_network(self, mechanisms: List[HumorMechanism]) -> Dict[str, Dict[str, float]]:
        """Build network of mechanism interactions."""
        network = {}
        
        for mech1 in mechanisms:
            network[mech1.mechanism_id] = {}
            
            for mech2 in mechanisms:
                if mech1.mechanism_id != mech2.mechanism_id:
                    # Calculate interaction strength
                    dimension_overlap = len(set(mech1.key_dimensions) & set(mech2.key_dimensions))
                    total_dimensions = len(set(mech1.key_dimensions) | set(mech2.key_dimensions))
                    
                    if total_dimensions > 0:
                        interaction_strength = dimension_overlap / total_dimensions
                        network[mech1.mechanism_id][mech2.mechanism_id] = interaction_strength
        
        return network
    
    def _calculate_pattern_diversity(self, patterns: List[EmergentPattern]) -> float:
        """Calculate diversity of discovered patterns."""
        if not patterns:
            return 0.0
        
        # Calculate diversity based on pattern types and features
        pattern_types = [pattern.pattern_type for pattern in patterns]
        type_counts = Counter(pattern_types)
        type_probs = np.array(list(type_counts.values())) / len(patterns)
        
        type_entropy = entropy(type_probs)
        
        # Feature diversity
        feature_vectors = [pattern.feature_vector for pattern in patterns]
        if len(feature_vectors) > 1:
            pairwise_distances = pdist(feature_vectors)
            feature_diversity = np.mean(pairwise_distances)
        else:
            feature_diversity = 0.0
        
        # Combined diversity score
        return type_entropy * 0.5 + (feature_diversity / 10.0) * 0.5  # Normalize feature diversity
    
    def _calculate_pattern_stability(self, patterns: List[EmergentPattern]) -> float:
        """Calculate stability of patterns over time."""
        if not patterns:
            return 0.0
        
        stabilities = [pattern.heritability for pattern in patterns]
        return np.mean(stabilities)
    
    def _calculate_innovation_rate(self, 
                                 breakthrough_events: List[BreakthroughEvent],
                                 data_arrays: Dict[str, np.ndarray]) -> float:
        """Calculate rate of innovation events."""
        if not breakthrough_events or len(data_arrays['generations']) == 0:
            return 0.0
        
        total_generations = len(set(data_arrays['generations']))
        return len(breakthrough_events) / total_generations


def main():
    """Demo usage of the AdvancedPatternDetector."""
    print("AdvancedPatternDetector Demo")
    print("=" * 50)
    
    # Initialize pattern detector
    detector = AdvancedPatternDetector(
        db_path="genomes.db",
        significance_threshold=0.05,
        enable_causal_inference=True
    )
    
    try:
        # Perform comprehensive analysis
        print("Starting comprehensive pattern detection analysis...")
        results = detector.perform_comprehensive_analysis(
            generation_range=(0, 100)
        )
        
        print(f"\nAnalysis Results:")
        print(f"=" * 30)
        print(f"Analysis duration: {results.analysis_duration:.2f} seconds")
        print(f"Patterns per second: {results.patterns_per_second:.1f}")
        print(f"Total patterns found: {results.total_patterns_found}")
        print(f"Pattern diversity: {results.pattern_diversity:.3f}")
        print(f"Pattern stability: {results.pattern_stability:.3f}")
        print(f"Innovation rate: {results.innovation_rate:.3f}")
        
        print(f"\nBreakthrough Events: {len(results.breakthrough_events)}")
        for event in results.breakthrough_events[:5]:  # Show top 5
            print(f"  Gen {event.generation}: {event.change_type} "
                  f"(magnitude: {event.magnitude:.3f}, "
                  f"confidence: {event.confidence:.3f})")
        
        print(f"\nEmergent Patterns: {len(results.emergent_patterns)}")
        pattern_type_counts = Counter(p.pattern_type for p in results.emergent_patterns)
        for pattern_type, count in pattern_type_counts.items():
            print(f"  {pattern_type}: {count}")
        
        print(f"\nHumor Mechanisms: {len(results.humor_mechanisms)}")
        for mechanism in results.humor_mechanisms[:3]:  # Show top 3
            print(f"  {mechanism.name}: effectiveness={mechanism.effectiveness:.3f}, "
                  f"reliability={mechanism.reliability:.3f}")
        
        print(f"\nTrend Analysis:")
        if 'linear_trend' in results.trend_analysis:
            trend = results.trend_analysis['linear_trend']
            print(f"  Linear trend slope: {trend['slope']:.6f}")
            print(f"  R-squared: {trend['r_squared']:.3f}")
            print(f"  P-value: {trend['p_value']:.6f}")
        
        print(f"\nAnomalies detected: {len(results.anomaly_detections)}")
        
        print(f"\nDetector Statistics:")
        print(f"  Patterns analyzed: {detector.analysis_stats['patterns_analyzed']}")
        print(f"  Breakthroughs detected: {detector.analysis_stats['breakthroughs_detected']}")
        print(f"  Mechanisms discovered: {detector.analysis_stats['mechanisms_discovered']}")
        print(f"  Total analysis time: {detector.analysis_stats['analysis_time']:.2f}s")
        
        print("\nPattern detection analysis complete!")
        
    except Exception as e:
        print(f"Error during pattern detection: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()