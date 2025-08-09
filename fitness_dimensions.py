"""
37-Dimensional Humor Fitness Architecture
=========================================

This module defines the complete fitness landscape for evolutionary joke generation,
mapping all 37 dimensions of comedy effectiveness with precise mathematical formulations.

Each dimension is quantified on a [0,1] scale with specific weighting factors
that reflect audience psychology and comedy theory research.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from enum import Enum


class DimensionCategory(Enum):
    STRUCTURAL = "structural"
    LINGUISTIC = "linguistic" 
    COGNITIVE = "cognitive"
    EMOTIONAL = "emotional"
    CULTURAL = "cultural"
    TEMPORAL = "temporal"
    META = "meta"


@dataclass
class FitnessDimension:
    """Represents a single humor fitness dimension with measurement criteria."""
    name: str
    category: DimensionCategory
    weight: float  # 0.0-1.0, importance in overall fitness
    description: str
    measurement_formula: str
    optimal_range: Tuple[float, float]  # (min, max) for best humor effect
    interaction_coefficients: Dict[str, float] = field(default_factory=dict)
    

class HumorFitnessSpace:
    """Complete 37-dimensional humor fitness architecture."""
    
    def __init__(self):
        self.dimensions = self._initialize_dimensions()
        self.category_weights = self._initialize_category_weights()
        self.interaction_matrix = self._build_interaction_matrix()
    
    def _initialize_dimensions(self) -> Dict[str, FitnessDimension]:
        """Define all 37 humor fitness dimensions with precise specifications."""
        
        dimensions = {}
        
        # STRUCTURAL DIMENSIONS (5)
        dimensions['setup_complexity'] = FitnessDimension(
            name="Setup Complexity",
            category=DimensionCategory.STRUCTURAL,
            weight=0.85,
            description="Architectural sophistication of joke premise establishment",
            measurement_formula="(premise_depth * information_density) / cognitive_overhead",
            optimal_range=(0.4, 0.7),
            interaction_coefficients={'punchline_impact': 0.3, 'cognitive_load_balance': -0.2}
        )
        
        dimensions['punchline_impact'] = FitnessDimension(
            name="Punchline Impact",
            category=DimensionCategory.STRUCTURAL,
            weight=0.95,
            description="Force and effectiveness of comedic revelation/twist",
            measurement_formula="surprise_magnitude * (relevance_to_setup ** 2)",
            optimal_range=(0.6, 0.95),
            interaction_coefficients={'expectation_violation': 0.4, 'surprise_intensity': 0.35}
        )
        
        dimensions['narrative_coherence'] = FitnessDimension(
            name="Narrative Coherence",
            category=DimensionCategory.STRUCTURAL,
            weight=0.7,
            description="Logical consistency and flow within joke structure",
            measurement_formula="story_logic_score * (1 - contradictions/total_elements)",
            optimal_range=(0.5, 0.9),
            interaction_coefficients={'structural_surprise': -0.15, 'build_effectiveness': 0.25}
        )
        
        dimensions['callback_density'] = FitnessDimension(
            name="Callback Density",
            category=DimensionCategory.STRUCTURAL,
            weight=0.6,
            description="Frequency and effectiveness of self-referential elements",
            measurement_formula="successful_callbacks / (total_runtime * complexity_penalty)",
            optimal_range=(0.1, 0.4),
            interaction_coefficients={'memetic_potential': 0.3, 'quotability': 0.25}
        )
        
        dimensions['structural_surprise'] = FitnessDimension(
            name="Structural Surprise",
            category=DimensionCategory.STRUCTURAL,
            weight=0.75,
            description="Unexpected elements in joke architecture itself",
            measurement_formula="format_deviation * (effectiveness / familiarity_penalty)",
            optimal_range=(0.2, 0.8),
            interaction_coefficients={'originality_score': 0.4, 'genre_conformity': -0.6}
        )
        
        # LINGUISTIC DIMENSIONS (5)
        dimensions['wordplay_sophistication'] = FitnessDimension(
            name="Wordplay Sophistication",
            category=DimensionCategory.LINGUISTIC,
            weight=0.65,
            description="Complexity and cleverness of linguistic manipulation",
            measurement_formula="linguistic_layers * wit_factor / accessibility_cost",
            optimal_range=(0.3, 0.8),
            interaction_coefficients={'semantic_ambiguity': 0.35, 'cognitive_load_balance': -0.2}
        )
        
        dimensions['phonetic_humor'] = FitnessDimension(
            name="Phonetic Humor",
            category=DimensionCategory.LINGUISTIC,
            weight=0.55,
            description="Sound-based comedy through rhythm, rhyme, alliteration",
            measurement_formula="sound_pattern_strength * (delivery_enhancement + memorability)",
            optimal_range=(0.0, 0.6),
            interaction_coefficients={'rhythm_quality': 0.4, 'quotability': 0.2}
        )
        
        dimensions['semantic_ambiguity'] = FitnessDimension(
            name="Semantic Ambiguity",
            category=DimensionCategory.LINGUISTIC,
            weight=0.7,
            description="Multiple meaning layers that create humor through confusion",
            measurement_formula="meaning_multiplicity * resolution_satisfaction",
            optimal_range=(0.2, 0.7),
            interaction_coefficients={'incongruity_resolution': 0.45, 'wordplay_sophistication': 0.35}
        )
        
        dimensions['register_shifting'] = FitnessDimension(
            name="Register Shifting",
            category=DimensionCategory.LINGUISTIC,
            weight=0.6,
            description="Comedy from unexpected changes in language formality/style",
            measurement_formula="register_contrast * (timing_precision * context_appropriateness)",
            optimal_range=(0.1, 0.8),
            interaction_coefficients={'cultural_specificity': 0.25, 'surprise_intensity': 0.3}
        )
        
        dimensions['linguistic_economy'] = FitnessDimension(
            name="Linguistic Economy",
            category=DimensionCategory.LINGUISTIC,
            weight=0.8,
            description="Maximum comedic effect with minimum verbal resources",
            measurement_formula="humor_density / word_count_penalty",
            optimal_range=(0.5, 0.95),
            interaction_coefficients={'punchline_impact': 0.3, 'quotability': 0.4}
        )
        
        # COGNITIVE DIMENSIONS (5)
        dimensions['incongruity_resolution'] = FitnessDimension(
            name="Incongruity Resolution",
            category=DimensionCategory.COGNITIVE,
            weight=0.9,
            description="Satisfaction from resolving apparent contradictions",
            measurement_formula="incongruity_magnitude * resolution_elegance * aha_moment_strength",
            optimal_range=(0.4, 0.9),
            interaction_coefficients={'expectation_violation': 0.5, 'cognitive_load_balance': 0.3}
        )
        
        dimensions['expectation_violation'] = FitnessDimension(
            name="Expectation Violation",
            category=DimensionCategory.COGNITIVE,
            weight=0.85,
            description="Strategic subversion of audience predictions",
            measurement_formula="prediction_strength * subversion_degree * believability_maintenance",
            optimal_range=(0.5, 0.9),
            interaction_coefficients={'surprise_intensity': 0.6, 'punchline_impact': 0.4}
        )
        
        dimensions['cognitive_load_balance'] = FitnessDimension(
            name="Cognitive Load Balance",
            category=DimensionCategory.COGNITIVE,
            weight=0.75,
            description="Optimal mental effort required for humor comprehension",
            measurement_formula="comprehension_ease * (complexity_reward / mental_fatigue)",
            optimal_range=(0.3, 0.7),
            interaction_coefficients={'setup_complexity': -0.2, 'accessibility': 0.4}
        )
        
        dimensions['pattern_breaking'] = FitnessDimension(
            name="Pattern Breaking",
            category=DimensionCategory.COGNITIVE,
            weight=0.7,
            description="Disruption of established cognitive patterns for comedic effect",
            measurement_formula="pattern_strength * break_suddenness * (recovery_smoothness / confusion)",
            optimal_range=(0.3, 0.8),
            interaction_coefficients={'mental_model_disruption': 0.4, 'structural_surprise': 0.3}
        )
        
        dimensions['mental_model_disruption'] = FitnessDimension(
            name="Mental Model Disruption",
            category=DimensionCategory.COGNITIVE,
            weight=0.8,
            description="Challenging audience assumptions about reality/logic",
            measurement_formula="assumption_challenge * (insight_generation / cognitive_dissonance)",
            optimal_range=(0.2, 0.75),
            interaction_coefficients={'pattern_breaking': 0.4, 'originality_score': 0.35}
        )
        
        # EMOTIONAL DIMENSIONS (6)
        dimensions['surprise_intensity'] = FitnessDimension(
            name="Surprise Intensity",
            category=DimensionCategory.EMOTIONAL,
            weight=0.85,
            description="Magnitude of unexpected emotional response",
            measurement_formula="surprise_peak * duration * (positive_valence / negative_backlash)",
            optimal_range=(0.4, 0.9),
            interaction_coefficients={'expectation_violation': 0.6, 'punchline_impact': 0.35}
        )
        
        dimensions['relatability_index'] = FitnessDimension(
            name="Relatability Index",
            category=DimensionCategory.EMOTIONAL,
            weight=0.8,
            description="Audience connection to experiences/emotions in joke",
            measurement_formula="shared_experience_recognition * (emotional_resonance + empathy_activation)",
            optimal_range=(0.5, 0.95),
            interaction_coefficients={'cultural_specificity': 0.3, 'reference_accessibility': 0.4}
        )
        
        dimensions['embarrassment_factor'] = FitnessDimension(
            name="Embarrassment Factor",
            category=DimensionCategory.EMOTIONAL,
            weight=0.6,
            description="Comedic tension from vicarious embarrassment/shame",
            measurement_formula="cringe_intensity * (safety_distance / personal_threat)",
            optimal_range=(0.1, 0.6),
            interaction_coefficients={'anxiety_relief': -0.3, 'schadenfreude_level': 0.4}
        )
        
        dimensions['joy_induction'] = FitnessDimension(
            name="Joy Induction",
            category=DimensionCategory.EMOTIONAL,
            weight=0.9,
            description="Direct positive emotional response generation",
            measurement_formula="happiness_peak * (duration + afterglow) * contagion_factor",
            optimal_range=(0.6, 1.0),
            interaction_coefficients={'surprise_intensity': 0.3, 'relatability_index': 0.4}
        )
        
        dimensions['anxiety_relief'] = FitnessDimension(
            name="Anxiety Relief",
            category=DimensionCategory.EMOTIONAL,
            weight=0.7,
            description="Tension release through comedic resolution",
            measurement_formula="pre_tension * release_completeness * cathartic_satisfaction",
            optimal_range=(0.3, 0.8),
            interaction_coefficients={'build_effectiveness': 0.4, 'embarrassment_factor': -0.3}
        )
        
        dimensions['schadenfreude_level'] = FitnessDimension(
            name="Schadenfreude Level",
            category=DimensionCategory.EMOTIONAL,
            weight=0.4,
            description="Pleasure from others' misfortune (managed carefully)",
            measurement_formula="target_deservedness * (distance_factor / guilt_mitigation)",
            optimal_range=(0.0, 0.4),
            interaction_coefficients={'embarrassment_factor': 0.4, 'taboo_navigation': 0.3}
        )
        
        # CULTURAL DIMENSIONS (5)
        dimensions['cultural_specificity'] = FitnessDimension(
            name="Cultural Specificity",
            category=DimensionCategory.CULTURAL,
            weight=0.65,
            description="Depth of cultural knowledge required for comprehension",
            measurement_formula="cultural_depth * (in_group_reward / out_group_exclusion)",
            optimal_range=(0.2, 0.7),
            interaction_coefficients={'reference_accessibility': -0.4, 'in_group_signaling': 0.5}
        )
        
        dimensions['zeitgeist_relevance'] = FitnessDimension(
            name="Zeitgeist Relevance",
            category=DimensionCategory.CULTURAL,
            weight=0.75,
            description="Connection to current cultural moment and concerns",
            measurement_formula="temporal_relevance * (cultural_penetration * topicality_bonus)",
            optimal_range=(0.3, 0.9),
            interaction_coefficients={'memetic_potential': 0.4, 'adaptability': -0.2}
        )
        
        dimensions['reference_accessibility'] = FitnessDimension(
            name="Reference Accessibility",
            category=DimensionCategory.CULTURAL,
            weight=0.8,
            description="Ease of understanding cultural/contextual references",
            measurement_formula="recognition_probability * (context_clarity / explanation_burden)",
            optimal_range=(0.5, 0.9),
            interaction_coefficients={'cultural_specificity': -0.4, 'relatability_index': 0.4}
        )
        
        dimensions['taboo_navigation'] = FitnessDimension(
            name="Taboo Navigation",
            category=DimensionCategory.CULTURAL,
            weight=0.6,
            description="Skillful handling of sensitive/forbidden topics",
            measurement_formula="transgression_thrill * safety_maintenance / backlash_risk",
            optimal_range=(0.0, 0.6),
            interaction_coefficients={'schadenfreude_level': 0.3, 'anxiety_relief': 0.2}
        )
        
        dimensions['in_group_signaling'] = FitnessDimension(
            name="In-Group Signaling",
            category=DimensionCategory.CULTURAL,
            weight=0.5,
            description="Comedy that reinforces group identity/membership",
            measurement_formula="identity_reinforcement * (group_cohesion / outsider_alienation)",
            optimal_range=(0.1, 0.6),
            interaction_coefficients={'cultural_specificity': 0.5, 'reference_accessibility': -0.2}
        )
        
        # TEMPORAL DIMENSIONS (5)
        dimensions['timing_precision'] = FitnessDimension(
            name="Timing Precision",
            category=DimensionCategory.TEMPORAL,
            weight=0.9,
            description="Exact placement of comedic elements for maximum effect",
            measurement_formula="beat_accuracy * (rhythm_consistency / timing_variance)",
            optimal_range=(0.7, 1.0),
            interaction_coefficients={'punchline_impact': 0.5, 'pause_optimization': 0.4}
        )
        
        dimensions['pace_variation'] = FitnessDimension(
            name="Pace Variation",
            category=DimensionCategory.TEMPORAL,
            weight=0.7,
            description="Strategic modulation of delivery speed for effect",
            measurement_formula="tempo_contrast * (attention_maintenance / predictability_penalty)",
            optimal_range=(0.3, 0.8),
            interaction_coefficients={'rhythm_quality': 0.4, 'build_effectiveness': 0.3}
        )
        
        dimensions['build_effectiveness'] = FitnessDimension(
            name="Build Effectiveness",
            category=DimensionCategory.TEMPORAL,
            weight=0.8,
            description="Escalating tension/anticipation toward comedic climax",
            measurement_formula="tension_gradient * (climax_payoff / audience_fatigue)",
            optimal_range=(0.5, 0.9),
            interaction_coefficients={'anxiety_relief': 0.4, 'narrative_coherence': 0.25}
        )
        
        dimensions['pause_optimization'] = FitnessDimension(
            name="Pause Optimization",
            category=DimensionCategory.TEMPORAL,
            weight=0.75,
            description="Strategic use of silence for comedic emphasis",
            measurement_formula="pause_effectiveness * (anticipation_building / dead_air_penalty)",
            optimal_range=(0.4, 0.9),
            interaction_coefficients={'timing_precision': 0.4, 'punchline_impact': 0.3}
        )
        
        dimensions['rhythm_quality'] = FitnessDimension(
            name="Rhythm Quality",
            category=DimensionCategory.TEMPORAL,
            weight=0.7,
            description="Overall temporal flow and musical quality of delivery",
            measurement_formula="rhythmic_consistency * (flow_smoothness + syncopation_surprise)",
            optimal_range=(0.5, 0.9),
            interaction_coefficients={'phonetic_humor': 0.4, 'pace_variation': 0.4}
        )
        
        # META DIMENSIONS (6)
        dimensions['self_awareness'] = FitnessDimension(
            name="Self-Awareness",
            category=DimensionCategory.META,
            weight=0.6,
            description="Comedy that acknowledges its own comedic mechanisms",
            measurement_formula="meta_recognition * (cleverness_appreciation / pretension_penalty)",
            optimal_range=(0.1, 0.7),
            interaction_coefficients={'genre_conformity': -0.3, 'originality_score': 0.3}
        )
        
        dimensions['genre_conformity'] = FitnessDimension(
            name="Genre Conformity",
            category=DimensionCategory.META,
            weight=0.5,
            description="Adherence to established comedic conventions/expectations",
            measurement_formula="convention_compliance * (familiarity_comfort / innovation_penalty)",
            optimal_range=(0.2, 0.8),
            interaction_coefficients={'structural_surprise': -0.6, 'originality_score': -0.4}
        )
        
        dimensions['originality_score'] = FitnessDimension(
            name="Originality Score",
            category=DimensionCategory.META,
            weight=0.8,
            description="Novelty and uniqueness in comedic approach/content",
            measurement_formula="novelty_index * (execution_quality / accessibility_cost)",
            optimal_range=(0.4, 0.9),
            interaction_coefficients={'genre_conformity': -0.4, 'memetic_potential': 0.3}
        )
        
        dimensions['memetic_potential'] = FitnessDimension(
            name="Memetic Potential",
            category=DimensionCategory.META,
            weight=0.7,
            description="Likelihood of viral spread and cultural reproduction",
            measurement_formula="shareability * (format_adaptability + cultural_stickiness)",
            optimal_range=(0.3, 0.9),
            interaction_coefficients={'quotability': 0.6, 'zeitgeist_relevance': 0.4}
        )
        
        dimensions['quotability'] = FitnessDimension(
            name="Quotability",
            category=DimensionCategory.META,
            weight=0.75,
            description="Memorable phrases suitable for repetition/reference",
            measurement_formula="phrase_memorability * (context_independence + usage_versatility)",
            optimal_range=(0.4, 0.95),
            interaction_coefficients={'linguistic_economy': 0.4, 'memetic_potential': 0.6}
        )
        
        dimensions['adaptability'] = FitnessDimension(
            name="Adaptability",
            category=DimensionCategory.META,
            weight=0.6,
            description="Flexibility for different contexts, audiences, formats",
            measurement_formula="context_flexibility * (audience_range * format_portability)",
            optimal_range=(0.3, 0.8),
            interaction_coefficients={'cultural_specificity': -0.3, 'reference_accessibility': 0.4}
        )
        
        return dimensions
    
    def _initialize_category_weights(self) -> Dict[DimensionCategory, float]:
        """Set relative importance weights for each dimension category."""
        return {
            DimensionCategory.STRUCTURAL: 0.95,  # Architecture is fundamental
            DimensionCategory.LINGUISTIC: 0.8,   # Language craft matters
            DimensionCategory.COGNITIVE: 0.9,    # Brain mechanics crucial
            DimensionCategory.EMOTIONAL: 0.85,   # Feeling drives laughter
            DimensionCategory.CULTURAL: 0.7,     # Context important but variable
            DimensionCategory.TEMPORAL: 0.9,     # Timing is everything
            DimensionCategory.META: 0.6          # Self-reference is bonus
        }
    
    def _build_interaction_matrix(self) -> np.ndarray:
        """Construct 37x37 interaction matrix for dimensional relationships."""
        n_dims = len(self.dimensions)
        matrix = np.zeros((n_dims, n_dims))
        
        dim_names = list(self.dimensions.keys())
        
        for i, dim_name in enumerate(dim_names):
            dimension = self.dimensions[dim_name]
            for interacting_dim, coefficient in dimension.interaction_coefficients.items():
                if interacting_dim in dim_names:
                    j = dim_names.index(interacting_dim)
                    matrix[i, j] = coefficient
                    # Make interactions symmetric with slight decay
                    matrix[j, i] = coefficient * 0.8
        
        return matrix
    
    def calculate_fitness_vector(self, joke_measurements: Dict[str, float]) -> np.ndarray:
        """Calculate complete 37-dimensional fitness vector for a joke."""
        fitness_vector = np.zeros(37)
        
        for i, (dim_name, dimension) in enumerate(self.dimensions.items()):
            if dim_name in joke_measurements:
                raw_score = joke_measurements[dim_name]
                
                # Apply optimal range scaling
                opt_min, opt_max = dimension.optimal_range
                if opt_min <= raw_score <= opt_max:
                    range_bonus = 1.0
                else:
                    # Penalty for being outside optimal range
                    if raw_score < opt_min:
                        range_bonus = raw_score / opt_min
                    else:
                        range_bonus = opt_max / raw_score
                
                # Apply category weight
                category_weight = self.category_weights[dimension.category]
                
                # Calculate base fitness
                base_fitness = raw_score * dimension.weight * category_weight * range_bonus
                
                # Apply interaction effects
                interaction_bonus = 0.0
                for j, other_dim_name in enumerate(self.dimensions.keys()):
                    if i != j and other_dim_name in joke_measurements:
                        interaction_strength = self.interaction_matrix[i, j]
                        other_score = joke_measurements[other_dim_name]
                        interaction_bonus += interaction_strength * other_score
                
                fitness_vector[i] = np.clip(base_fitness + interaction_bonus, 0.0, 1.0)
            else:
                # Default score for unmeasured dimensions
                fitness_vector[i] = 0.1
        
        return fitness_vector
    
    def calculate_aggregate_fitness(self, fitness_vector: np.ndarray) -> Dict[str, float]:
        """Calculate various aggregate fitness metrics."""
        
        # Weighted average fitness
        weights = np.array([dim.weight for dim in self.dimensions.values()])
        weighted_fitness = np.average(fitness_vector, weights=weights)
        
        # Category-specific fitness scores
        category_scores = {}
        for category in DimensionCategory:
            category_indices = [i for i, dim in enumerate(self.dimensions.values()) 
                              if dim.category == category]
            if category_indices:
                category_scores[category.value] = np.mean(fitness_vector[category_indices])
        
        # Fitness distribution metrics
        fitness_variance = np.var(fitness_vector)
        fitness_skew = self._calculate_skewness(fitness_vector)
        
        # Interaction-adjusted fitness
        interaction_effects = np.dot(self.interaction_matrix, fitness_vector)
        interaction_adjusted = fitness_vector + (interaction_effects * 0.1)
        interaction_fitness = np.clip(np.mean(interaction_adjusted), 0.0, 1.0)
        
        return {
            'overall_fitness': weighted_fitness,
            'raw_average': np.mean(fitness_vector),
            'interaction_adjusted': interaction_fitness,
            'fitness_variance': fitness_variance,
            'fitness_skew': fitness_skew,
            **category_scores
        }
    
    def _calculate_skewness(self, data: np.ndarray) -> float:
        """Calculate skewness of fitness distribution."""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0.0
        skewness = np.mean(((data - mean) / std) ** 3)
        return skewness
    
    def get_fitness_profile(self, joke_measurements: Dict[str, float]) -> Dict:
        """Generate complete fitness analysis for a joke."""
        fitness_vector = self.calculate_fitness_vector(joke_measurements)
        aggregate_metrics = self.calculate_aggregate_fitness(fitness_vector)
        
        # Dimensional breakdown
        dimensional_scores = {}
        for i, (dim_name, dimension) in enumerate(self.dimensions.items()):
            dimensional_scores[dim_name] = {
                'score': fitness_vector[i],
                'weight': dimension.weight,
                'category': dimension.category.value,
                'optimal_range': dimension.optimal_range,
                'in_optimal': (dimension.optimal_range[0] <= 
                              joke_measurements.get(dim_name, 0.1) <= 
                              dimension.optimal_range[1])
            }
        
        # Identify strengths and weaknesses
        sorted_scores = sorted(dimensional_scores.items(), 
                              key=lambda x: x[1]['score'], reverse=True)
        strengths = sorted_scores[:5]
        weaknesses = sorted_scores[-5:]
        
        return {
            'fitness_vector': fitness_vector.tolist(),
            'aggregate_metrics': aggregate_metrics,
            'dimensional_scores': dimensional_scores,
            'strengths': [s[0] for s in strengths],
            'weaknesses': [w[0] for w in weaknesses],
            'recommendation_focus': self._generate_recommendations(weaknesses)
        }
    
    def _generate_recommendations(self, weaknesses: List[Tuple[str, Dict]]) -> List[str]:
        """Generate improvement recommendations based on weak dimensions."""
        recommendations = []
        
        for dim_name, dim_data in weaknesses:
            dimension = self.dimensions[dim_name]
            recommendations.append(
                f"Improve {dimension.name}: {dimension.description} "
                f"(current: {dim_data['score']:.2f}, "
                f"optimal: {dimension.optimal_range[0]:.2f}-{dimension.optimal_range[1]:.2f})"
            )
        
        return recommendations


# Convenience function for external use
def create_fitness_space() -> HumorFitnessSpace:
    """Factory function to create initialized humor fitness space."""
    return HumorFitnessSpace()


# Example usage and validation
if __name__ == "__main__":
    # Create fitness space
    fitness_space = create_fitness_space()
    
    # Example joke measurements
    example_measurements = {
        'setup_complexity': 0.6,
        'punchline_impact': 0.8,
        'narrative_coherence': 0.7,
        'wordplay_sophistication': 0.4,
        'incongruity_resolution': 0.75,
        'surprise_intensity': 0.85,
        'relatability_index': 0.9,
        'timing_precision': 0.8,
        'originality_score': 0.65
    }
    
    # Calculate fitness profile
    profile = fitness_space.get_fitness_profile(example_measurements)
    
    print("37-Dimensional Humor Fitness Analysis")
    print("=" * 40)
    print(f"Overall Fitness: {profile['aggregate_metrics']['overall_fitness']:.3f}")
    print(f"Interaction-Adjusted: {profile['aggregate_metrics']['interaction_adjusted']:.3f}")
    print("\nTop Strengths:")
    for strength in profile['strengths']:
        score = profile['dimensional_scores'][strength]['score']
        print(f"  {strength}: {score:.3f}")
    
    print("\nImprovement Areas:")
    for weakness in profile['weaknesses']:
        score = profile['dimensional_scores'][weakness]['score']
        print(f"  {weakness}: {score:.3f}")