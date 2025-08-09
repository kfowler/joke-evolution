"""
Humor Taxonomy and Classification System
========================================

This module provides a comprehensive classification framework for comedy,
mapping jokes to taxonomic categories based on their structural, cognitive,
and cultural characteristics. Used for genome specialization and breeding
strategies in evolutionary joke generation.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Set, Union
from enum import Enum
import json
from collections import defaultdict
import math


class HumorPhylum(Enum):
    """Top-level humor categories based on primary mechanism."""
    INCONGRUITY = "incongruity"          # Contradiction-based humor
    SUPERIORITY = "superiority"          # Social hierarchy humor
    RELIEF = "relief"                    # Tension release humor
    BENEVOLENCE = "benevolence"          # Positive/affirming humor
    RECOGNITION = "recognition"          # Familiarity-based humor


class HumorClass(Enum):
    """Secondary classification by structural approach."""
    OBSERVATIONAL = "observational"      # Commentary on reality
    NARRATIVE = "narrative"              # Story-based humor
    WORDPLAY = "wordplay"               # Language-based humor
    PHYSICAL = "physical"               # Bodily/visual humor
    ABSURDIST = "absurdist"             # Logic-defying humor
    INTERACTIVE = "interactive"          # Audience participation
    META = "meta"                       # Self-referential humor
    IMPROV = "improvisational"          # Spontaneous humor


class HumorOrder(Enum):
    """Tertiary classification by delivery style."""
    DEADPAN = "deadpan"                 # Monotone delivery
    ANIMATED = "animated"               # High energy delivery
    CONVERSATIONAL = "conversational"   # Casual, intimate style
    PERFORMATIVE = "performative"       # Theatrical presentation
    CONFESSIONAL = "confessional"       # Personal revelation style
    INTELLECTUAL = "intellectual"       # Academic/analytical approach
    STREAM = "stream_of_consciousness"  # Rapid-fire associations


class HumorFamily(Enum):
    """Content-based groupings."""
    RELATIONSHIPS = "relationships"      # Romance, family, friendship
    WORK_LIFE = "work_life"             # Career, office, professional
    TECHNOLOGY = "technology"           # Digital age, social media
    POLITICS = "politics"               # Government, social issues  
    DAILY_LIFE = "daily_life"           # Mundane experiences
    EXISTENTIAL = "existential"         # Life meaning, mortality
    CULTURAL = "cultural"               # Identity, tradition
    GENERATIONAL = "generational"       # Age-based perspectives


class HumorGenus(Enum):
    """Specific comedic approaches within families."""
    DATING = "dating"                   # Romance/attraction humor
    PARENTING = "parenting"             # Child-rearing comedy
    CAREER = "career"                   # Professional struggles
    COMMUTING = "commuting"             # Transportation woes
    SOCIAL_MEDIA = "social_media"       # Online behavior
    AGING = "aging"                     # Getting older
    NOSTALGIA = "nostalgia"             # Past era references
    ANXIETY = "anxiety"                 # Modern stress comedy


class HumorSpecies(Enum):
    """Highly specific joke subtypes."""
    TINDER_FAILS = "tinder_fails"       # Dating app disasters
    ZOOM_FATIGUE = "zoom_fatigue"       # Video call exhaustion
    MILLENNIAL_BROKE = "millennial_broke"  # Economic struggles
    BOOMER_TECH = "boomer_tech"         # Older generation tech confusion
    INFLUENCER_CRINGE = "influencer_cringe"  # Social media vanity
    THERAPY_SPEAK = "therapy_speak"     # Psychology terminology overuse
    NETFLIX_ADDICTION = "netflix_addiction"  # Streaming compulsion
    AVOCADO_TOAST = "avocado_toast"     # Lifestyle trend mockery


@dataclass
class TaxonomicProfile:
    """Complete taxonomic classification for a humor specimen."""
    phylum: HumorPhylum
    humor_class: HumorClass
    order: HumorOrder
    family: HumorFamily
    genus: HumorGenus
    species: Optional[HumorSpecies] = None
    
    # Quantitative measures
    purity_score: float = 0.0           # How clearly it fits this taxonomy
    hybrid_elements: List[Tuple[str, float]] = field(default_factory=list)
    evolutionary_traits: Dict[str, float] = field(default_factory=dict)
    
    def get_taxonomic_string(self) -> str:
        """Get Linnaean-style taxonomic string."""
        components = [
            self.phylum.value,
            self.humor_class.value, 
            self.order.value,
            self.family.value,
            self.genus.value
        ]
        if self.species:
            components.append(self.species.value)
        
        return ".".join(components)
    
    def get_binomial_nomenclature(self) -> str:
        """Get scientific name-style classification."""
        genus_name = self.genus.value.replace("_", " ").title()
        species_name = self.species.value.lower() if self.species else "generalis"
        return f"{genus_name} {species_name}"


class HumorTaxonomist:
    """Classifier for humor specimens using genetic and phenotypic analysis."""
    
    def __init__(self):
        self.classification_rules = self._initialize_classification_rules()
        self.trait_weights = self._initialize_trait_weights()
        self.evolutionary_markers = self._initialize_evolutionary_markers()
    
    def _initialize_classification_rules(self) -> Dict[str, Dict[str, float]]:
        """Define classification decision trees based on trait combinations."""
        
        return {
            # PHYLUM CLASSIFICATION RULES
            "phylum_rules": {
                HumorPhylum.INCONGRUITY.value: {
                    "incongruity_resolution": 0.8,
                    "expectation_violation": 0.7,
                    "cognitive_load_balance": 0.6,
                    "surprise_intensity": 0.7
                },
                HumorPhylum.SUPERIORITY.value: {
                    "schadenfreude_level": 0.6,
                    "embarrassment_factor": 0.5,
                    "in_group_signaling": 0.4,
                    "taboo_navigation": 0.3
                },
                HumorPhylum.RELIEF.value: {
                    "anxiety_relief": 0.8,
                    "tension_releaser": 0.7,
                    "build_effectiveness": 0.6,
                    "pause_optimization": 0.5
                },
                HumorPhylum.BENEVOLENCE.value: {
                    "joy_induction": 0.9,
                    "relatability_index": 0.8,
                    "empathy_activator": 0.7,
                    "schadenfreude_limiter": 0.8
                },
                HumorPhylum.RECOGNITION.value: {
                    "cultural_specificity": 0.7,
                    "reference_accessibility": 0.6,
                    "zeitgeist_relevance": 0.8,
                    "memetic_potential": 0.5
                }
            },
            
            # CLASS CLASSIFICATION RULES  
            "class_rules": {
                HumorClass.OBSERVATIONAL.value: {
                    "relatability_index": 0.8,
                    "cultural_specificity": 0.6,
                    "setup_complexity": 0.4,
                    "narrative_coherence": 0.5
                },
                HumorClass.NARRATIVE.value: {
                    "narrative_coherence": 0.9,
                    "build_effectiveness": 0.8,
                    "callback_density": 0.6,
                    "character_development": 0.7
                },
                HumorClass.WORDPLAY.value: {
                    "wordplay_sophistication": 0.9,
                    "semantic_ambiguity": 0.8,
                    "phonetic_humor": 0.6,
                    "linguistic_economy": 0.7
                },
                HumorClass.PHYSICAL.value: {
                    "visual_comedy": 0.9,
                    "timing_precision": 0.8,
                    "physical_execution": 0.8,
                    "universal_translator": 0.6
                },
                HumorClass.ABSURDIST.value: {
                    "mental_model_disruption": 0.9,
                    "pattern_breaking": 0.8,
                    "structural_surprise": 0.7,
                    "originality_score": 0.8
                },
                HumorClass.INTERACTIVE.value: {
                    "crowd_work_skill": 0.9,
                    "adaptability_engine": 0.8,
                    "spontaneity": 0.7,
                    "audience_rapport": 0.8
                },
                HumorClass.META.value: {
                    "meta_awareness": 0.9,
                    "self_reference": 0.8,
                    "genre_subversion": 0.7,
                    "intellectual_sophistication": 0.6
                }
            },
            
            # ORDER CLASSIFICATION RULES
            "order_rules": {
                HumorOrder.DEADPAN.value: {
                    "emotional_contrast": 0.8,
                    "understatement": 0.7,
                    "timing_precision": 0.9,
                    "facial_expression_control": 0.8
                },
                HumorOrder.ANIMATED.value: {
                    "energy_level": 0.9,
                    "physical_comedy": 0.7,
                    "vocal_variety": 0.8,
                    "enthusiasm": 0.8
                },
                HumorOrder.CONVERSATIONAL.value: {
                    "intimacy": 0.8,
                    "naturalism": 0.7,
                    "relatability_index": 0.9,
                    "casual_delivery": 0.8
                },
                HumorOrder.PERFORMATIVE.value: {
                    "theatrical_skill": 0.9,
                    "character_embodiment": 0.8,
                    "dramatic_timing": 0.8,
                    "stage_presence": 0.9
                },
                HumorOrder.CONFESSIONAL.value: {
                    "vulnerability": 0.9,
                    "personal_revelation": 0.8,
                    "authenticity": 0.8,
                    "emotional_honesty": 0.9
                },
                HumorOrder.INTELLECTUAL.value: {
                    "cognitive_complexity": 0.8,
                    "reference_sophistication": 0.7,
                    "analytical_approach": 0.8,
                    "educational_value": 0.6
                }
            }
        }
    
    def _initialize_trait_weights(self) -> Dict[str, float]:
        """Define importance weights for classification traits."""
        return {
            # Core classification traits
            "structural_markers": 0.9,
            "delivery_style": 0.8,
            "content_themes": 0.7,
            "audience_interaction": 0.6,
            "cultural_context": 0.5,
            
            # Hybrid identification
            "boundary_blurring": 0.3,
            "genre_mixing": 0.4,
            "evolutionary_novelty": 0.6
        }
    
    def _initialize_evolutionary_markers(self) -> Dict[str, List[str]]:
        """Define genetic markers that indicate evolutionary relationships."""
        return {
            "ancient_lineages": [
                "pratfall_reflex", "superiority_dominance", "tribal_bonding",
                "status_mockery", "physical_mimicry"
            ],
            "modern_adaptations": [
                "social_media_awareness", "technology_integration", "meme_fluency",
                "cultural_sampling", "format_flexibility"
            ],
            "hybrid_vigor_markers": [
                "cross_genre_fertility", "audience_adaptation", "format_polymorphism",
                "cultural_translation", "generational_bridge"
            ],
            "speciation_indicators": [
                "niche_specialization", "audience_isolation", "format_lock_in",
                "cultural_dependency", "reference_specificity"
            ]
        }
    
    def classify_humor(self, phenotype: Dict[str, float], 
                      performance_context: Optional[Dict[str, str]] = None) -> TaxonomicProfile:
        """Classify a humor specimen based on its expressed traits."""
        
        # Calculate phylum classification
        phylum_scores = self._calculate_category_scores("phylum_rules", phenotype)
        primary_phylum = max(phylum_scores.keys(), key=lambda k: phylum_scores[k])
        
        # Calculate class classification
        class_scores = self._calculate_category_scores("class_rules", phenotype)
        primary_class = max(class_scores.keys(), key=lambda k: class_scores[k])
        
        # Calculate order classification  
        order_scores = self._calculate_category_scores("order_rules", phenotype)
        primary_order = max(order_scores.keys(), key=lambda k: order_scores[k])
        
        # Determine family, genus, species through content analysis
        family = self._classify_content_family(phenotype, performance_context)
        genus = self._classify_genus(phenotype, family, performance_context)
        species = self._classify_species(phenotype, genus, performance_context)
        
        # Calculate purity score
        purity_score = self._calculate_purity_score(
            {primary_phylum: phylum_scores[primary_phylum],
             primary_class: class_scores[primary_class],
             primary_order: order_scores[primary_order]}
        )
        
        # Identify hybrid elements
        hybrid_elements = self._identify_hybrid_elements(
            phylum_scores, class_scores, order_scores
        )
        
        # Extract evolutionary traits
        evolutionary_traits = self._extract_evolutionary_traits(phenotype)
        
        return TaxonomicProfile(
            phylum=HumorPhylum(primary_phylum),
            humor_class=HumorClass(primary_class),
            order=HumorOrder(primary_order),
            family=family,
            genus=genus,
            species=species,
            purity_score=purity_score,
            hybrid_elements=hybrid_elements,
            evolutionary_traits=evolutionary_traits
        )
    
    def _calculate_category_scores(self, rule_category: str, phenotype: Dict[str, float]) -> Dict[str, float]:
        """Calculate classification scores for a category."""
        scores = {}
        rules = self.classification_rules[rule_category]
        
        for category, trait_requirements in rules.items():
            score = 0.0
            total_weight = 0.0
            
            for trait, required_strength in trait_requirements.items():
                if trait in phenotype:
                    # Similarity between required strength and actual trait value
                    trait_value = phenotype[trait]
                    similarity = 1.0 - abs(trait_value - required_strength)
                    score += similarity * required_strength
                    total_weight += required_strength
                else:
                    # Penalty for missing traits
                    score += 0.1 * required_strength
                    total_weight += required_strength
            
            scores[category] = score / total_weight if total_weight > 0 else 0.0
        
        return scores
    
    def _classify_content_family(self, phenotype: Dict[str, float], 
                                context: Optional[Dict[str, str]]) -> HumorFamily:
        """Classify humor family based on content themes."""
        
        # Content indicators from phenotype
        content_scores = {
            HumorFamily.RELATIONSHIPS: (
                phenotype.get("relationship_focus", 0.0) + 
                phenotype.get("intimacy_themes", 0.0) +
                phenotype.get("romantic_content", 0.0)
            ) / 3,
            HumorFamily.WORK_LIFE: (
                phenotype.get("professional_themes", 0.0) +
                phenotype.get("workplace_dynamics", 0.0) +
                phenotype.get("career_commentary", 0.0)
            ) / 3,
            HumorFamily.TECHNOLOGY: (
                phenotype.get("digital_references", 0.0) +
                phenotype.get("social_media_content", 0.0) +
                phenotype.get("tech_dependency", 0.0)
            ) / 3,
            HumorFamily.DAILY_LIFE: (
                phenotype.get("mundane_observations", 0.0) +
                phenotype.get("routine_comedy", 0.0) +
                phenotype.get("everyday_struggles", 0.0)
            ) / 3,
            HumorFamily.EXISTENTIAL: (
                phenotype.get("meaning_seeking", 0.0) +
                phenotype.get("mortality_awareness", 0.0) +
                phenotype.get("philosophical_bent", 0.0)
            ) / 3
        }
        
        # Add context-based scoring if available
        if context:
            if context.get("venue_type") == "corporate":
                content_scores[HumorFamily.WORK_LIFE] += 0.3
            if context.get("audience_age") == "millennials":
                content_scores[HumorFamily.TECHNOLOGY] += 0.2
        
        return max(content_scores.keys(), key=lambda k: content_scores[k])
    
    def _classify_genus(self, phenotype: Dict[str, float], family: HumorFamily,
                       context: Optional[Dict[str, str]]) -> HumorGenus:
        """Classify genus within family based on specific focus areas."""
        
        genus_mapping = {
            HumorFamily.RELATIONSHIPS: {
                "dating_focus": HumorGenus.DATING,
                "family_dynamics": HumorGenus.PARENTING,
            },
            HumorFamily.WORK_LIFE: {
                "career_ambition": HumorGenus.CAREER,
                "commute_complaints": HumorGenus.COMMUTING,
            },
            HumorFamily.TECHNOLOGY: {
                "social_platform_focus": HumorGenus.SOCIAL_MEDIA,
                "generational_divide": HumorGenus.BOOMER_TECH,
            },
            HumorFamily.DAILY_LIFE: {
                "age_awareness": HumorGenus.AGING,
                "nostalgic_references": HumorGenus.NOSTALGIA,
            },
            HumorFamily.EXISTENTIAL: {
                "stress_themes": HumorGenus.ANXIETY,
                "past_idealization": HumorGenus.NOSTALGIA,
            }
        }
        
        if family in genus_mapping:
            genus_scores = {}
            for trait, genus in genus_mapping[family].items():
                genus_scores[genus] = phenotype.get(trait, 0.0)
            
            if genus_scores:
                return max(genus_scores.keys(), key=lambda k: genus_scores[k])
        
        # Default genus based on family
        default_genus = {
            HumorFamily.RELATIONSHIPS: HumorGenus.DATING,
            HumorFamily.WORK_LIFE: HumorGenus.CAREER,  
            HumorFamily.TECHNOLOGY: HumorGenus.SOCIAL_MEDIA,
            HumorFamily.DAILY_LIFE: HumorGenus.AGING,
            HumorFamily.EXISTENTIAL: HumorGenus.ANXIETY
        }
        
        return default_genus.get(family, HumorGenus.DATING)
    
    def _classify_species(self, phenotype: Dict[str, float], genus: HumorGenus,
                         context: Optional[Dict[str, str]]) -> Optional[HumorSpecies]:
        """Classify species level if sufficiently specific."""
        
        species_mapping = {
            HumorGenus.DATING: {
                "app_based_dating": HumorSpecies.TINDER_FAILS,
            },
            HumorGenus.CAREER: {
                "economic_anxiety": HumorSpecies.MILLENNIAL_BROKE,
                "video_conferencing": HumorSpecies.ZOOM_FATIGUE,
            },
            HumorGenus.SOCIAL_MEDIA: {
                "influencer_culture": HumorSpecies.INFLUENCER_CRINGE,
                "streaming_addiction": HumorSpecies.NETFLIX_ADDICTION,
            },
            HumorGenus.ANXIETY: {
                "therapeutic_language": HumorSpecies.THERAPY_SPEAK,
            }
        }
        
        if genus in species_mapping:
            species_scores = {}
            for trait, species in species_mapping[genus].items():
                trait_score = phenotype.get(trait, 0.0)
                if trait_score > 0.6:  # Threshold for species-level classification
                    species_scores[species] = trait_score
            
            if species_scores:
                return max(species_scores.keys(), key=lambda k: species_scores[k])
        
        return None  # Not specific enough for species classification
    
    def _calculate_purity_score(self, primary_scores: Dict[str, float]) -> float:
        """Calculate how clearly the specimen fits its primary classification."""
        primary_strength = np.mean(list(primary_scores.values()))
        
        # Bonus for high confidence across categories
        confidence_bonus = min(primary_strength * 1.2, 1.0) - primary_strength
        
        return primary_strength + confidence_bonus
    
    def _identify_hybrid_elements(self, phylum_scores: Dict[str, float],
                                 class_scores: Dict[str, float], 
                                 order_scores: Dict[str, float]) -> List[Tuple[str, float]]:
        """Identify secondary classification elements indicating hybridization."""
        hybrids = []
        
        # Find secondary phylum elements
        sorted_phylums = sorted(phylum_scores.items(), key=lambda x: x[1], reverse=True)
        if len(sorted_phylums) > 1 and sorted_phylums[1][1] > 0.4:
            hybrids.append((f"phylum_{sorted_phylums[1][0]}", sorted_phylums[1][1]))
        
        # Find secondary class elements
        sorted_classes = sorted(class_scores.items(), key=lambda x: x[1], reverse=True)
        if len(sorted_classes) > 1 and sorted_classes[1][1] > 0.4:
            hybrids.append((f"class_{sorted_classes[1][0]}", sorted_classes[1][1]))
        
        # Find secondary order elements
        sorted_orders = sorted(order_scores.items(), key=lambda x: x[1], reverse=True)
        if len(sorted_orders) > 1 and sorted_orders[1][1] > 0.4:
            hybrids.append((f"order_{sorted_orders[1][0]}", sorted_orders[1][1]))
        
        return hybrids
    
    def _extract_evolutionary_traits(self, phenotype: Dict[str, float]) -> Dict[str, float]:
        """Extract traits that indicate evolutionary relationships."""
        evolutionary_traits = {}
        
        for marker_category, markers in self.evolutionary_markers.items():
            category_strength = 0.0
            marker_count = 0
            
            for marker in markers:
                if marker in phenotype:
                    category_strength += phenotype[marker]
                    marker_count += 1
            
            if marker_count > 0:
                evolutionary_traits[marker_category] = category_strength / marker_count
        
        return evolutionary_traits


class TaxonomicDatabase:
    """Database for storing and analyzing taxonomic classifications."""
    
    def __init__(self):
        self.specimens: List[Tuple[str, TaxonomicProfile]] = []
        self.taxonomist = HumorTaxonomist()
    
    def add_specimen(self, specimen_id: str, phenotype: Dict[str, float],
                    performance_context: Optional[Dict[str, str]] = None) -> TaxonomicProfile:
        """Add new specimen to database with classification."""
        profile = self.taxonomist.classify_humor(phenotype, performance_context)
        self.specimens.append((specimen_id, profile))
        return profile
    
    def get_species_distribution(self) -> Dict[str, int]:
        """Get count of specimens by species."""
        distribution = defaultdict(int)
        
        for specimen_id, profile in self.specimens:
            taxonomic_key = profile.get_taxonomic_string()
            distribution[taxonomic_key] += 1
        
        return dict(distribution)
    
    def find_related_specimens(self, target_profile: TaxonomicProfile,
                              relationship_level: str = "genus") -> List[Tuple[str, TaxonomicProfile, float]]:
        """Find specimens related at specified taxonomic level."""
        related = []
        
        for specimen_id, profile in self.specimens:
            similarity = self._calculate_taxonomic_similarity(
                target_profile, profile, relationship_level
            )
            
            if similarity > 0.5:  # Threshold for relatedness
                related.append((specimen_id, profile, similarity))
        
        return sorted(related, key=lambda x: x[2], reverse=True)
    
    def _calculate_taxonomic_similarity(self, profile1: TaxonomicProfile,
                                      profile2: TaxonomicProfile,
                                      level: str = "genus") -> float:
        """Calculate similarity between two taxonomic profiles."""
        
        level_hierarchy = ["phylum", "class", "order", "family", "genus", "species"]
        level_index = level_hierarchy.index(level) if level in level_hierarchy else 4
        
        matches = 0
        total_levels = level_index + 1
        
        # Check matches at each taxonomic level
        comparisons = [
            (profile1.phylum, profile2.phylum),
            (profile1.humor_class, profile2.humor_class),
            (profile1.order, profile2.order),
            (profile1.family, profile2.family),
            (profile1.genus, profile2.genus)
        ]
        
        if level_index >= 5 and profile1.species and profile2.species:
            comparisons.append((profile1.species, profile2.species))
            total_levels = 6
        
        for i in range(min(total_levels, len(comparisons))):
            if comparisons[i][0] == comparisons[i][1]:
                # Weight matches by taxonomic specificity
                weight = (i + 1) / total_levels
                matches += weight
        
        return matches / sum([(i + 1) / total_levels for i in range(total_levels)])
    
    def generate_phylogenetic_tree(self) -> Dict[str, List[str]]:
        """Generate phylogenetic relationships between specimens."""
        tree = defaultdict(list)
        
        # Group by phylum
        phylum_groups = defaultdict(list)
        for specimen_id, profile in self.specimens:
            phylum_groups[profile.phylum.value].append((specimen_id, profile))
        
        # Build tree structure
        for phylum, phylum_specimens in phylum_groups.items():
            # Group by class within phylum
            class_groups = defaultdict(list)
            for specimen_id, profile in phylum_specimens:
                class_groups[profile.humor_class.value].append((specimen_id, profile))
            
            tree[phylum] = list(class_groups.keys())
            
            # Add deeper structure
            for humor_class, class_specimens in class_groups.items():
                order_groups = defaultdict(list)
                for specimen_id, profile in class_specimens:
                    order_groups[profile.order.value].append(specimen_id)
                
                tree[f"{phylum}.{humor_class}"] = list(order_groups.keys())
        
        return dict(tree)
    
    def calculate_diversity_index(self) -> float:
        """Calculate Simpson's diversity index for taxonomic diversity."""
        total_specimens = len(self.specimens)
        if total_specimens <= 1:
            return 0.0
        
        # Count specimens by genus (reasonable level for diversity)
        genus_counts = defaultdict(int)
        for specimen_id, profile in self.specimens:
            genus_counts[profile.genus.value] += 1
        
        # Calculate Simpson's index: 1 - Σ(ni * (ni-1)) / (N * (N-1))
        sum_ni_squared = sum(count * (count - 1) for count in genus_counts.values())
        diversity = 1.0 - (sum_ni_squared / (total_specimens * (total_specimens - 1)))
        
        return diversity
    
    def export_taxonomy_report(self) -> Dict[str, Any]:
        """Generate comprehensive taxonomic analysis report."""
        
        species_distribution = self.get_species_distribution()
        phylogenetic_tree = self.generate_phylogenetic_tree()
        diversity_index = self.calculate_diversity_index()
        
        # Calculate category statistics
        phylum_stats = defaultdict(int)
        class_stats = defaultdict(int)
        purity_scores = []
        
        for specimen_id, profile in self.specimens:
            phylum_stats[profile.phylum.value] += 1
            class_stats[profile.humor_class.value] += 1
            purity_scores.append(profile.purity_score)
        
        return {
            "total_specimens": len(self.specimens),
            "diversity_index": diversity_index,
            "mean_purity_score": np.mean(purity_scores) if purity_scores else 0.0,
            "species_distribution": species_distribution,
            "phylum_distribution": dict(phylum_stats),
            "class_distribution": dict(class_stats),
            "phylogenetic_tree": phylogenetic_tree,
            "hybrid_specimens": [
                specimen_id for specimen_id, profile in self.specimens
                if len(profile.hybrid_elements) > 0
            ]
        }


# Convenience functions
def classify_single_joke(phenotype: Dict[str, float], 
                        context: Optional[Dict[str, str]] = None) -> TaxonomicProfile:
    """Classify a single joke specimen."""
    taxonomist = HumorTaxonomist()
    return taxonomist.classify_humor(phenotype, context)


def create_taxonomic_database() -> TaxonomicDatabase:
    """Factory function to create initialized taxonomic database."""
    return TaxonomicDatabase()


# Example usage and testing
if __name__ == "__main__":
    # Create database
    db = TaxonomicDatabase()
    
    # Example specimens
    observational_joke = {
        "relatability_index": 0.9,
        "cultural_specificity": 0.6,
        "setup_complexity": 0.4,
        "incongruity_resolution": 0.7,
        "everyday_struggles": 0.8,
        "timing_precision": 0.7
    }
    
    wordplay_joke = {
        "wordplay_sophistication": 0.9,
        "semantic_ambiguity": 0.8,
        "linguistic_economy": 0.7,
        "surprise_intensity": 0.6,
        "intellectual_sophistication": 0.7
    }
    
    # Classify specimens
    obs_profile = db.add_specimen("obs_001", observational_joke)
    word_profile = db.add_specimen("word_001", wordplay_joke)
    
    print("Taxonomic Classifications:")
    print("=" * 40)
    print(f"Observational: {obs_profile.get_binomial_nomenclature()}")
    print(f"  Full taxonomy: {obs_profile.get_taxonomic_string()}")
    print(f"  Purity score: {obs_profile.purity_score:.3f}")
    
    print(f"\nWordplay: {word_profile.get_binomial_nomenclature()}")
    print(f"  Full taxonomy: {word_profile.get_taxonomic_string()}")
    print(f"  Purity score: {word_profile.purity_score:.3f}")
    
    # Generate report
    report = db.export_taxonomy_report()
    print(f"\nDiversity Index: {report['diversity_index']:.3f}")
    print(f"Mean Purity: {report['mean_purity_score']:.3f}")