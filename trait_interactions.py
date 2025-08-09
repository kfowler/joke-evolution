"""
Trait Interaction Matrices and Gene Network Analysis
====================================================

This module implements complex gene-to-gene and trait-to-trait interaction
networks that govern emergent humor properties. Models epistatic effects,
regulatory cascades, and non-linear trait combinations that produce
sophisticated comedic phenotypes.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Set, Union, Callable
from enum import Enum
import json
from collections import defaultdict
import networkx as nx
from scipy import stats
import math


class InteractionType(Enum):
    """Types of gene/trait interactions."""
    ADDITIVE = "additive"              # Simple sum of effects
    MULTIPLICATIVE = "multiplicative"   # Product of effects  
    SYNERGISTIC = "synergistic"        # Greater than sum of parts
    ANTAGONISTIC = "antagonistic"      # Opposing/competing effects
    EPISTATIC = "epistatic"           # One gene masks another
    REGULATORY = "regulatory"          # One controls expression of another
    THRESHOLD = "threshold"           # Effect only above certain level
    COMPENSATORY = "compensatory"     # One compensates for weakness in another


class InteractionStrength(Enum):
    """Magnitude categories for interactions."""
    WEAK = 0.1
    MODERATE = 0.3
    STRONG = 0.6
    DOMINANT = 0.9


@dataclass
class TraitInteraction:
    """Represents interaction between two or more traits."""
    trait_ids: List[str]
    interaction_type: InteractionType
    strength: float
    direction: float  # -1 to 1, negative for inhibitory
    threshold: Optional[float] = None
    saturation_point: Optional[float] = None
    interaction_function: Optional[Callable] = None
    context_modifiers: Dict[str, float] = field(default_factory=dict)
    description: str = ""
    
    def calculate_effect(self, trait_values: Dict[str, float], 
                        context: Optional[Dict[str, float]] = None) -> float:
        """Calculate the emergent effect of this interaction."""
        
        # Get trait values for interaction participants
        values = []
        for trait_id in self.trait_ids:
            if trait_id in trait_values:
                values.append(trait_values[trait_id])
            else:
                values.append(0.0)  # Missing trait defaults to 0
        
        if not values:
            return 0.0
        
        # Apply threshold if specified
        if self.threshold is not None:
            if max(values) < self.threshold:
                return 0.0
        
        # Apply context modifiers
        context_multiplier = 1.0
        if context and self.context_modifiers:
            for context_key, modifier in self.context_modifiers.items():
                if context_key in context:
                    context_multiplier *= (1.0 + modifier * context[context_key])
        
        # Calculate base effect based on interaction type
        if self.interaction_function:
            base_effect = self.interaction_function(values)
        else:
            base_effect = self._calculate_standard_effect(values)
        
        # Apply strength, direction, and context
        final_effect = base_effect * self.strength * self.direction * context_multiplier
        
        # Apply saturation if specified
        if self.saturation_point is not None:
            final_effect = min(final_effect, self.saturation_point)
        
        return np.clip(final_effect, -1.0, 1.0)
    
    def _calculate_standard_effect(self, values: List[float]) -> float:
        """Calculate effect using standard interaction types."""
        
        if self.interaction_type == InteractionType.ADDITIVE:
            return sum(values)
        
        elif self.interaction_type == InteractionType.MULTIPLICATIVE:
            result = 1.0
            for value in values:
                result *= value
            return result
        
        elif self.interaction_type == InteractionType.SYNERGISTIC:
            # Synergy: effect greater than sum
            additive_effect = sum(values)
            multiplicative_bonus = np.prod(values) * 0.5
            return additive_effect + multiplicative_bonus
        
        elif self.interaction_type == InteractionType.ANTAGONISTIC:
            # Competition between traits
            if len(values) >= 2:
                dominant = max(values)
                subordinate = sum(values) - dominant
                return dominant - (subordinate * 0.3)
            return values[0] if values else 0.0
        
        elif self.interaction_type == InteractionType.EPISTATIC:
            # First trait masks others if above threshold
            if len(values) >= 2:
                if values[0] > 0.7:  # High expression masks others
                    return values[0]
                else:
                    return np.mean(values)
            return values[0] if values else 0.0
        
        elif self.interaction_type == InteractionType.REGULATORY:
            # First trait controls expression of others
            if len(values) >= 2:
                regulatory_strength = values[0]
                target_potential = np.mean(values[1:])
                return target_potential * regulatory_strength
            return values[0] if values else 0.0
        
        elif self.interaction_type == InteractionType.THRESHOLD:
            # Step function activation
            max_value = max(values) if values else 0.0
            threshold = self.threshold or 0.5
            return 1.0 if max_value > threshold else 0.0
        
        elif self.interaction_type == InteractionType.COMPENSATORY:
            # Weak traits get boosted, strong traits get diminished
            if len(values) >= 2:
                mean_val = np.mean(values)
                compensation = 0.0
                for val in values:
                    if val < mean_val:
                        compensation += (mean_val - val) * 0.3
                return mean_val + compensation
            return values[0] if values else 0.0
        
        # Default to additive
        return sum(values)


class InteractionNetwork:
    """Network of trait interactions forming complex humor emergence patterns."""
    
    def __init__(self):
        self.interactions: List[TraitInteraction] = []
        self.network_graph: Optional[nx.DiGraph] = None
        self.interaction_cache: Dict[str, float] = {}
        
        # Initialize core interaction set
        self._initialize_core_interactions()
        self._build_network_graph()
    
    def _initialize_core_interactions(self):
        """Define the core set of trait interactions for humor generation."""
        
        # STRUCTURAL-COGNITIVE INTERACTIONS
        self.interactions.extend([
            TraitInteraction(
                trait_ids=["setup_arch", "incongruity_resolver"],
                interaction_type=InteractionType.SYNERGISTIC,
                strength=0.7,
                direction=1.0,
                description="Complex setup amplifies incongruity resolution satisfaction"
            ),
            
            TraitInteraction(
                trait_ids=["punchline_force", "expectation_subverter", "surprise_amplifier"],
                interaction_type=InteractionType.MULTIPLICATIVE,
                strength=0.8,
                direction=1.0,
                description="Punchline impact multiplied by expectation violation and surprise"
            ),
            
            TraitInteraction(
                trait_ids=["narrative_flow", "cognitive_load_balancer"],
                interaction_type=InteractionType.COMPENSATORY,
                strength=0.6,
                direction=1.0,
                description="Story coherence compensates for high cognitive demands"
            ),
            
            TraitInteraction(
                trait_ids=["callback_weaving", "pattern_breaker"],
                interaction_type=InteractionType.ANTAGONISTIC,
                strength=0.4,
                direction=1.0,
                description="Callbacks vs pattern disruption create productive tension"
            )
        ])
        
        # LINGUISTIC-COGNITIVE INTERACTIONS
        self.interactions.extend([
            TraitInteraction(
                trait_ids=["wordplay_engine", "semantic_multiplexer", "aha_generator"],
                interaction_type=InteractionType.SYNERGISTIC,
                strength=0.9,
                direction=1.0,
                threshold=0.4,
                description="Wordplay + multiple meanings create insight moments"
            ),
            
            TraitInteraction(
                trait_ids=["phonetic_processor", "rhythm_generator"],
                interaction_type=InteractionType.MULTIPLICATIVE,
                strength=0.6,
                direction=1.0,
                description="Sound patterns reinforce rhythmic delivery"
            ),
            
            TraitInteraction(
                trait_ids=["economy_optimizer", "setup_arch"],
                interaction_type=InteractionType.ANTAGONISTIC,
                strength=0.5,
                direction=1.0,
                description="Linguistic economy opposes complex setup structures"
            ),
            
            TraitInteraction(
                trait_ids=["register_shifter", "cultural_depth_sensor"],
                interaction_type=InteractionType.ADDITIVE,
                strength=0.4,
                direction=1.0,
                description="Language formality changes enhance cultural specificity"
            )
        ])
        
        # EMOTIONAL-TEMPORAL INTERACTIONS  
        self.interactions.extend([
            TraitInteraction(
                trait_ids=["tension_builder", "tension_releaser", "pause_optimizer"],
                interaction_type=InteractionType.REGULATORY,
                strength=0.9,
                direction=1.0,
                description="Tension building controls the effectiveness of release and pauses"
            ),
            
            TraitInteraction(
                trait_ids=["surprise_amplifier", "timing_precision"],
                interaction_type=InteractionType.MULTIPLICATIVE,
                strength=0.8,
                direction=1.0,
                description="Surprise intensity multiplied by precise timing"
            ),
            
            TraitInteraction(
                trait_ids=["relatability_matcher", "empathy_activator", "joy_inducer"],
                interaction_type=InteractionType.SYNERGISTIC,
                strength=0.7,
                direction=1.0,
                description="Relatability + empathy create enhanced joy response"
            ),
            
            TraitInteraction(
                trait_ids=["embarrassment_modulator", "schadenfreude_limiter"],
                interaction_type=InteractionType.COMPENSATORY,
                strength=0.8,
                direction=1.0,
                description="Ethical limits compensate for cruelty tendencies"
            )
        ])
        
        # CULTURAL-META INTERACTIONS
        self.interactions.extend([
            TraitInteraction(
                trait_ids=["zeitgeist_detector", "meme_generator", "adaptability_engine"],
                interaction_type=InteractionType.SYNERGISTIC,
                strength=0.8,
                direction=1.0,
                description="Cultural awareness + adaptability create viral content"
            ),
            
            TraitInteraction(
                trait_ids=["meta_awareness", "genre_conformity_controller"],
                interaction_type=InteractionType.ANTAGONISTIC,
                strength=0.6,
                direction=1.0,
                description="Self-awareness opposes conventional genre expectations"
            ),
            
            TraitInteraction(
                trait_ids=["originality_driver", "reference_translator"],
                interaction_type=InteractionType.THRESHOLD,
                strength=0.7,
                direction=1.0,
                threshold=0.6,
                description="High originality reduces need for accessible references"
            ),
            
            TraitInteraction(
                trait_ids=["taboo_navigator", "universal_translator"],
                interaction_type=InteractionType.COMPENSATORY,
                strength=0.5,
                direction=1.0,
                description="Universal appeal compensates for edgy content risks"
            )
        ])
        
        # CROSS-DOMAIN EMERGENT INTERACTIONS
        self.interactions.extend([
            TraitInteraction(
                trait_ids=["incongruity_resolver", "cultural_depth_sensor", "timing_precision"],
                interaction_type=InteractionType.MULTIPLICATIVE,
                strength=0.6,
                direction=1.0,
                description="Cultural incongruity resolution enhanced by perfect timing"
            ),
            
            TraitInteraction(
                trait_ids=["wordplay_engine", "surprise_amplifier", "quotability_enhancer"],
                interaction_type=InteractionType.SYNERGISTIC,
                strength=0.7,
                direction=1.0,
                description="Clever wordplay + surprise creates memorable quotes"
            ),
            
            TraitInteraction(
                trait_ids=["assumption_challenger", "tension_releaser", "joy_inducer"],
                interaction_type=InteractionType.REGULATORY,
                strength=0.8,
                direction=1.0,
                description="Challenging assumptions requires emotional payoff for acceptance"
            ),
            
            TraitInteraction(
                trait_ids=["format_innovation", "audience_rapport", "adaptability_engine"],
                interaction_type=InteractionType.SYNERGISTIC,
                strength=0.5,
                direction=1.0,
                threshold=0.4,
                description="Structural innovation requires audience connection and flexibility"
            )
        ])
        
        # REGULATORY CASCADE INTERACTIONS
        self.interactions.extend([
            TraitInteraction(
                trait_ids=["cognitive_load_balancer", "setup_arch", "wordplay_engine", "cultural_depth_sensor"],
                interaction_type=InteractionType.REGULATORY,
                strength=0.9,
                direction=1.0,
                description="Cognitive load manager regulates complexity across multiple domains"
            ),
            
            TraitInteraction(
                trait_ids=["rhythm_generator", "timing_precision", "pace_modulator", "beat_syncopator"],
                interaction_type=InteractionType.REGULATORY,
                strength=0.8,
                direction=1.0,
                description="Master rhythm controller coordinates all temporal elements"
            ),
            
            TraitInteraction(
                trait_ids=["joy_inducer", "surprise_amplifier", "relatability_matcher", "tension_releaser"],
                interaction_type=InteractionType.REGULATORY,
                strength=0.7,
                direction=1.0,
                description="Joy induction coordinates emotional response cascade"
            )
        ])
        
        # INHIBITORY/COMPETITIVE INTERACTIONS
        self.interactions.extend([
            TraitInteraction(
                trait_ids=["originality_driver", "relatability_matcher"],
                interaction_type=InteractionType.ANTAGONISTIC,
                strength=0.4,
                direction=1.0,
                description="High originality can reduce immediate relatability"
            ),
            
            TraitInteraction(
                trait_ids=["wordplay_engine", "universal_translator"],
                interaction_type=InteractionType.ANTAGONISTIC,
                strength=0.3,
                direction=1.0,
                description="Complex wordplay resists universal translation"
            ),
            
            TraitInteraction(
                trait_ids=["cultural_depth_sensor", "adaptability_engine"],
                interaction_type=InteractionType.ANTAGONISTIC,
                strength=0.2,
                direction=1.0,
                description="Deep cultural specificity limits broad adaptability"
            )
        ])
    
    def _build_network_graph(self):
        """Construct NetworkX graph representation of trait interactions."""
        self.network_graph = nx.DiGraph()
        
        # Add nodes for all unique traits
        all_traits = set()
        for interaction in self.interactions:
            all_traits.update(interaction.trait_ids)
        
        self.network_graph.add_nodes_from(all_traits)
        
        # Add edges for interactions
        for i, interaction in enumerate(self.interactions):
            if len(interaction.trait_ids) == 2:
                # Binary interaction - direct edge
                source, target = interaction.trait_ids
                self.network_graph.add_edge(
                    source, target,
                    interaction_id=i,
                    weight=interaction.strength * interaction.direction,
                    type=interaction.interaction_type.value
                )
            elif len(interaction.trait_ids) > 2:
                # Multi-way interaction - create hub node
                hub_name = f"interaction_{i}_hub"
                self.network_graph.add_node(hub_name, interaction_hub=True)
                
                # Connect all participants to hub
                for trait in interaction.trait_ids:
                    self.network_graph.add_edge(
                        trait, hub_name,
                        interaction_id=i,
                        weight=interaction.strength * interaction.direction,
                        type=interaction.interaction_type.value
                    )
    
    def calculate_network_effects(self, base_traits: Dict[str, float],
                                 context: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """Calculate emergent trait values after all network interactions."""
        
        # Start with base trait values
        current_traits = base_traits.copy()
        emergent_traits = {}
        
        # Apply interactions iteratively until convergence
        max_iterations = 50
        convergence_threshold = 0.001
        
        for iteration in range(max_iterations):
            previous_traits = current_traits.copy()
            
            # Apply each interaction
            for interaction in self.interactions:
                effect = interaction.calculate_effect(current_traits, context)
                
                # Distribute effect to all participating traits
                for trait_id in interaction.trait_ids:
                    if trait_id in current_traits:
                        # Weighted update based on interaction strength
                        update_weight = 0.1  # Damping factor for stability
                        current_traits[trait_id] += effect * update_weight
                        current_traits[trait_id] = np.clip(current_traits[trait_id], 0.0, 1.0)
            
            # Check for convergence
            total_change = sum(abs(current_traits.get(k, 0) - previous_traits.get(k, 0)) 
                             for k in set(current_traits.keys()) | set(previous_traits.keys()))
            
            if total_change < convergence_threshold:
                break
        
        # Calculate emergent properties not in base traits
        emergent_traits = self._calculate_emergent_properties(current_traits, context)
        
        # Combine stabilized traits with emergent properties
        final_traits = current_traits.copy()
        final_traits.update(emergent_traits)
        
        return final_traits
    
    def _calculate_emergent_properties(self, traits: Dict[str, float], 
                                     context: Optional[Dict[str, float]]) -> Dict[str, float]:
        """Calculate higher-order emergent properties from trait combinations."""
        
        emergent = {}
        
        # COMEDIC INTELLIGENCE - Meta-cognitive humor awareness
        intelligence_components = [
            traits.get("meta_awareness", 0) * 0.3,
            traits.get("assumption_challenger", 0) * 0.3,
            traits.get("originality_driver", 0) * 0.2,
            traits.get("cognitive_load_balancer", 0) * 0.2
        ]
        emergent["comedic_intelligence"] = sum(intelligence_components)
        
        # AUDIENCE EMPATHY - Deep connection with audience psychology
        empathy_components = [
            traits.get("relatability_matcher", 0) * 0.4,
            traits.get("empathy_activator", 0) * 0.3,
            traits.get("universal_translator", 0) * 0.2,
            traits.get("adaptability_engine", 0) * 0.1
        ]
        emergent["audience_empathy"] = sum(empathy_components)
        
        # CREATIVE TENSION - Productive conflict between opposing forces
        tension_sources = [
            abs(traits.get("originality_driver", 0) - traits.get("genre_conformity_controller", 0)),
            abs(traits.get("cultural_depth_sensor", 0) - traits.get("universal_translator", 0)),
            abs(traits.get("wordplay_engine", 0) - traits.get("economy_optimizer", 0))
        ]
        emergent["creative_tension"] = np.mean(tension_sources) * 0.8  # Tension is productive but not maximal
        
        # FLOW STATE - Optimal performance conditions
        flow_components = [
            traits.get("rhythm_generator", 0) * 0.25,
            traits.get("timing_precision", 0) * 0.25,
            traits.get("cognitive_load_balancer", 0) * 0.2,
            traits.get("joy_inducer", 0) * 0.15,
            traits.get("audience_rapport", 0) * 0.15
        ]
        emergent["flow_state"] = sum(flow_components)
        
        # VIRAL POTENTIAL - Likelihood of widespread cultural transmission
        viral_components = [
            traits.get("meme_generator", 0) * 0.3,
            traits.get("quotability_enhancer", 0) * 0.25,
            traits.get("zeitgeist_detector", 0) * 0.2,
            traits.get("surprise_amplifier", 0) * 0.15,
            traits.get("adaptability_engine", 0) * 0.1
        ]
        emergent["viral_potential"] = sum(viral_components)
        
        # COMEDIC MATURITY - Sophisticated understanding of humor craft
        maturity_components = [
            traits.get("assumption_challenger", 0) * 0.25,
            traits.get("taboo_navigator", 0) * 0.2,
            traits.get("schadenfreude_limiter", 0) * 0.2,
            traits.get("cognitive_load_balancer", 0) * 0.15,
            traits.get("meta_awareness", 0) * 0.1,
            traits.get("universal_translator", 0) * 0.1
        ]
        emergent["comedic_maturity"] = sum(maturity_components)
        
        # AUTHENTICITY - Genuine personal voice vs performative facade
        authenticity_components = [
            traits.get("relatability_matcher", 0) * 0.3,
            (1.0 - traits.get("format_innovation", 0)) * 0.2,  # Less gimmicky = more authentic
            traits.get("empathy_activator", 0) * 0.2,
            (1.0 - traits.get("meme_generator", 0)) * 0.15,   # Less try-hard viral = more authentic
            traits.get("joy_inducer", 0) * 0.15
        ]
        emergent["authenticity"] = sum(authenticity_components)
        
        return emergent
    
    def analyze_interaction_strength(self, trait1: str, trait2: str) -> Dict[str, Union[float, str]]:
        """Analyze the interaction strength between two specific traits."""
        
        direct_interactions = []
        indirect_paths = []
        
        # Find direct interactions
        for interaction in self.interactions:
            if trait1 in interaction.trait_ids and trait2 in interaction.trait_ids:
                direct_interactions.append(interaction)
        
        # Find indirect paths through network
        if self.network_graph and trait1 in self.network_graph and trait2 in self.network_graph:
            try:
                paths = list(nx.all_shortest_paths(self.network_graph, trait1, trait2))
                for path in paths[:5]:  # Limit to 5 shortest paths
                    if len(path) <= 4:  # Only consider paths up to 3 intermediary nodes
                        indirect_paths.append(path)
            except nx.NetworkXNoPath:
                pass
        
        # Calculate total interaction strength
        direct_strength = sum(abs(inter.strength * inter.direction) for inter in direct_interactions)
        
        indirect_strength = 0.0
        for path in indirect_paths:
            path_strength = 1.0
            for i in range(len(path) - 1):
                if self.network_graph.has_edge(path[i], path[i+1]):
                    edge_data = self.network_graph[path[i]][path[i+1]]
                    path_strength *= abs(edge_data.get('weight', 0.1))
            indirect_strength += path_strength * (0.5 ** (len(path) - 2))  # Decay by path length
        
        total_strength = direct_strength + indirect_strength
        
        # Determine interaction nature
        if direct_interactions:
            primary_type = max(direct_interactions, key=lambda x: abs(x.strength * x.direction)).interaction_type.value
        else:
            primary_type = "indirect"
        
        return {
            "direct_strength": direct_strength,
            "indirect_strength": indirect_strength,
            "total_strength": total_strength,
            "primary_type": primary_type,
            "num_direct": len(direct_interactions),
            "num_paths": len(indirect_paths),
            "relationship": "strong" if total_strength > 0.5 else "moderate" if total_strength > 0.2 else "weak"
        }
    
    def find_interaction_clusters(self) -> Dict[str, List[str]]:
        """Identify clusters of highly interacting traits."""
        
        if not self.network_graph:
            return {}
        
        # Use community detection to find clusters
        undirected = self.network_graph.to_undirected()
        
        # Remove interaction hub nodes for cleaner clustering
        trait_graph = undirected.copy()
        hub_nodes = [node for node, data in trait_graph.nodes(data=True) 
                    if data.get('interaction_hub', False)]
        trait_graph.remove_nodes_from(hub_nodes)
        
        # Simple clustering based on edge weights
        clusters = {}
        visited = set()
        cluster_id = 0
        
        for node in trait_graph.nodes():
            if node not in visited:
                cluster = self._expand_cluster(node, trait_graph, visited, weight_threshold=0.3)
                if len(cluster) > 1:
                    clusters[f"cluster_{cluster_id}"] = cluster
                    cluster_id += 1
        
        return clusters
    
    def _expand_cluster(self, start_node: str, graph: nx.Graph, 
                       visited: Set[str], weight_threshold: float) -> List[str]:
        """Expand cluster from seed node based on edge weights."""
        cluster = [start_node]
        visited.add(start_node)
        queue = [start_node]
        
        while queue:
            current = queue.pop(0)
            
            for neighbor in graph.neighbors(current):
                if neighbor not in visited:
                    edge_data = graph[current][neighbor]
                    if abs(edge_data.get('weight', 0)) >= weight_threshold:
                        cluster.append(neighbor)
                        visited.add(neighbor)
                        queue.append(neighbor)
        
        return cluster
    
    def generate_interaction_report(self, base_traits: Dict[str, float]) -> Dict[str, any]:
        """Generate comprehensive interaction analysis report."""
        
        # Calculate network effects
        final_traits = self.calculate_network_effects(base_traits)
        
        # Find strongest interactions
        strongest_interactions = sorted(
            self.interactions,
            key=lambda x: abs(x.strength * x.direction),
            reverse=True
        )[:10]
        
        # Identify interaction clusters
        clusters = self.find_interaction_clusters()
        
        # Calculate network statistics
        network_stats = {}
        if self.network_graph:
            network_stats = {
                "num_nodes": self.network_graph.number_of_nodes(),
                "num_edges": self.network_graph.number_of_edges(),
                "density": nx.density(self.network_graph),
                "avg_clustering": nx.average_clustering(self.network_graph.to_undirected())
            }
        
        # Trait change analysis
        trait_changes = {}
        for trait_id in base_traits:
            original = base_traits[trait_id]
            final = final_traits.get(trait_id, original)
            change = final - original
            if abs(change) > 0.01:  # Only report meaningful changes
                trait_changes[trait_id] = {
                    "original": original,
                    "final": final,
                    "change": change,
                    "percent_change": (change / original * 100) if original > 0 else 0
                }
        
        return {
            "network_statistics": network_stats,
            "strongest_interactions": [
                {
                    "traits": inter.trait_ids,
                    "type": inter.interaction_type.value,
                    "strength": inter.strength,
                    "direction": inter.direction,
                    "description": inter.description
                } for inter in strongest_interactions
            ],
            "interaction_clusters": clusters,
            "trait_changes": trait_changes,
            "emergent_properties": {
                k: v for k, v in final_traits.items() 
                if k not in base_traits and k.startswith(('comedic_', 'audience_', 'creative_', 'flow_', 'viral_', 'authenticity'))
            },
            "total_interactions": len(self.interactions)
        }


class InteractionEvolution:
    """Manages evolution and adaptation of interaction networks over time."""
    
    def __init__(self, base_network: InteractionNetwork):
        self.base_network = base_network
        self.evolution_history: List[Dict] = []
    
    def evolve_interactions(self, performance_data: List[Dict[str, float]], 
                           success_threshold: float = 0.7) -> InteractionNetwork:
        """Evolve interaction network based on performance feedback."""
        
        # Analyze which interactions correlate with success
        successful_patterns = self._identify_successful_patterns(performance_data, success_threshold)
        
        # Create evolved network
        evolved_network = InteractionNetwork()
        evolved_network.interactions = self.base_network.interactions.copy()
        
        # Strengthen successful interaction patterns
        for pattern in successful_patterns:
            self._strengthen_interaction_pattern(evolved_network, pattern)
        
        # Add novel interactions based on emergent patterns
        novel_interactions = self._generate_novel_interactions(successful_patterns)
        evolved_network.interactions.extend(novel_interactions)
        
        # Rebuild network graph
        evolved_network._build_network_graph()
        
        # Record evolution step
        self.evolution_history.append({
            "timestamp": len(self.evolution_history),
            "successful_patterns": len(successful_patterns),
            "novel_interactions": len(novel_interactions),
            "total_interactions": len(evolved_network.interactions)
        })
        
        return evolved_network
    
    def _identify_successful_patterns(self, performance_data: List[Dict[str, float]], 
                                    threshold: float) -> List[Dict[str, any]]:
        """Identify trait patterns that correlate with high performance."""
        
        successful_patterns = []
        
        # Group performances by success level
        successful_cases = [p for p in performance_data if p.get("overall_fitness", 0) >= threshold]
        failed_cases = [p for p in performance_data if p.get("overall_fitness", 0) < threshold]
        
        if not successful_cases:
            return []
        
        # Find trait combinations that differentiate successful cases
        for trait_combo in self._generate_trait_combinations(successful_cases[0].keys(), max_size=3):
            success_correlation = self._calculate_pattern_correlation(
                trait_combo, successful_cases, failed_cases
            )
            
            if success_correlation > 0.3:  # Threshold for meaningful correlation
                successful_patterns.append({
                    "traits": trait_combo,
                    "correlation": success_correlation,
                    "avg_success_values": self._get_average_values(trait_combo, successful_cases),
                    "avg_failure_values": self._get_average_values(trait_combo, failed_cases)
                })
        
        return sorted(successful_patterns, key=lambda x: x["correlation"], reverse=True)[:10]
    
    def _generate_trait_combinations(self, trait_names: List[str], max_size: int = 3) -> List[List[str]]:
        """Generate combinations of traits for pattern analysis."""
        from itertools import combinations
        
        trait_combos = []
        for size in range(2, max_size + 1):
            for combo in combinations(trait_names, size):
                trait_combos.append(list(combo))
        
        return trait_combos[:50]  # Limit to prevent explosion
    
    def _calculate_pattern_correlation(self, traits: List[str], 
                                     successful: List[Dict], failed: List[Dict]) -> float:
        """Calculate correlation between trait pattern and success."""
        
        if not successful or not failed:
            return 0.0
        
        # Calculate pattern strength for successful vs failed cases
        success_strengths = []
        for case in successful:
            strength = np.mean([case.get(trait, 0) for trait in traits])
            success_strengths.append(strength)
        
        failure_strengths = []
        for case in failed:
            strength = np.mean([case.get(trait, 0) for trait in traits])
            failure_strengths.append(strength)
        
        # Use t-test to measure separation
        if len(success_strengths) > 1 and len(failure_strengths) > 1:
            t_stat, p_value = stats.ttest_ind(success_strengths, failure_strengths)
            correlation = abs(t_stat) / (1 + abs(t_stat))  # Normalized correlation measure
            return correlation if p_value < 0.1 else 0.0
        else:
            # Simple difference measure
            success_mean = np.mean(success_strengths) if success_strengths else 0
            failure_mean = np.mean(failure_strengths) if failure_strengths else 0
            return abs(success_mean - failure_mean)
    
    def _get_average_values(self, traits: List[str], cases: List[Dict]) -> Dict[str, float]:
        """Get average values for traits across cases."""
        if not cases:
            return {trait: 0.0 for trait in traits}
        
        averages = {}
        for trait in traits:
            values = [case.get(trait, 0) for case in cases]
            averages[trait] = np.mean(values)
        
        return averages
    
    def _strengthen_interaction_pattern(self, network: InteractionNetwork, pattern: Dict) -> None:
        """Strengthen existing interactions that match successful pattern."""
        
        pattern_traits = set(pattern["traits"])
        
        for interaction in network.interactions:
            interaction_traits = set(interaction.trait_ids)
            
            # If interaction involves pattern traits, strengthen it
            if len(pattern_traits & interaction_traits) >= 2:
                boost_factor = pattern["correlation"] * 0.2
                interaction.strength = min(interaction.strength + boost_factor, 1.0)
    
    def _generate_novel_interactions(self, successful_patterns: List[Dict]) -> List[TraitInteraction]:
        """Generate new interactions based on successful patterns."""
        
        novel_interactions = []
        
        for pattern in successful_patterns[:5]:  # Top 5 patterns
            traits = pattern["traits"]
            correlation = pattern["correlation"]
            
            # Create synergistic interaction for highly correlated patterns
            if correlation > 0.5 and len(traits) >= 2:
                novel_interaction = TraitInteraction(
                    trait_ids=traits,
                    interaction_type=InteractionType.SYNERGISTIC,
                    strength=correlation * 0.8,
                    direction=1.0,
                    description=f"Evolved synergy between {', '.join(traits)} (correlation: {correlation:.3f})"
                )
                novel_interactions.append(novel_interaction)
        
        return novel_interactions


# Factory functions
def create_interaction_network() -> InteractionNetwork:
    """Create initialized interaction network."""
    return InteractionNetwork()


def analyze_trait_interactions(traits: Dict[str, float], 
                              context: Optional[Dict[str, float]] = None) -> Dict[str, any]:
    """Convenience function to analyze trait interactions."""
    network = create_interaction_network()
    return network.generate_interaction_report(traits)


# Example usage and testing
if __name__ == "__main__":
    # Create interaction network
    network = create_interaction_network()
    
    # Example trait values
    test_traits = {
        "setup_arch": 0.6,
        "incongruity_resolver": 0.8,
        "wordplay_engine": 0.7,
        "semantic_multiplexer": 0.5,
        "timing_precision": 0.9,
        "surprise_amplifier": 0.7,
        "relatability_matcher": 0.8,
        "joy_inducer": 0.6
    }
    
    # Analyze interactions
    report = network.generate_interaction_report(test_traits)
    
    print("Trait Interaction Analysis")
    print("=" * 40)
    print(f"Network has {report['network_statistics']['num_nodes']} nodes and {report['network_statistics']['num_edges']} edges")
    print(f"Network density: {report['network_statistics']['density']:.3f}")
    
    print("\nStrongest Interactions:")
    for interaction in report['strongest_interactions'][:5]:
        print(f"  {' + '.join(interaction['traits'])}: {interaction['type']} (strength: {interaction['strength']:.3f})")
    
    print("\nEmergent Properties:")
    for prop, value in report['emergent_properties'].items():
        print(f"  {prop}: {value:.3f}")
    
    print("\nSignificant Trait Changes:")
    for trait, change_data in list(report['trait_changes'].items())[:5]:
        print(f"  {trait}: {change_data['original']:.3f} → {change_data['final']:.3f} ({change_data['change']:+.3f})")