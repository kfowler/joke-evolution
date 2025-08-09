"""
Joke Genome Architecture
========================

This module defines the complete genetic structure for humor evolution,
implementing a 7-chromosome system that encodes all aspects of comedic traits
from basic structure to meta-cognitive properties.

Each chromosome contains specialized gene sequences that control different
aspects of humor expression, with complex interaction patterns that mirror
biological genetic systems.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Union, Any
from enum import Enum
import random
import json
from abc import ABC, abstractmethod


class ChromosomeType(Enum):
    STRUCTURAL = "structural"      # Core joke architecture
    LINGUISTIC = "linguistic"      # Language manipulation
    COGNITIVE = "cognitive"        # Mental processing
    EMOTIONAL = "emotional"        # Feeling induction
    CULTURAL = "cultural"          # Context awareness
    TEMPORAL = "temporal"          # Timing control
    META = "meta"                 # Self-reference


class GeneType(Enum):
    REGULATORY = "regulatory"      # Controls expression of other genes
    STRUCTURAL = "structural"      # Direct trait encoding
    MODIFIER = "modifier"         # Modifies other gene effects
    EPISTATIC = "epistatic"       # Interacts with multiple genes


@dataclass
class Gene:
    """Single gene encoding a specific humor trait."""
    gene_id: str
    gene_type: GeneType
    chromosome: ChromosomeType
    alleles: List[float]          # Gene variants (0.0-1.0 values)
    expression_level: float       # How strongly gene is expressed
    regulatory_targets: List[str] = field(default_factory=list)
    interaction_coefficients: Dict[str, float] = field(default_factory=dict)
    mutation_rate: float = 0.1
    description: str = ""
    
    def mutate(self, intensity: float = 1.0) -> 'Gene':
        """Create mutated copy of gene."""
        new_gene = Gene(
            gene_id=self.gene_id,
            gene_type=self.gene_type,
            chromosome=self.chromosome,
            alleles=self.alleles.copy(),
            expression_level=self.expression_level,
            regulatory_targets=self.regulatory_targets.copy(),
            interaction_coefficients=self.interaction_coefficients.copy(),
            mutation_rate=self.mutation_rate,
            description=self.description
        )
        
        # Mutate alleles
        for i in range(len(new_gene.alleles)):
            if random.random() < self.mutation_rate * intensity:
                mutation_strength = random.gauss(0, 0.1 * intensity)
                new_gene.alleles[i] = np.clip(
                    new_gene.alleles[i] + mutation_strength, 0.0, 1.0
                )
        
        # Mutate expression level
        if random.random() < self.mutation_rate * intensity * 0.5:
            expression_mutation = random.gauss(0, 0.05 * intensity)
            new_gene.expression_level = np.clip(
                new_gene.expression_level + expression_mutation, 0.0, 1.0
            )
        
        return new_gene
    
    def get_phenotypic_value(self) -> float:
        """Calculate the phenotypic contribution of this gene."""
        # Dominance model: strongest allele has most influence
        dominant_allele = max(self.alleles) if self.alleles else 0.0
        recessive_contribution = np.mean(self.alleles) * 0.2 if len(self.alleles) > 1 else 0.0
        
        base_value = dominant_allele + recessive_contribution
        return base_value * self.expression_level


@dataclass
class Chromosome:
    """Collection of genes controlling related humor traits."""
    chromosome_type: ChromosomeType
    genes: List[Gene]
    crossover_hotspots: List[int] = field(default_factory=list)  # Preferred recombination sites
    inversion_regions: List[Tuple[int, int]] = field(default_factory=list)
    
    def __post_init__(self):
        """Initialize crossover hotspots based on gene boundaries."""
        if not self.crossover_hotspots:
            # Place hotspots between genes and at quarter points
            self.crossover_hotspots = []
            for i in range(1, len(self.genes)):
                self.crossover_hotspots.append(i)
            
            # Add some random hotspots for finer recombination
            for _ in range(len(self.genes) // 3):
                self.crossover_hotspots.append(
                    random.randint(0, len(self.genes) - 1)
                )
    
    def crossover(self, other: 'Chromosome', crossover_rate: float = 0.7) -> Tuple['Chromosome', 'Chromosome']:
        """Perform genetic recombination with another chromosome."""
        if self.chromosome_type != other.chromosome_type:
            raise ValueError("Cannot cross chromosomes of different types")
        
        if random.random() > crossover_rate:
            return self, other  # No crossover
        
        # Choose crossover point from hotspots
        crossover_point = random.choice(self.crossover_hotspots)
        crossover_point = min(crossover_point, len(self.genes) - 1, len(other.genes) - 1)
        
        # Create offspring chromosomes
        offspring1_genes = self.genes[:crossover_point] + other.genes[crossover_point:]
        offspring2_genes = other.genes[:crossover_point] + self.genes[crossover_point:]
        
        offspring1 = Chromosome(
            chromosome_type=self.chromosome_type,
            genes=offspring1_genes,
            crossover_hotspots=self.crossover_hotspots.copy()
        )
        
        offspring2 = Chromosome(
            chromosome_type=self.chromosome_type,
            genes=offspring2_genes,
            crossover_hotspots=other.crossover_hotspots.copy()
        )
        
        return offspring1, offspring2
    
    def mutate(self, mutation_rate: float = 0.1) -> 'Chromosome':
        """Create mutated copy of chromosome."""
        mutated_genes = []
        for gene in self.genes:
            if random.random() < mutation_rate:
                mutated_genes.append(gene.mutate())
            else:
                mutated_genes.append(gene)
        
        # Occasionally invert gene segments
        if random.random() < mutation_rate * 0.1:
            if len(mutated_genes) > 2:
                start = random.randint(0, len(mutated_genes) - 2)
                end = random.randint(start + 1, len(mutated_genes))
                mutated_genes[start:end] = reversed(mutated_genes[start:end])
        
        return Chromosome(
            chromosome_type=self.chromosome_type,
            genes=mutated_genes,
            crossover_hotspots=self.crossover_hotspots.copy()
        )
    
    def get_expression_profile(self) -> Dict[str, float]:
        """Get phenotypic values for all genes in chromosome."""
        return {gene.gene_id: gene.get_phenotypic_value() for gene in self.genes}


class JokeGenome:
    """Complete genetic blueprint for a humor organism."""
    
    def __init__(self, chromosomes: Optional[Dict[ChromosomeType, Chromosome]] = None):
        if chromosomes is None:
            self.chromosomes = self._initialize_default_genome()
        else:
            self.chromosomes = chromosomes
        
        self.fitness_cache: Optional[np.ndarray] = None
        self.generation = 0
        self.parent_ids: List[str] = []
        self.genome_id = self._generate_genome_id()
    
    def _generate_genome_id(self) -> str:
        """Generate unique identifier for this genome."""
        return f"genome_{random.randint(10000, 99999)}"
    
    def _initialize_default_genome(self) -> Dict[ChromosomeType, Chromosome]:
        """Create default genome with all 7 chromosomes."""
        chromosomes = {}
        
        # STRUCTURAL CHROMOSOME - Core joke architecture
        structural_genes = [
            Gene("setup_arch", GeneType.STRUCTURAL, ChromosomeType.STRUCTURAL,
                 alleles=[0.5, 0.3], expression_level=0.8,
                 description="Controls setup complexity and structure"),
            Gene("punchline_force", GeneType.STRUCTURAL, ChromosomeType.STRUCTURAL,
                 alleles=[0.7, 0.6], expression_level=0.9,
                 description="Determines punchline impact mechanics"),
            Gene("narrative_flow", GeneType.STRUCTURAL, ChromosomeType.STRUCTURAL,
                 alleles=[0.6, 0.4], expression_level=0.7,
                 description="Manages story coherence and logic"),
            Gene("callback_weaving", GeneType.MODIFIER, ChromosomeType.STRUCTURAL,
                 alleles=[0.3, 0.2], expression_level=0.5,
                 description="Controls self-referential elements"),
            Gene("format_innovation", GeneType.EPISTATIC, ChromosomeType.STRUCTURAL,
                 alleles=[0.4, 0.6], expression_level=0.6,
                 interaction_coefficients={"meta_awareness": 0.3},
                 description="Drives structural experimentation"),
            Gene("premise_development", GeneType.REGULATORY, ChromosomeType.STRUCTURAL,
                 alleles=[0.5, 0.5], expression_level=0.75,
                 regulatory_targets=["setup_arch", "narrative_flow"],
                 description="Regulates premise expansion patterns")
        ]
        chromosomes[ChromosomeType.STRUCTURAL] = Chromosome(
            ChromosomeType.STRUCTURAL, structural_genes
        )
        
        # LINGUISTIC CHROMOSOME - Language manipulation
        linguistic_genes = [
            Gene("wordplay_engine", GeneType.STRUCTURAL, ChromosomeType.LINGUISTIC,
                 alleles=[0.4, 0.3, 0.5], expression_level=0.65,
                 description="Generates linguistic humor through word manipulation"),
            Gene("phonetic_processor", GeneType.STRUCTURAL, ChromosomeType.LINGUISTIC,
                 alleles=[0.3, 0.4], expression_level=0.55,
                 description="Creates sound-based humor patterns"),
            Gene("semantic_multiplexer", GeneType.EPISTATIC, ChromosomeType.LINGUISTIC,
                 alleles=[0.5, 0.3], expression_level=0.7,
                 interaction_coefficients={"cognitive_resolution": 0.4},
                 description="Manages multiple meaning layers"),
            Gene("register_shifter", GeneType.MODIFIER, ChromosomeType.LINGUISTIC,
                 alleles=[0.4, 0.6], expression_level=0.6,
                 description="Controls formality/style transitions"),
            Gene("economy_optimizer", GeneType.REGULATORY, ChromosomeType.LINGUISTIC,
                 alleles=[0.7, 0.8], expression_level=0.8,
                 regulatory_targets=["wordplay_engine", "semantic_multiplexer"],
                 description="Maximizes humor density per word"),
            Gene("dialect_adapter", GeneType.MODIFIER, ChromosomeType.LINGUISTIC,
                 alleles=[0.5, 0.4], expression_level=0.6,
                 description="Adjusts language for different audiences")
        ]
        chromosomes[ChromosomeType.LINGUISTIC] = Chromosome(
            ChromosomeType.LINGUISTIC, linguistic_genes
        )
        
        # COGNITIVE CHROMOSOME - Mental processing
        cognitive_genes = [
            Gene("incongruity_resolver", GeneType.STRUCTURAL, ChromosomeType.COGNITIVE,
                 alleles=[0.8, 0.7], expression_level=0.9,
                 description="Manages contradiction resolution for humor"),
            Gene("expectation_subverter", GeneType.STRUCTURAL, ChromosomeType.COGNITIVE,
                 alleles=[0.7, 0.6], expression_level=0.85,
                 description="Controls audience prediction violations"),
            Gene("cognitive_load_balancer", GeneType.REGULATORY, ChromosomeType.COGNITIVE,
                 alleles=[0.6, 0.5], expression_level=0.75,
                 regulatory_targets=["incongruity_resolver", "pattern_breaker"],
                 description="Optimizes mental effort requirements"),
            Gene("pattern_breaker", GeneType.STRUCTURAL, ChromosomeType.COGNITIVE,
                 alleles=[0.5, 0.7], expression_level=0.7,
                 description="Disrupts established cognitive patterns"),
            Gene("assumption_challenger", GeneType.EPISTATIC, ChromosomeType.COGNITIVE,
                 alleles=[0.6, 0.4], expression_level=0.8,
                 interaction_coefficients={"originality_driver": 0.35},
                 description="Questions audience mental models"),
            Gene("aha_generator", GeneType.MODIFIER, ChromosomeType.COGNITIVE,
                 alleles=[0.7, 0.8], expression_level=0.85,
                 description="Creates insight moments and revelations")
        ]
        chromosomes[ChromosomeType.COGNITIVE] = Chromosome(
            ChromosomeType.COGNITIVE, cognitive_genes
        )
        
        # EMOTIONAL CHROMOSOME - Feeling induction
        emotional_genes = [
            Gene("surprise_amplifier", GeneType.STRUCTURAL, ChromosomeType.EMOTIONAL,
                 alleles=[0.8, 0.7], expression_level=0.85,
                 description="Maximizes unexpected emotional responses"),
            Gene("relatability_matcher", GeneType.REGULATORY, ChromosomeType.EMOTIONAL,
                 alleles=[0.8, 0.9], expression_level=0.8,
                 regulatory_targets=["empathy_activator", "experience_recognizer"],
                 description="Connects content to audience experiences"),
            Gene("embarrassment_modulator", GeneType.MODIFIER, ChromosomeType.EMOTIONAL,
                 alleles=[0.3, 0.4], expression_level=0.6,
                 description="Controls vicarious embarrassment levels"),
            Gene("joy_inducer", GeneType.STRUCTURAL, ChromosomeType.EMOTIONAL,
                 alleles=[0.9, 0.8], expression_level=0.9,
                 description="Direct positive emotion generation"),
            Gene("tension_releaser", GeneType.EPISTATIC, ChromosomeType.EMOTIONAL,
                 alleles=[0.6, 0.7], expression_level=0.7,
                 interaction_coefficients={"timing_precision": 0.4},
                 description="Provides cathartic relief through humor"),
            Gene("empathy_activator", GeneType.STRUCTURAL, ChromosomeType.EMOTIONAL,
                 alleles=[0.7, 0.6], expression_level=0.75,
                 description="Engages audience emotional identification"),
            Gene("schadenfreude_limiter", GeneType.REGULATORY, ChromosomeType.EMOTIONAL,
                 alleles=[0.2, 0.3], expression_level=0.4,
                 regulatory_targets=["embarrassment_modulator"],
                 description="Prevents excessive cruelty in humor")
        ]
        chromosomes[ChromosomeType.EMOTIONAL] = Chromosome(
            ChromosomeType.EMOTIONAL, emotional_genes
        )
        
        # CULTURAL CHROMOSOME - Context awareness
        cultural_genes = [
            Gene("cultural_depth_sensor", GeneType.MODIFIER, ChromosomeType.CULTURAL,
                 alleles=[0.5, 0.6], expression_level=0.65,
                 description="Adjusts cultural reference depth"),
            Gene("zeitgeist_detector", GeneType.STRUCTURAL, ChromosomeType.CULTURAL,
                 alleles=[0.7, 0.6], expression_level=0.75,
                 description="Identifies current cultural moments"),
            Gene("reference_translator", GeneType.REGULATORY, ChromosomeType.CULTURAL,
                 alleles=[0.8, 0.7], expression_level=0.8,
                 regulatory_targets=["cultural_depth_sensor", "in_group_signaler"],
                 description="Makes references accessible to broader audiences"),
            Gene("taboo_navigator", GeneType.EPISTATIC, ChromosomeType.CULTURAL,
                 alleles=[0.3, 0.4], expression_level=0.6,
                 interaction_coefficients={"tension_releaser": 0.2},
                 description="Safely handles sensitive topics"),
            Gene("in_group_signaler", GeneType.MODIFIER, ChromosomeType.CULTURAL,
                 alleles=[0.4, 0.3], expression_level=0.5,
                 description="Creates group identity reinforcement"),
            Gene("universal_translator", GeneType.REGULATORY, ChromosomeType.CULTURAL,
                 alleles=[0.6, 0.7], expression_level=0.8,
                 regulatory_targets=["reference_translator", "cultural_depth_sensor"],
                 description="Finds universal human experiences in specific contexts")
        ]
        chromosomes[ChromosomeType.CULTURAL] = Chromosome(
            ChromosomeType.CULTURAL, cultural_genes
        )
        
        # TEMPORAL CHROMOSOME - Timing control
        temporal_genes = [
            Gene("timing_precision", GeneType.STRUCTURAL, ChromosomeType.TEMPORAL,
                 alleles=[0.8, 0.9], expression_level=0.9,
                 description="Controls exact comedic beat placement"),
            Gene("pace_modulator", GeneType.MODIFIER, ChromosomeType.TEMPORAL,
                 alleles=[0.6, 0.7], expression_level=0.7,
                 description="Varies delivery speed strategically"),
            Gene("tension_builder", GeneType.EPISTATIC, ChromosomeType.TEMPORAL,
                 alleles=[0.7, 0.8], expression_level=0.8,
                 interaction_coefficients={"tension_releaser": 0.4},
                 description="Escalates anticipation toward climax"),
            Gene("pause_optimizer", GeneType.STRUCTURAL, ChromosomeType.TEMPORAL,
                 alleles=[0.7, 0.6], expression_level=0.75,
                 description="Strategically places silence for effect"),
            Gene("rhythm_generator", GeneType.REGULATORY, ChromosomeType.TEMPORAL,
                 alleles=[0.6, 0.7], expression_level=0.7,
                 regulatory_targets=["timing_precision", "pace_modulator"],
                 description="Creates overall temporal flow patterns"),
            Gene("beat_syncopator", GeneType.MODIFIER, ChromosomeType.TEMPORAL,
                 alleles=[0.5, 0.6], expression_level=0.6,
                 description="Adds unexpected rhythmic variations")
        ]
        chromosomes[ChromosomeType.TEMPORAL] = Chromosome(
            ChromosomeType.TEMPORAL, temporal_genes
        )
        
        # META CHROMOSOME - Self-reference and awareness
        meta_genes = [
            Gene("meta_awareness", GeneType.STRUCTURAL, ChromosomeType.META,
                 alleles=[0.4, 0.5], expression_level=0.6,
                 description="Recognizes and references comedic mechanisms"),
            Gene("genre_conformity_controller", GeneType.REGULATORY, ChromosomeType.META,
                 alleles=[0.5, 0.6], expression_level=0.5,
                 regulatory_targets=["format_innovation", "originality_driver"],
                 description="Balances convention with innovation"),
            Gene("originality_driver", GeneType.EPISTATIC, ChromosomeType.META,
                 alleles=[0.7, 0.6], expression_level=0.8,
                 interaction_coefficients={"assumption_challenger": 0.35},
                 description="Pushes toward novel approaches"),
            Gene("meme_generator", GeneType.STRUCTURAL, ChromosomeType.META,
                 alleles=[0.6, 0.5], expression_level=0.7,
                 description="Creates shareable, viral content"),
            Gene("quotability_enhancer", GeneType.MODIFIER, ChromosomeType.META,
                 alleles=[0.7, 0.8], expression_level=0.75,
                 description="Makes phrases memorable and repeatable"),
            Gene("adaptability_engine", GeneType.REGULATORY, ChromosomeType.META,
                 alleles=[0.6, 0.7], expression_level=0.6,
                 regulatory_targets=["universal_translator", "reference_translator"],
                 description="Enables context and format flexibility")
        ]
        chromosomes[ChromosomeType.META] = Chromosome(
            ChromosomeType.META, meta_genes
        )
        
        return chromosomes
    
    def crossover(self, other: 'JokeGenome', crossover_rate: float = 0.7) -> Tuple['JokeGenome', 'JokeGenome']:
        """Perform genetic recombination to create offspring genomes."""
        offspring1_chromosomes = {}
        offspring2_chromosomes = {}
        
        for chrom_type in ChromosomeType:
            chrom1 = self.chromosomes[chrom_type]
            chrom2 = other.chromosomes[chrom_type]
            
            off1_chrom, off2_chrom = chrom1.crossover(chrom2, crossover_rate)
            offspring1_chromosomes[chrom_type] = off1_chrom
            offspring2_chromosomes[chrom_type] = off2_chrom
        
        offspring1 = JokeGenome(offspring1_chromosomes)
        offspring2 = JokeGenome(offspring2_chromosomes)
        
        offspring1.generation = max(self.generation, other.generation) + 1
        offspring2.generation = max(self.generation, other.generation) + 1
        
        offspring1.parent_ids = [self.genome_id, other.genome_id]
        offspring2.parent_ids = [self.genome_id, other.genome_id]
        
        return offspring1, offspring2
    
    def mutate(self, mutation_rate: float = 0.1) -> 'JokeGenome':
        """Create mutated copy of genome."""
        mutated_chromosomes = {}
        
        for chrom_type, chromosome in self.chromosomes.items():
            mutated_chromosomes[chrom_type] = chromosome.mutate(mutation_rate)
        
        mutated_genome = JokeGenome(mutated_chromosomes)
        mutated_genome.generation = self.generation
        mutated_genome.parent_ids = [self.genome_id]
        
        return mutated_genome
    
    def express_phenotype(self) -> Dict[str, float]:
        """Convert genotype to phenotypic trait values."""
        phenotype = {}
        
        # Get base expression from each chromosome
        for chromosome in self.chromosomes.values():
            phenotype.update(chromosome.get_expression_profile())
        
        # Apply regulatory effects
        regulatory_genes = self._get_regulatory_genes()
        for reg_gene in regulatory_genes:
            reg_strength = reg_gene.get_phenotypic_value()
            for target in reg_gene.regulatory_targets:
                if target in phenotype:
                    phenotype[target] *= (1.0 + (reg_strength - 0.5) * 0.3)
        
        # Apply epistatic interactions
        epistatic_genes = self._get_epistatic_genes()
        for epi_gene in epistatic_genes:
            epi_strength = epi_gene.get_phenotypic_value()
            for interaction_target, coefficient in epi_gene.interaction_coefficients.items():
                target_gene = self._find_gene(interaction_target)
                if target_gene and target_gene.gene_id in phenotype:
                    interaction_effect = epi_strength * coefficient
                    phenotype[target_gene.gene_id] += interaction_effect
        
        # Normalize all values to [0,1] range
        for key in phenotype:
            phenotype[key] = np.clip(phenotype[key], 0.0, 1.0)
        
        return phenotype
    
    def _get_regulatory_genes(self) -> List[Gene]:
        """Get all regulatory genes from genome."""
        regulatory_genes = []
        for chromosome in self.chromosomes.values():
            for gene in chromosome.genes:
                if gene.gene_type == GeneType.REGULATORY:
                    regulatory_genes.append(gene)
        return regulatory_genes
    
    def _get_epistatic_genes(self) -> List[Gene]:
        """Get all epistatic genes from genome."""
        epistatic_genes = []
        for chromosome in self.chromosomes.values():
            for gene in chromosome.genes:
                if gene.gene_type == GeneType.EPISTATIC:
                    epistatic_genes.append(gene)
        return epistatic_genes
    
    def _find_gene(self, gene_id: str) -> Optional[Gene]:
        """Find gene by ID across all chromosomes."""
        for chromosome in self.chromosomes.values():
            for gene in chromosome.genes:
                if gene.gene_id == gene_id:
                    return gene
        return None
    
    def get_genetic_diversity(self, other: 'JokeGenome') -> float:
        """Calculate genetic distance from another genome."""
        total_distance = 0.0
        total_genes = 0
        
        for chrom_type in ChromosomeType:
            self_genes = self.chromosomes[chrom_type].genes
            other_genes = other.chromosomes[chrom_type].genes
            
            for i, (self_gene, other_gene) in enumerate(zip(self_genes, other_genes)):
                if self_gene.gene_id == other_gene.gene_id:
                    # Compare alleles
                    self_alleles = np.array(self_gene.alleles)
                    other_alleles = np.array(other_gene.alleles)
                    
                    # Pad shorter allele array
                    max_len = max(len(self_alleles), len(other_alleles))
                    if len(self_alleles) < max_len:
                        self_alleles = np.pad(self_alleles, (0, max_len - len(self_alleles)))
                    if len(other_alleles) < max_len:
                        other_alleles = np.pad(other_alleles, (0, max_len - len(other_alleles)))
                    
                    gene_distance = np.linalg.norm(self_alleles - other_alleles)
                    expression_distance = abs(self_gene.expression_level - other_gene.expression_level)
                    
                    total_distance += gene_distance + expression_distance
                    total_genes += 1
        
        return total_distance / total_genes if total_genes > 0 else 0.0
    
    def to_dict(self) -> Dict:
        """Serialize genome to dictionary."""
        genome_dict = {
            'genome_id': self.genome_id,
            'generation': self.generation,
            'parent_ids': self.parent_ids,
            'chromosomes': {}
        }
        
        for chrom_type, chromosome in self.chromosomes.items():
            genes_data = []
            for gene in chromosome.genes:
                gene_data = {
                    'gene_id': gene.gene_id,
                    'gene_type': gene.gene_type.value,
                    'alleles': gene.alleles,
                    'expression_level': gene.expression_level,
                    'regulatory_targets': gene.regulatory_targets,
                    'interaction_coefficients': gene.interaction_coefficients,
                    'mutation_rate': gene.mutation_rate,
                    'description': gene.description
                }
                genes_data.append(gene_data)
            
            genome_dict['chromosomes'][chrom_type.value] = {
                'genes': genes_data,
                'crossover_hotspots': chromosome.crossover_hotspots
            }
        
        return genome_dict
    
    @classmethod
    def from_dict(cls, genome_dict: Dict) -> 'JokeGenome':
        """Deserialize genome from dictionary."""
        chromosomes = {}
        
        for chrom_type_str, chrom_data in genome_dict['chromosomes'].items():
            chrom_type = ChromosomeType(chrom_type_str)
            genes = []
            
            for gene_data in chrom_data['genes']:
                gene = Gene(
                    gene_id=gene_data['gene_id'],
                    gene_type=GeneType(gene_data['gene_type']),
                    chromosome=chrom_type,
                    alleles=gene_data['alleles'],
                    expression_level=gene_data['expression_level'],
                    regulatory_targets=gene_data['regulatory_targets'],
                    interaction_coefficients=gene_data['interaction_coefficients'],
                    mutation_rate=gene_data['mutation_rate'],
                    description=gene_data['description']
                )
                genes.append(gene)
            
            chromosome = Chromosome(
                chromosome_type=chrom_type,
                genes=genes,
                crossover_hotspots=chrom_data['crossover_hotspots']
            )
            chromosomes[chrom_type] = chromosome
        
        genome = cls(chromosomes)
        genome.genome_id = genome_dict['genome_id']
        genome.generation = genome_dict['generation']
        genome.parent_ids = genome_dict['parent_ids']
        
        return genome
    
    def clone(self) -> 'JokeGenome':
        """Create exact copy of genome."""
        return JokeGenome.from_dict(self.to_dict())


class GenomePopulation:
    """Manages a population of joke genomes for evolutionary algorithms."""
    
    def __init__(self, initial_size: int = 100):
        self.genomes: List[JokeGenome] = []
        self.fitness_scores: Dict[str, float] = {}
        self.generation_count = 0
        
        # Initialize population
        for _ in range(initial_size):
            self.genomes.append(JokeGenome())
    
    def evaluate_fitness(self, fitness_function) -> None:
        """Evaluate fitness for all genomes in population."""
        for genome in self.genomes:
            phenotype = genome.express_phenotype()
            fitness = fitness_function(phenotype)
            self.fitness_scores[genome.genome_id] = fitness
    
    def selection(self, selection_pressure: float = 0.3) -> List[JokeGenome]:
        """Select genomes for reproduction based on fitness."""
        # Sort by fitness
        sorted_genomes = sorted(
            self.genomes, 
            key=lambda g: self.fitness_scores.get(g.genome_id, 0.0),
            reverse=True
        )
        
        # Select top performers
        num_selected = int(len(sorted_genomes) * selection_pressure)
        selected = sorted_genomes[:num_selected]
        
        # Add some random selections for diversity
        num_random = min(10, len(sorted_genomes) - num_selected)
        random_selected = random.sample(sorted_genomes[num_selected:], num_random)
        
        return selected + random_selected
    
    def reproduce(self, parents: List[JokeGenome], target_size: int) -> List[JokeGenome]:
        """Generate offspring from parent genomes."""
        offspring = []
        
        while len(offspring) < target_size:
            # Select two parents
            parent1 = random.choice(parents)
            parent2 = random.choice(parents)
            
            # Crossover
            child1, child2 = parent1.crossover(parent2)
            
            # Mutation
            if random.random() < 0.3:  # 30% mutation chance
                child1 = child1.mutate()
            if random.random() < 0.3:
                child2 = child2.mutate()
            
            offspring.extend([child1, child2])
        
        return offspring[:target_size]
    
    def evolve_generation(self, fitness_function, selection_pressure: float = 0.3) -> None:
        """Perform one generation of evolution."""
        self.evaluate_fitness(fitness_function)
        parents = self.selection(selection_pressure)
        new_population = self.reproduce(parents, len(self.genomes))
        
        self.genomes = new_population
        self.generation_count += 1
        self.fitness_scores.clear()
    
    def get_best_genome(self) -> JokeGenome:
        """Get the highest fitness genome."""
        if not self.fitness_scores:
            return random.choice(self.genomes)
        
        best_id = max(self.fitness_scores.keys(), key=lambda k: self.fitness_scores[k])
        return next(g for g in self.genomes if g.genome_id == best_id)
    
    def get_diversity_stats(self) -> Dict[str, float]:
        """Calculate population genetic diversity statistics."""
        if len(self.genomes) < 2:
            return {'mean_diversity': 0.0, 'diversity_variance': 0.0}
        
        distances = []
        for i, genome1 in enumerate(self.genomes):
            for genome2 in self.genomes[i+1:]:
                distances.append(genome1.get_genetic_diversity(genome2))
        
        mean_diversity = np.mean(distances)
        diversity_variance = np.var(distances)
        
        return {
            'mean_diversity': mean_diversity,
            'diversity_variance': diversity_variance,
            'num_comparisons': len(distances)
        }


# Factory functions for convenience
def create_random_genome() -> JokeGenome:
    """Create a genome with random initial values."""
    genome = JokeGenome()
    
    # Randomize all gene alleles and expression levels
    for chromosome in genome.chromosomes.values():
        for gene in chromosome.genes:
            gene.alleles = [random.random() for _ in gene.alleles]
            gene.expression_level = random.random()
    
    return genome


def create_genome_from_traits(trait_values: Dict[str, float]) -> JokeGenome:
    """Create genome optimized for specific trait values."""
    genome = JokeGenome()
    
    # Map trait values to gene expression
    for chromosome in genome.chromosomes.values():
        for gene in chromosome.genes:
            if gene.gene_id in trait_values:
                target_value = trait_values[gene.gene_id]
                # Set dominant allele to target value
                gene.alleles[0] = target_value
                # Set expression high to emphasize this trait
                gene.expression_level = 0.9
    
    return genome


# Example usage
if __name__ == "__main__":
    # Create a genome
    genome = JokeGenome()
    
    # Express phenotype
    phenotype = genome.express_phenotype()
    print("Phenotype expression:")
    for trait, value in list(phenotype.items())[:10]:  # Show first 10
        print(f"  {trait}: {value:.3f}")
    
    # Create second genome and cross
    genome2 = create_random_genome()
    offspring1, offspring2 = genome.crossover(genome2)
    
    print(f"\nGenetic diversity: {genome.get_genetic_diversity(genome2):.3f}")
    print(f"Offspring generation: {offspring1.generation}")
    
    # Test population
    population = GenomePopulation(20)
    diversity_stats = population.get_diversity_stats()
    print(f"\nPopulation diversity: {diversity_stats['mean_diversity']:.3f}")