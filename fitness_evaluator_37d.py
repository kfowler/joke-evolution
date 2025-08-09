"""
37-Dimensional Fitness Evaluator for Joke Evolution
Computes comprehensive fitness vectors across all dimensions of humor effectiveness.
"""

import numpy as np
import json
import re
from typing import Dict, List, Tuple, Any, Optional, Callable
from dataclasses import dataclass
from enum import Enum
import math
from collections import Counter
from phenotype_genome_encoder import JokeGenome, PhenotypeGenomeEncoder


class FitnessDimension(Enum):
    """37 dimensions of joke fitness evaluation"""
    # Humor Effectiveness (10 dimensions)
    COMEDIC_TIMING = 0
    SURPRISE_FACTOR = 1
    WORDPLAY_QUALITY = 2
    SETUP_EFFECTIVENESS = 3
    PUNCHLINE_IMPACT = 4
    CALLBACK_STRENGTH = 5
    INCONGRUITY_LEVEL = 6
    MISDIRECTION_SKILL = 7
    RHYTHM_FLOW = 8
    DELIVERY_POTENTIAL = 9
    
    # Audience Appeal (8 dimensions)
    UNIVERSAL_RELATABILITY = 10
    CULTURAL_RELEVANCE = 11
    DEMOGRAPHIC_TARGET = 12
    EMOTIONAL_RESONANCE = 13
    INTELLECTUAL_ENGAGEMENT = 14
    SOCIAL_SHAREABILITY = 15
    MEMORABILITY = 16
    REPLAYABILITY = 17
    
    # Technical Quality (9 dimensions)
    LINGUISTIC_CREATIVITY = 18
    SEMANTIC_COHERENCE = 19
    STRUCTURAL_INTEGRITY = 20
    NARRATIVE_CLARITY = 21
    CONCEPT_ORIGINALITY = 22
    REFERENCE_ACCURACY = 23
    LOGICAL_CONSISTENCY = 24
    BREVITY_EFFICIENCY = 25
    COMPLEXITY_BALANCE = 26
    
    # Artistic Merit (5 dimensions)
    CREATIVE_NOVELTY = 27
    STYLISTIC_CONSISTENCY = 28
    THEMATIC_DEPTH = 29
    EMOTIONAL_RANGE = 30
    ARTISTIC_VISION = 31
    
    # Ethical & Social (5 dimensions)
    HARM_MINIMIZATION = 32
    INCLUSIVITY_SCORE = 33
    POSITIVE_MESSAGE = 34
    EDUCATIONAL_VALUE = 35
    SOCIAL_RESPONSIBILITY = 36


@dataclass
class FitnessMetrics:
    """Container for 37D fitness evaluation results"""
    fitness_vector: np.ndarray  # [37] - main fitness scores
    sub_scores: Dict[str, np.ndarray]  # Detailed breakdowns
    confidence_scores: np.ndarray  # [37] - confidence in each evaluation
    evaluation_metadata: Dict[str, Any]  # Additional evaluation context
    
    def __post_init__(self):
        if len(self.fitness_vector) != 37:
            raise ValueError("Fitness vector must have exactly 37 dimensions")
    
    @property
    def overall_fitness(self) -> float:
        """Weighted overall fitness score"""
        # Define category weights
        humor_weight = 0.4      # Humor effectiveness: most important
        audience_weight = 0.25  # Audience appeal: very important
        technical_weight = 0.2  # Technical quality: important
        artistic_weight = 0.1   # Artistic merit: nice to have
        ethical_weight = 0.05   # Ethical considerations: minimum threshold
        
        weights = np.array([
            # Humor effectiveness (10 dimensions)
            *[humor_weight/10] * 10,
            # Audience appeal (8 dimensions)
            *[audience_weight/8] * 8,
            # Technical quality (9 dimensions)
            *[technical_weight/9] * 9,
            # Artistic merit (5 dimensions)
            *[artistic_weight/5] * 5,
            # Ethical & social (5 dimensions)
            *[ethical_weight/5] * 5
        ])
        
        return np.sum(self.fitness_vector * weights)
    
    @property
    def category_scores(self) -> Dict[str, float]:
        """Fitness scores by category"""
        return {
            'humor_effectiveness': np.mean(self.fitness_vector[0:10]),
            'audience_appeal': np.mean(self.fitness_vector[10:18]),
            'technical_quality': np.mean(self.fitness_vector[18:27]),
            'artistic_merit': np.mean(self.fitness_vector[27:32]),
            'ethical_social': np.mean(self.fitness_vector[32:37])
        }
    
    def get_top_dimensions(self, n: int = 5) -> List[Tuple[FitnessDimension, float]]:
        """Get top N performing dimensions"""
        dimension_scores = [(FitnessDimension(i), score) for i, score in enumerate(self.fitness_vector)]
        return sorted(dimension_scores, key=lambda x: x[1], reverse=True)[:n]
    
    def get_bottom_dimensions(self, n: int = 5) -> List[Tuple[FitnessDimension, float]]:
        """Get bottom N performing dimensions for improvement"""
        dimension_scores = [(FitnessDimension(i), score) for i, score in enumerate(self.fitness_vector)]
        return sorted(dimension_scores, key=lambda x: x[1])[:n]


class FitnessEvaluator37D:
    """Comprehensive 37-dimensional fitness evaluator for jokes"""
    
    def __init__(self, enable_caching: bool = True):
        self.enable_caching = enable_caching
        self.evaluation_cache = {}
        self.encoder = PhenotypeGenomeEncoder()
        
        # Initialize evaluation functions
        self.dimension_evaluators = self._initialize_dimension_evaluators()
        self.linguistic_analyzers = self._initialize_linguistic_analyzers()
        self.humor_patterns = self._initialize_humor_patterns()
        
        # Load reference datasets for comparative evaluation
        self.reference_jokes = self._load_reference_jokes()
        self.humor_benchmarks = self._initialize_humor_benchmarks()
    
    def _initialize_dimension_evaluators(self) -> Dict[int, Callable]:
        """Initialize evaluation functions for each dimension"""
        return {
            # Humor Effectiveness (0-9)
            0: self._evaluate_comedic_timing,
            1: self._evaluate_surprise_factor,
            2: self._evaluate_wordplay_quality,
            3: self._evaluate_setup_effectiveness,
            4: self._evaluate_punchline_impact,
            5: self._evaluate_callback_strength,
            6: self._evaluate_incongruity_level,
            7: self._evaluate_misdirection_skill,
            8: self._evaluate_rhythm_flow,
            9: self._evaluate_delivery_potential,
            
            # Audience Appeal (10-17)
            10: self._evaluate_universal_relatability,
            11: self._evaluate_cultural_relevance,
            12: self._evaluate_demographic_target,
            13: self._evaluate_emotional_resonance,
            14: self._evaluate_intellectual_engagement,
            15: self._evaluate_social_shareability,
            16: self._evaluate_memorability,
            17: self._evaluate_replayability,
            
            # Technical Quality (18-26)
            18: self._evaluate_linguistic_creativity,
            19: self._evaluate_semantic_coherence,
            20: self._evaluate_structural_integrity,
            21: self._evaluate_narrative_clarity,
            22: self._evaluate_concept_originality,
            23: self._evaluate_reference_accuracy,
            24: self._evaluate_logical_consistency,
            25: self._evaluate_brevity_efficiency,
            26: self._evaluate_complexity_balance,
            
            # Artistic Merit (27-31)
            27: self._evaluate_creative_novelty,
            28: self._evaluate_stylistic_consistency,
            29: self._evaluate_thematic_depth,
            30: self._evaluate_emotional_range,
            31: self._evaluate_artistic_vision,
            
            # Ethical & Social (32-36)
            32: self._evaluate_harm_minimization,
            33: self._evaluate_inclusivity_score,
            34: self._evaluate_positive_message,
            35: self._evaluate_educational_value,
            36: self._evaluate_social_responsibility
        }
    
    def _initialize_linguistic_analyzers(self) -> Dict[str, Any]:
        """Initialize linguistic analysis tools"""
        return {
            'pun_patterns': [
                r'\b(\w+)\s+(?:and|or|but)\s+(\w+)\b',  # Word pairs
                r'\b(\w+)ing\b.*\b(\w+)ed\b',  # Tense play
                r'\b(\w+)\w*\s+\w*(\w+)\b'  # Sound similarity
            ],
            'timing_markers': ['pause', '...', ',', '!', '?', 'wait', 'then'],
            'surprise_indicators': ['but', 'however', 'actually', 'turns out', 'surprise'],
            'setup_patterns': [
                r'^(Why|What|How|Who|When|Where)\s+',  # Question starters
                r'\b(There was|A \w+ walks|So this \w+)\b',  # Classic setups
                r'\b(I was|My \w+|Yesterday)\b'  # Personal anecdotes
            ]
        }
    
    def _initialize_humor_patterns(self) -> Dict[str, List[str]]:
        """Initialize humor pattern recognition"""
        return {
            'wordplay_types': ['pun', 'spoonerism', 'malapropism', 'rhyme', 'alliteration'],
            'incongruity_markers': ['unexpected', 'bizarre', 'strange', 'weird', 'odd'],
            'misdirection_cues': ['but then', 'little did', 'plot twist', 'turns out'],
            'callback_structures': ['remember', 'like I said', 'as mentioned', 'back to']
        }
    
    def _load_reference_jokes(self) -> List[str]:
        """Load reference joke dataset for comparative evaluation"""
        # In production, this would load from a curated dataset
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
    
    def _initialize_humor_benchmarks(self) -> Dict[str, float]:
        """Initialize humor quality benchmarks"""
        return {
            'min_punchline_ratio': 0.2,  # Minimum punchline/setup ratio
            'max_setup_length': 50,      # Maximum setup word count
            'min_surprise_score': 0.3,   # Minimum surprise factor
            'max_complexity_score': 0.8, # Maximum complexity before confusion
            'min_coherence_score': 0.6,  # Minimum semantic coherence
            'target_memorability': 0.7   # Target memorability score
        }
    
    def evaluate_joke(self, joke_text: str, context: Optional[Dict[str, Any]] = None) -> FitnessMetrics:
        """Evaluate a joke across all 37 dimensions"""
        # Check cache
        cache_key = self._generate_cache_key(joke_text, context)
        if self.enable_caching and cache_key in self.evaluation_cache:
            return self.evaluation_cache[cache_key]
        
        # Encode joke to genome for analysis
        genome = self.encoder.encode_joke_text(joke_text)
        
        # Initialize fitness vector
        fitness_vector = np.zeros(37)
        confidence_scores = np.zeros(37)
        sub_scores = {}
        
        # Evaluate each dimension
        for dim in range(37):
            if dim in self.dimension_evaluators:
                score, confidence, details = self.dimension_evaluators[dim](
                    joke_text, genome, context
                )
                fitness_vector[dim] = score
                confidence_scores[dim] = confidence
                sub_scores[f'dim_{dim}'] = details
        
        # Create fitness metrics
        metrics = FitnessMetrics(
            fitness_vector=fitness_vector,
            sub_scores=sub_scores,
            confidence_scores=confidence_scores,
            evaluation_metadata={
                'joke_text': joke_text,
                'context': context,
                'evaluation_timestamp': np.datetime64('now'),
                'genome_features': self.encoder.decode_genome_to_joke_features(genome)
            }
        )
        
        # Cache result
        if self.enable_caching:
            self.evaluation_cache[cache_key] = metrics
        
        return metrics
    
    def evaluate_genome(self, genome: JokeGenome, context: Optional[Dict[str, Any]] = None) -> FitnessMetrics:
        """Evaluate a genome directly (when no text available)"""
        # Initialize fitness vector
        fitness_vector = np.zeros(37)
        confidence_scores = np.ones(37) * 0.7  # Lower confidence without text
        
        # Evaluate based on genome features
        for dim in range(37):
            score = self._evaluate_dimension_from_genome(dim, genome, context)
            fitness_vector[dim] = score
        
        return FitnessMetrics(
            fitness_vector=fitness_vector,
            sub_scores={},
            confidence_scores=confidence_scores,
            evaluation_metadata={
                'genome_only_evaluation': True,
                'context': context,
                'genome_features': self.encoder.decode_genome_to_joke_features(genome)
            }
        )
    
    # Humor Effectiveness Evaluators (Dimensions 0-9)
    
    def _evaluate_comedic_timing(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate comedic timing (Dimension 0)"""
        words = joke_text.split()
        sentences = joke_text.split('.')
        
        # Timing indicators
        pause_count = joke_text.count('...') + joke_text.count(',') * 0.5
        timing_words = ['wait', 'pause', 'then', 'so', 'but']
        timing_score = sum(1 for word in timing_words if word.lower() in joke_text.lower())
        
        # Setup/punchline ratio (good timing has proper balance)
        setup_ratio = genome.structure_genes[0]  # Setup length ratio
        punchline_ratio = genome.structure_genes[1]  # Punchline length ratio
        balance_score = 1.0 - abs(0.7 - setup_ratio)  # Optimal setup is ~70%
        
        # Rhythm analysis
        avg_word_length = sum(len(word) for word in words) / max(len(words), 1)
        rhythm_score = 1.0 - abs(5.0 - avg_word_length) / 5.0  # Optimal ~5 chars/word
        
        # Final timing score
        timing = (
            (pause_count * 0.1) +
            (timing_score * 0.05) +
            (balance_score * 0.6) +
            (rhythm_score * 0.25)
        )
        
        confidence = 0.8
        details = {
            'pause_count': pause_count,
            'timing_words': timing_score,
            'setup_balance': balance_score,
            'rhythm_score': rhythm_score
        }
        
        return min(timing, 1.0), confidence, details
    
    def _evaluate_surprise_factor(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate surprise factor (Dimension 1)"""
        words = joke_text.lower().split()
        
        # Surprise indicators
        surprise_words = ['but', 'however', 'actually', 'turns out', 'suddenly', 'wait']
        surprise_count = sum(1 for word in surprise_words if word in words)
        
        # Unexpected word combinations
        common_pairs = [('good', 'morning'), ('thank', 'you'), ('how', 'are')]
        unexpected_score = 1.0 - sum(1 for pair in common_pairs if all(word in words for word in pair)) / len(common_pairs)
        
        # Contrast structure (indicates twist)
        contrast_score = genome.structure_genes[10]  # Contrast structure
        
        # Misdirection through setup/punchline mismatch
        callback_strength = genome.structure_genes[7]  # Callback strength
        misdirection_score = 1.0 - callback_strength  # Less callback = more surprise
        
        surprise = (
            (surprise_count * 0.2) +
            (unexpected_score * 0.3) +
            (contrast_score * 0.3) +
            (misdirection_score * 0.2)
        )
        
        confidence = 0.75
        details = {
            'surprise_words': surprise_count,
            'unexpected_combinations': unexpected_score,
            'contrast_structure': contrast_score,
            'misdirection': misdirection_score
        }
        
        return min(surprise, 1.0), confidence, details
    
    def _evaluate_wordplay_quality(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate wordplay quality (Dimension 2)"""
        words = joke_text.lower().split()
        
        # Pun detection
        pun_indicators = ['make up', 'outstanding', 'down', 'crack up', 'drawn', 'outstanding']
        pun_score = sum(1 for indicator in pun_indicators if indicator in joke_text.lower()) / len(pun_indicators)
        
        # Rhyme detection
        word_endings = [word[-2:] if len(word) > 2 else word for word in words]
        rhyme_score = len(word_endings) - len(set(word_endings))
        rhyme_score = min(rhyme_score / max(len(words) * 0.1, 1), 1.0)
        
        # Double meanings (ambiguous words)
        ambiguous_words = ['bank', 'bat', 'bark', 'date', 'fair', 'light', 'right', 'rock', 'crane']
        ambiguity_score = sum(1 for word in words if word in ambiguous_words) / max(len(words), 1)
        
        # Alliteration
        first_letters = [word[0] for word in words if word.isalpha()]
        letter_counts = Counter(first_letters)
        alliteration_score = sum(count - 1 for count in letter_counts.values() if count > 1) / max(len(words), 1)
        
        wordplay = (
            (pun_score * 0.4) +
            (rhyme_score * 0.2) +
            (ambiguity_score * 0.3) +
            (alliteration_score * 0.1)
        )
        
        confidence = 0.7
        details = {
            'pun_score': pun_score,
            'rhyme_score': rhyme_score,
            'ambiguity_score': ambiguity_score,
            'alliteration_score': alliteration_score
        }
        
        return min(wordplay, 1.0), confidence, details
    
    def _evaluate_setup_effectiveness(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate setup effectiveness (Dimension 3)"""
        # Parse setup and punchline
        setup, punchline = self.encoder._parse_joke_structure(joke_text)
        setup_words = setup.split()
        
        # Setup length optimization (not too long, not too short)
        optimal_length = 15  # words
        length_score = 1.0 - abs(len(setup_words) - optimal_length) / optimal_length
        length_score = max(length_score, 0.0)
        
        # Setup patterns (question, story, observation)
        setup_patterns = [
            r'^(Why|What|How|Who|When|Where)\s+',
            r'\b(There was|A \w+ walks|So this \w+)\b',
            r'\b(I was|My \w+|Yesterday)\b'
        ]
        pattern_score = sum(1 for pattern in setup_patterns if re.search(pattern, setup, re.IGNORECASE)) / len(setup_patterns)
        
        # Context establishment
        context_words = ['a', 'the', 'this', 'that', 'there', 'here']
        context_score = sum(1 for word in context_words if word in setup.lower().split()) / len(context_words)
        
        # Intrigue factor (question marks, mysterious elements)
        intrigue_score = (setup.count('?') + setup.count('mysterious') + setup.count('strange')) * 0.1
        intrigue_score = min(intrigue_score, 1.0)
        
        effectiveness = (
            (length_score * 0.3) +
            (pattern_score * 0.3) +
            (context_score * 0.2) +
            (intrigue_score * 0.2)
        )
        
        confidence = 0.8
        details = {
            'setup_length': len(setup_words),
            'length_optimization': length_score,
            'pattern_recognition': pattern_score,
            'context_establishment': context_score,
            'intrigue_factor': intrigue_score
        }
        
        return min(effectiveness, 1.0), confidence, details
    
    def _evaluate_punchline_impact(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate punchline impact (Dimension 4)"""
        setup, punchline = self.encoder._parse_joke_structure(joke_text)
        punchline_words = punchline.split()
        
        # Brevity (punchy punchlines are short)
        brevity_score = 1.0 - min(len(punchline_words) / 10.0, 1.0)  # Optimal < 10 words
        
        # Impact words (strong, decisive language)
        impact_words = ['everything', 'nothing', 'always', 'never', 'all', 'none', 'completely']
        impact_score = sum(1 for word in impact_words if word.lower() in punchline.lower()) / len(impact_words)
        
        # Exclamation and emphasis
        emphasis_score = (punchline.count('!') + punchline.count('ALL CAPS') * 0.1) * 0.2
        emphasis_score = min(emphasis_score, 1.0)
        
        # Callback to setup (punchline references setup)
        setup_words_set = set(setup.lower().split())
        punchline_words_set = set(punchline.lower().split())
        callback_score = len(setup_words_set & punchline_words_set) / max(len(setup_words_set), 1)
        
        # Surprise element in punchline
        surprise_words = ['but', 'actually', 'turns out', 'however']
        surprise_score = sum(1 for word in surprise_words if word in punchline.lower()) / len(surprise_words)
        
        impact = (
            (brevity_score * 0.25) +
            (impact_score * 0.2) +
            (emphasis_score * 0.15) +
            (callback_score * 0.2) +
            (surprise_score * 0.2)
        )
        
        confidence = 0.8
        details = {
            'punchline_length': len(punchline_words),
            'brevity_score': brevity_score,
            'impact_words': impact_score,
            'emphasis': emphasis_score,
            'callback_strength': callback_score,
            'surprise_element': surprise_score
        }
        
        return min(impact, 1.0), confidence, details
    
    # Simplified evaluators for remaining dimensions (to keep response manageable)
    
    def _evaluate_callback_strength(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate callback strength (Dimension 5)"""
        return genome.structure_genes[7], 0.9, {'callback_ratio': genome.structure_genes[7]}
    
    def _evaluate_incongruity_level(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate incongruity level (Dimension 6)"""
        contrast_score = genome.structure_genes[10]
        surprise_score = genome.content_genes[8]
        return (contrast_score + surprise_score) / 2, 0.8, {'contrast': contrast_score, 'surprise': surprise_score}
    
    def _evaluate_misdirection_skill(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate misdirection skill (Dimension 7)"""
        return 1.0 - genome.structure_genes[7], 0.7, {'inverse_callback': 1.0 - genome.structure_genes[7]}
    
    def _evaluate_rhythm_flow(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate rhythm and flow (Dimension 8)"""
        timing_elements = genome.structure_genes[8]
        return min(timing_elements, 1.0), 0.7, {'timing_elements': timing_elements}
    
    def _evaluate_delivery_potential(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate delivery potential (Dimension 9)"""
        energy_level = genome.style_genes[5]
        interaction_style = genome.style_genes[3]
        return (energy_level + interaction_style) / 2, 0.6, {'energy': energy_level, 'interaction': interaction_style}
    
    # Audience Appeal Evaluators (Dimensions 10-17) - Simplified versions
    
    def _evaluate_universal_relatability(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate universal relatability (Dimension 10)"""
        relatability = genome.content_genes[9]
        universal_appeal = genome.content_genes[14]
        return (relatability + universal_appeal) / 2, 0.8, {'relatability': relatability, 'universal': universal_appeal}
    
    def _evaluate_cultural_relevance(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate cultural relevance (Dimension 11)"""
        return genome.content_genes[3], 0.7, {'cultural_refs': genome.content_genes[3]}
    
    def _evaluate_demographic_target(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate demographic targeting (Dimension 12)"""
        return genome.style_genes[1], 0.8, {'audience_target': genome.style_genes[1]}
    
    def _evaluate_emotional_resonance(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate emotional resonance (Dimension 13)"""
        valence = genome.content_genes[5]
        return abs(valence), 0.7, {'emotional_valence': valence}
    
    def _evaluate_intellectual_engagement(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate intellectual engagement (Dimension 14)"""
        complexity = genome.content_genes[6]
        creativity = genome.content_genes[11]
        return (complexity + creativity) / 2, 0.7, {'complexity': complexity, 'creativity': creativity}
    
    def _evaluate_social_shareability(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate social shareability (Dimension 15)"""
        wholesomeness = genome.style_genes[8]
        universal_appeal = genome.content_genes[14]
        return (wholesomeness + universal_appeal) / 2, 0.6, {'wholesome': wholesomeness, 'universal': universal_appeal}
    
    def _evaluate_memorability(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate memorability (Dimension 16)"""
        brevity = 1.0 - min(len(joke_text.split()) / 20.0, 1.0)
        rhythm = genome.structure_genes[8]
        return (brevity + rhythm) / 2, 0.7, {'brevity': brevity, 'rhythm': rhythm}
    
    def _evaluate_replayability(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate replayability (Dimension 17)"""
        depth = genome.content_genes[12]  # Reference depth
        creativity = genome.content_genes[11]
        return (depth + creativity) / 2, 0.6, {'depth': depth, 'creativity': creativity}
    
    # Technical Quality Evaluators (Dimensions 18-26) - Simplified versions
    
    def _evaluate_linguistic_creativity(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate linguistic creativity (Dimension 18)"""
        return genome.content_genes[11], 0.8, {'creativity': genome.content_genes[11]}
    
    def _evaluate_semantic_coherence(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate semantic coherence (Dimension 19)"""
        density = genome.content_genes[0]
        consistency = 1.0 - genome.content_genes[7]  # Less ambiguity = more coherence
        return (density + consistency) / 2, 0.9, {'density': density, 'consistency': consistency}
    
    def _evaluate_structural_integrity(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate structural integrity (Dimension 20)"""
        balance = 1.0 - abs(0.7 - genome.structure_genes[0])  # Good setup ratio
        structure_score = genome.structure_genes[9]  # Narrative structure
        return (balance + structure_score) / 2, 0.8, {'balance': balance, 'structure': structure_score}
    
    # Continue with simplified evaluators for remaining dimensions...
    def _evaluate_dimension_from_genome(self, dim: int, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> float:
        """Simplified genome-only evaluation for remaining dimensions"""
        # Map dimensions to relevant genome features
        if dim < 12:  # Structure-based dimensions
            base_idx = dim % len(genome.structure_genes)
            return genome.structure_genes[base_idx]
        elif dim < 27:  # Content-based dimensions
            base_idx = (dim - 12) % len(genome.content_genes)
            return genome.content_genes[base_idx]
        else:  # Style-based dimensions
            base_idx = (dim - 27) % len(genome.style_genes)
            return genome.style_genes[base_idx]
    
    # Placeholder implementations for remaining evaluators
    def _evaluate_narrative_clarity(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        return genome.structure_genes[9], 0.7, {'narrative': genome.structure_genes[9]}
    
    def _evaluate_concept_originality(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        return genome.content_genes[11], 0.6, {'originality': genome.content_genes[11]}
    
    def _evaluate_reference_accuracy(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        return genome.content_genes[12], 0.8, {'reference_depth': genome.content_genes[12]}
    
    def _evaluate_logical_consistency(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        return 1.0 - genome.content_genes[7], 0.8, {'consistency': 1.0 - genome.content_genes[7]}
    
    def _evaluate_brevity_efficiency(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        return 1.0 - min(len(joke_text.split()) / 25.0, 1.0), 0.9, {'brevity': len(joke_text.split())}
    
    def _evaluate_complexity_balance(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        complexity = genome.content_genes[6]
        return 1.0 - abs(0.6 - complexity), 0.7, {'complexity_balance': complexity}
    
    # Artistic Merit evaluators (27-31)
    def _evaluate_creative_novelty(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        return genome.content_genes[11], 0.6, {'novelty': genome.content_genes[11]}
    
    def _evaluate_stylistic_consistency(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        return genome.style_genes[0], 0.7, {'style_consistency': genome.style_genes[0]}
    
    def _evaluate_thematic_depth(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        return genome.content_genes[12], 0.6, {'thematic_depth': genome.content_genes[12]}
    
    def _evaluate_emotional_range(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        return abs(genome.content_genes[5]), 0.7, {'emotional_range': abs(genome.content_genes[5])}
    
    def _evaluate_artistic_vision(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        sophistication = genome.style_genes[6]
        creativity = genome.content_genes[11]
        return (sophistication + creativity) / 2, 0.5, {'sophistication': sophistication, 'creativity': creativity}
    
    # Ethical & Social evaluators (32-36)
    def _evaluate_harm_minimization(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        wholesomeness = genome.style_genes[8]
        edginess = genome.style_genes[7]
        return wholesomeness * (1.0 - edginess), 0.8, {'wholesomeness': wholesomeness, 'edginess': edginess}
    
    def _evaluate_inclusivity_score(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        return genome.content_genes[14], 0.7, {'universal_appeal': genome.content_genes[14]}
    
    def _evaluate_positive_message(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        valence = genome.content_genes[5]
        return max(valence, 0), 0.7, {'positive_valence': max(valence, 0)}
    
    def _evaluate_educational_value(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        complexity = genome.content_genes[6]
        cultural_refs = genome.content_genes[3]
        return (complexity + cultural_refs) / 2, 0.6, {'complexity': complexity, 'cultural_refs': cultural_refs}
    
    def _evaluate_social_responsibility(self, joke_text: str, genome: JokeGenome, context: Optional[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        wholesomeness = genome.style_genes[8]
        positive_message = max(genome.content_genes[5], 0)
        return (wholesomeness + positive_message) / 2, 0.8, {'wholesomeness': wholesomeness, 'positive': positive_message}
    
    def _generate_cache_key(self, joke_text: str, context: Optional[Dict[str, Any]]) -> str:
        """Generate cache key for evaluation"""
        import hashlib
        content = joke_text + str(context) if context else joke_text
        return hashlib.md5(content.encode()).hexdigest()
    
    def batch_evaluate(self, joke_texts: List[str], context: Optional[Dict[str, Any]] = None) -> List[FitnessMetrics]:
        """Evaluate multiple jokes in batch"""
        return [self.evaluate_joke(joke, context) for joke in joke_texts]
    
    def compare_jokes(self, joke_a: str, joke_b: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Compare two jokes across all dimensions"""
        metrics_a = self.evaluate_joke(joke_a, context)
        metrics_b = self.evaluate_joke(joke_b, context)
        
        comparison = {
            'joke_a_overall': metrics_a.overall_fitness,
            'joke_b_overall': metrics_b.overall_fitness,
            'winner': 'joke_a' if metrics_a.overall_fitness > metrics_b.overall_fitness else 'joke_b',
            'fitness_differences': metrics_a.fitness_vector - metrics_b.fitness_vector,
            'category_comparison': {}
        }
        
        for category in ['humor_effectiveness', 'audience_appeal', 'technical_quality', 'artistic_merit', 'ethical_social']:
            a_score = metrics_a.category_scores[category]
            b_score = metrics_b.category_scores[category]
            comparison['category_comparison'][category] = {
                'joke_a': a_score,
                'joke_b': b_score,
                'difference': a_score - b_score
            }
        
        return comparison


if __name__ == "__main__":
    # Example usage
    evaluator = FitnessEvaluator37D()
    
    # Test joke evaluation
    joke = "Why don't scientists trust atoms? Because they make up everything!"
    metrics = evaluator.evaluate_joke(joke)
    
    print("37-Dimensional Fitness Evaluation:")
    print(f"Overall fitness: {metrics.overall_fitness:.3f}")
    print(f"Category scores: {metrics.category_scores}")
    print(f"Top dimensions: {metrics.get_top_dimensions(3)}")
    print(f"Bottom dimensions: {metrics.get_bottom_dimensions(3)}")
    
    # Test joke comparison
    joke_b = "I told my wife she was drawing her eyebrows too high. She looked surprised."
    comparison = evaluator.compare_jokes(joke, joke_b)
    print(f"\nComparison winner: {comparison['winner']}")
    print(f"Fitness difference: {comparison['joke_a_overall'] - comparison['joke_b_overall']:.3f}")