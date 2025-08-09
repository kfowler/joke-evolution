"""
Phenotype-Genome Encoder for High-Dimensional Joke Evolution
Converts jokes and ACP JSON format to genetic representation for evolutionary algorithms.
"""

import numpy as np
import json
import hashlib
import re
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
from enum import Enum
import nltk
from collections import Counter


class JokeComponent(Enum):
    """Components of joke structure"""
    SETUP = "setup"
    PUNCHLINE = "punchline"
    CALLBACK = "callback"
    WORDPLAY = "wordplay"
    TIMING = "timing"
    CONTEXT = "context"


@dataclass
class JokeGenome:
    """Genetic representation of a joke"""
    structure_genes: np.ndarray  # [12] - joke structure components
    content_genes: np.ndarray    # [15] - semantic/linguistic features
    style_genes: np.ndarray      # [10] - humor style and delivery
    fitness_vector: Optional[np.ndarray] = None  # [37] - fitness in all dimensions
    
    def __post_init__(self):
        if self.fitness_vector is None:
            self.fitness_vector = np.zeros(37)
    
    @property
    def full_genome(self) -> np.ndarray:
        """Complete genome as single vector"""
        return np.concatenate([self.structure_genes, self.content_genes, self.style_genes])
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'structure_genes': self.structure_genes.tolist(),
            'content_genes': self.content_genes.tolist(),
            'style_genes': self.style_genes.tolist(),
            'fitness_vector': self.fitness_vector.tolist()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'JokeGenome':
        """Create from dictionary"""
        return cls(
            structure_genes=np.array(data['structure_genes']),
            content_genes=np.array(data['content_genes']),
            style_genes=np.array(data['style_genes']),
            fitness_vector=np.array(data['fitness_vector'])
        )


class PhenotypeGenomeEncoder:
    """Converts jokes and ACP JSON to genetic representations"""
    
    def __init__(self):
        self.humor_patterns = self._initialize_humor_patterns()
        self.semantic_features = self._initialize_semantic_features()
        self.style_markers = self._initialize_style_markers()
        
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
    
    def _initialize_humor_patterns(self) -> Dict[str, float]:
        """Initialize humor pattern recognition weights"""
        return {
            'pun_markers': ['play_on_words', 'double_meaning', 'homophone'],
            'surprise_elements': ['twist', 'unexpected', 'reversal'],
            'timing_patterns': ['pause', 'buildup', 'rapid_fire'],
            'callback_structures': ['reference', 'repeat', 'variation'],
            'wordplay_types': ['rhyme', 'alliteration', 'spoonerism'],
            'incongruity_markers': ['contrast', 'absurd', 'mismatch']
        }
    
    def _initialize_semantic_features(self) -> List[str]:
        """Initialize semantic feature extraction patterns"""
        return [
            'semantic_density', 'concept_distance', 'metaphor_strength',
            'cultural_reference', 'temporal_context', 'emotional_valence',
            'complexity_score', 'ambiguity_level', 'surprise_factor',
            'relatability_index', 'cognitive_load', 'linguistic_creativity',
            'reference_depth', 'context_dependency', 'universal_appeal'
        ]
    
    def _initialize_style_markers(self) -> List[str]:
        """Initialize style marker patterns"""
        return [
            'delivery_style', 'audience_target', 'formality_level',
            'interaction_style', 'timing_preference', 'energy_level',
            'sophistication', 'edginess', 'wholesomeness', 'observational'
        ]
    
    def encode_joke_text(self, joke_text: str) -> JokeGenome:
        """Convert joke text to genetic representation"""
        # Parse joke structure
        setup, punchline = self._parse_joke_structure(joke_text)
        
        # Extract structural features (12 dimensions)
        structure_genes = self._extract_structural_features(setup, punchline, joke_text)
        
        # Extract content features (15 dimensions)
        content_genes = self._extract_content_features(joke_text)
        
        # Extract style features (10 dimensions)
        style_genes = self._extract_style_features(joke_text)
        
        return JokeGenome(
            structure_genes=structure_genes,
            content_genes=content_genes,
            style_genes=style_genes
        )
    
    def encode_acp_json(self, acp_data: Dict[str, Any]) -> JokeGenome:
        """Convert ACP JSON format to genetic representation"""
        # Extract joke content from ACP format
        if 'joke_content' in acp_data:
            joke_text = acp_data['joke_content']
        elif 'content' in acp_data:
            joke_text = acp_data['content']
        else:
            # Reconstruct from ACP components
            joke_text = self._reconstruct_from_acp(acp_data)
        
        # Start with text-based encoding
        genome = self.encode_joke_text(joke_text)
        
        # Enhance with ACP-specific features
        if 'features' in acp_data:
            self._enhance_with_acp_features(genome, acp_data['features'])
        
        if 'metrics' in acp_data:
            self._enhance_with_acp_metrics(genome, acp_data['metrics'])
        
        return genome
    
    def _parse_joke_structure(self, joke_text: str) -> Tuple[str, str]:
        """Parse joke into setup and punchline"""
        # Common joke structure patterns
        patterns = [
            r"(.+?)\.\.\.\s*(.+)",  # Setup... Punchline
            r"(.+?)\?\s*(.+)",      # Setup? Punchline
            r"(.+?)\!\s*(.+)",      # Setup! Punchline
            r"(.+?)\.\s*(.+)"       # Setup. Punchline
        ]
        
        for pattern in patterns:
            match = re.match(pattern, joke_text.strip(), re.DOTALL)
            if match:
                return match.group(1).strip(), match.group(2).strip()
        
        # If no clear structure, split at midpoint
        mid = len(joke_text) // 2
        return joke_text[:mid].strip(), joke_text[mid:].strip()
    
    def _extract_structural_features(self, setup: str, punchline: str, full_text: str) -> np.ndarray:
        """Extract 12-dimensional structural features"""
        features = np.zeros(12)
        
        # 0: Setup length ratio
        features[0] = len(setup) / max(len(full_text), 1)
        
        # 1: Punchline length ratio
        features[1] = len(punchline) / max(len(full_text), 1)
        
        # 2: Word count ratio (setup/punchline)
        setup_words = len(setup.split())
        punchline_words = len(punchline.split())
        features[2] = setup_words / max(punchline_words, 1)
        
        # 3: Question structure presence
        features[3] = 1.0 if '?' in setup else 0.0
        
        # 4: Exclamation structure presence
        features[4] = 1.0 if '!' in punchline else 0.0
        
        # 5: Dialogue structure (quotes presence)
        features[5] = 1.0 if '"' in full_text or "'" in full_text else 0.0
        
        # 6: List structure (numbered or bulleted)
        features[6] = 1.0 if re.search(r'[1-9]\.|\*|\-', full_text) else 0.0
        
        # 7: Callback structure (repeated words)
        setup_words_set = set(setup.lower().split())
        punchline_words_set = set(punchline.lower().split())
        features[7] = len(setup_words_set & punchline_words_set) / max(len(setup_words_set), 1)
        
        # 8: Timing structure (pauses, ellipses)
        features[8] = full_text.count('...') + full_text.count(',') * 0.5
        
        # 9: Narrative structure (story markers)
        story_markers = ['once', 'then', 'so', 'but', 'when', 'after']
        features[9] = sum(1 for marker in story_markers if marker in full_text.lower()) / len(story_markers)
        
        # 10: Contrast structure (but, however, instead)
        contrast_words = ['but', 'however', 'instead', 'actually', 'though']
        features[10] = 1.0 if any(word in full_text.lower() for word in contrast_words) else 0.0
        
        # 11: Escalation structure (more, most, even, also)
        escalation_words = ['more', 'most', 'even', 'also', 'plus', 'and']
        features[11] = sum(1 for word in escalation_words if word in full_text.lower()) / len(escalation_words)
        
        return features
    
    def _extract_content_features(self, joke_text: str) -> np.ndarray:
        """Extract 15-dimensional content features"""
        features = np.zeros(15)
        words = joke_text.lower().split()
        
        # 0: Semantic density (unique words / total words)
        features[0] = len(set(words)) / max(len(words), 1)
        
        # 1: Concept distance (abstract vs concrete words)
        abstract_words = ['idea', 'concept', 'thought', 'feeling', 'love', 'fear', 'hope']
        features[1] = sum(1 for word in words if word in abstract_words) / max(len(words), 1)
        
        # 2: Metaphor strength (metaphorical language indicators)
        metaphor_indicators = ['like', 'as', 'than', 'is', 'was', 'seems']
        features[2] = sum(1 for word in words if word in metaphor_indicators) / max(len(words), 1)
        
        # 3: Cultural reference density
        cultural_markers = ['tv', 'movie', 'celebrity', 'brand', 'politics', 'pop']
        features[3] = sum(1 for word in words if any(marker in word for marker in cultural_markers)) / max(len(words), 1)
        
        # 4: Temporal context (time references)
        time_words = ['yesterday', 'today', 'tomorrow', 'now', 'then', 'when', 'time']
        features[4] = sum(1 for word in words if word in time_words) / max(len(words), 1)
        
        # 5: Emotional valence (positive/negative words)
        positive_words = ['good', 'great', 'love', 'happy', 'fun', 'awesome', 'best']
        negative_words = ['bad', 'hate', 'sad', 'angry', 'worst', 'terrible', 'awful']
        pos_score = sum(1 for word in words if word in positive_words)
        neg_score = sum(1 for word in words if word in negative_words)
        features[5] = (pos_score - neg_score) / max(len(words), 1)
        
        # 6: Complexity score (syllable count approximation)
        vowels = 'aeiouy'
        syllable_count = sum(sum(1 for char in word if char in vowels) for word in words)
        features[6] = syllable_count / max(len(words), 1)
        
        # 7: Ambiguity level (words with multiple meanings)
        ambiguous_words = ['bank', 'bat', 'bark', 'date', 'fair', 'light', 'right', 'rock']
        features[7] = sum(1 for word in words if word in ambiguous_words) / max(len(words), 1)
        
        # 8: Surprise factor (unexpected word combinations)
        common_pairs = [('good', 'morning'), ('thank', 'you'), ('how', 'are')]
        unexpected_score = 1.0 - sum(1 for pair in common_pairs if all(word in words for word in pair)) / len(common_pairs)
        features[8] = unexpected_score
        
        # 9: Relatability index (common experience words)
        relatable_words = ['work', 'home', 'family', 'friend', 'food', 'money', 'school']
        features[9] = sum(1 for word in words if word in relatable_words) / max(len(words), 1)
        
        # 10: Cognitive load (sentence complexity)
        sentences = joke_text.split('.')
        avg_sentence_length = sum(len(s.split()) for s in sentences) / max(len(sentences), 1)
        features[10] = min(avg_sentence_length / 10.0, 1.0)  # Normalize to 0-1
        
        # 11: Linguistic creativity (unusual word usage)
        # Simple heuristic: words longer than 8 characters
        long_words = [word for word in words if len(word) > 8]
        features[11] = len(long_words) / max(len(words), 1)
        
        # 12: Reference depth (how many layers of reference)
        reference_indicators = ['remember', 'like', 'that', 'time', 'you', 'know']
        features[12] = sum(1 for word in words if word in reference_indicators) / max(len(words), 1)
        
        # 13: Context dependency (pronouns and context words)
        context_words = ['this', 'that', 'he', 'she', 'it', 'they', 'we', 'here', 'there']
        features[13] = sum(1 for word in words if word in context_words) / max(len(words), 1)
        
        # 14: Universal appeal (simple, common words)
        common_words = ['the', 'and', 'is', 'was', 'have', 'will', 'said', 'get', 'go']
        features[14] = sum(1 for word in words if word in common_words) / max(len(words), 1)
        
        return features
    
    def _extract_style_features(self, joke_text: str) -> np.ndarray:
        """Extract 10-dimensional style features"""
        features = np.zeros(10)
        words = joke_text.lower().split()
        
        # 0: Delivery style (casual vs formal indicators)
        casual_words = ['yeah', 'ok', 'cool', 'awesome', 'dude', 'guy', 'like']
        formal_words = ['indeed', 'certainly', 'however', 'therefore', 'furthermore']
        casual_score = sum(1 for word in words if word in casual_words)
        formal_score = sum(1 for word in words if word in formal_words)
        features[0] = (casual_score - formal_score) / max(len(words), 1)  # -1 to 1 scale
        
        # 1: Audience target (adult vs family-friendly)
        mature_indicators = ['drink', 'bar', 'wife', 'husband', 'work', 'boss', 'tax']
        features[1] = sum(1 for word in words if word in mature_indicators) / max(len(words), 1)
        
        # 2: Formality level (contractions and slang)
        contractions = ["'t", "'s", "'re", "'ll", "'ve", "'d"]
        contraction_count = sum(joke_text.count(cont) for cont in contractions)
        features[2] = contraction_count / max(len(words), 1)
        
        # 3: Interaction style (direct address)
        direct_words = ['you', 'your', 'yours', 'yourself']
        features[3] = sum(1 for word in words if word in direct_words) / max(len(words), 1)
        
        # 4: Timing preference (fast vs slow indicators)
        fast_indicators = ['quick', 'fast', 'rapid', 'immediately', 'now']
        slow_indicators = ['slow', 'wait', 'pause', 'think', 'consider']
        fast_score = sum(1 for word in words if word in fast_indicators)
        slow_score = sum(1 for word in words if word in slow_indicators)
        features[4] = (fast_score - slow_score) / max(len(words), 1)
        
        # 5: Energy level (exclamation and caps)
        exclamation_count = joke_text.count('!')
        caps_count = sum(1 for char in joke_text if char.isupper())
        features[5] = (exclamation_count + caps_count * 0.1) / max(len(joke_text), 1)
        
        # 6: Sophistication (complex vocabulary)
        sophisticated_words = ['nevertheless', 'furthermore', 'consequently', 'sophisticated']
        features[6] = sum(1 for word in words if word in sophisticated_words or len(word) > 10) / max(len(words), 1)
        
        # 7: Edginess (controversial or risky content indicators)
        edgy_indicators = ['weird', 'crazy', 'wild', 'insane', 'bizarre']
        features[7] = sum(1 for word in words if word in edgy_indicators) / max(len(words), 1)
        
        # 8: Wholesomeness (family-friendly indicators)
        wholesome_words = ['family', 'children', 'home', 'love', 'care', 'help', 'kind']
        features[8] = sum(1 for word in words if word in wholesome_words) / max(len(words), 1)
        
        # 9: Observational (everyday life references)
        observational_words = ['ever', 'notice', 'why', 'always', 'never', 'everyone', 'people']
        features[9] = sum(1 for word in words if word in observational_words) / max(len(words), 1)
        
        return features
    
    def _reconstruct_from_acp(self, acp_data: Dict[str, Any]) -> str:
        """Reconstruct joke text from ACP components"""
        if 'setup' in acp_data and 'punchline' in acp_data:
            return f"{acp_data['setup']} {acp_data['punchline']}"
        elif 'components' in acp_data:
            return " ".join(str(comp) for comp in acp_data['components'])
        else:
            return str(acp_data)
    
    def _enhance_with_acp_features(self, genome: JokeGenome, features: List[str]):
        """Enhance genome with ACP-specific features"""
        # Map ACP features to genome dimensions
        feature_mappings = {
            'semantic_search': 0,  # Enhance content features
            'personalization': 1,
            'content_filtering': 2,
            'timing_analysis': 8,  # Enhance structure features
            'audience_adaptation': 1,  # Enhance style features
        }
        
        for feature in features:
            if feature in feature_mappings:
                dim = feature_mappings[feature]
                if dim < len(genome.structure_genes):
                    genome.structure_genes[dim] = min(genome.structure_genes[dim] + 0.1, 1.0)
                elif dim - 12 < len(genome.content_genes):
                    genome.content_genes[dim - 12] = min(genome.content_genes[dim - 12] + 0.1, 1.0)
                elif dim - 27 < len(genome.style_genes):
                    genome.style_genes[dim - 27] = min(genome.style_genes[dim - 27] + 0.1, 1.0)
    
    def _enhance_with_acp_metrics(self, genome: JokeGenome, metrics: Dict[str, float]):
        """Enhance genome with ACP metrics"""
        # Use metrics to adjust fitness expectations
        if 'precision' in metrics:
            genome.fitness_vector[0] = metrics['precision']
        if 'recall' in metrics:
            genome.fitness_vector[1] = metrics['recall']
        if 'f1' in metrics:
            genome.fitness_vector[2] = metrics['f1']
    
    def decode_genome_to_joke_features(self, genome: JokeGenome) -> Dict[str, Any]:
        """Convert genome back to interpretable joke features"""
        return {
            'structural_features': {
                'setup_length_ratio': genome.structure_genes[0],
                'punchline_length_ratio': genome.structure_genes[1],
                'word_ratio': genome.structure_genes[2],
                'has_question': genome.structure_genes[3] > 0.5,
                'has_exclamation': genome.structure_genes[4] > 0.5,
                'dialogue_structure': genome.structure_genes[5] > 0.5,
                'list_structure': genome.structure_genes[6] > 0.5,
                'callback_strength': genome.structure_genes[7],
                'timing_elements': genome.structure_genes[8],
                'narrative_structure': genome.structure_genes[9],
                'contrast_structure': genome.structure_genes[10] > 0.5,
                'escalation_structure': genome.structure_genes[11]
            },
            'content_features': {
                'semantic_density': genome.content_genes[0],
                'concept_distance': genome.content_genes[1],
                'metaphor_strength': genome.content_genes[2],
                'cultural_references': genome.content_genes[3],
                'temporal_context': genome.content_genes[4],
                'emotional_valence': genome.content_genes[5],
                'complexity_score': genome.content_genes[6],
                'ambiguity_level': genome.content_genes[7],
                'surprise_factor': genome.content_genes[8],
                'relatability_index': genome.content_genes[9],
                'cognitive_load': genome.content_genes[10],
                'linguistic_creativity': genome.content_genes[11],
                'reference_depth': genome.content_genes[12],
                'context_dependency': genome.content_genes[13],
                'universal_appeal': genome.content_genes[14]
            },
            'style_features': {
                'formality_level': genome.style_genes[0],
                'audience_target': genome.style_genes[1],
                'contraction_usage': genome.style_genes[2],
                'interaction_style': genome.style_genes[3],
                'timing_preference': genome.style_genes[4],
                'energy_level': genome.style_genes[5],
                'sophistication': genome.style_genes[6],
                'edginess': genome.style_genes[7],
                'wholesomeness': genome.style_genes[8],
                'observational_style': genome.style_genes[9]
            },
            'fitness_vector': genome.fitness_vector.tolist()
        }
    
    def generate_random_genome(self) -> JokeGenome:
        """Generate a random genome for initialization"""
        return JokeGenome(
            structure_genes=np.random.random(12),
            content_genes=np.random.random(15),
            style_genes=np.random.random(10)
        )
    
    def validate_genome(self, genome: JokeGenome) -> bool:
        """Validate genome structure and constraints"""
        # Check dimensions
        if len(genome.structure_genes) != 12:
            return False
        if len(genome.content_genes) != 15:
            return False
        if len(genome.style_genes) != 10:
            return False
        
        # Check value ranges (most should be 0-1)
        if not all(0 <= val <= 1 for val in genome.structure_genes[[0,1,3,4,5,6,7,9,10]]):
            return False
        if not all(0 <= val <= 1 for val in genome.content_genes[[0,2,3,4,7,8,9,11,12,13,14]]):
            return False
        if not all(0 <= val <= 1 for val in genome.style_genes[[1,2,3,6,7,8,9]]):
            return False
        
        # Check special ranges for some features
        # Emotional valence can be -1 to 1
        if not (-1 <= genome.content_genes[5] <= 1):
            return False
        
        # Formality and timing preference can be -1 to 1
        if not (-1 <= genome.style_genes[0] <= 1):
            return False
        if not (-1 <= genome.style_genes[4] <= 1):
            return False
        
        return True


if __name__ == "__main__":
    # Example usage
    encoder = PhenotypeGenomeEncoder()
    
    # Test with a simple joke
    joke = "Why don't scientists trust atoms? Because they make up everything!"
    genome = encoder.encode_joke_text(joke)
    
    print("Joke Genome Analysis:")
    print(f"Structure genes: {genome.structure_genes}")
    print(f"Content genes: {genome.content_genes}")
    print(f"Style genes: {genome.style_genes}")
    print(f"Genome valid: {encoder.validate_genome(genome)}")
    
    # Test with ACP JSON
    acp_data = {
        "cmd": "AI_DEPLOYMENT",
        "component_id": "joke_generator",
        "joke_content": "I told my wife she was drawing her eyebrows too high. She looked surprised.",
        "features": ["semantic_search", "timing_analysis"],
        "metrics": {"precision": 0.85, "recall": 0.78, "f1": 0.81}
    }
    
    acp_genome = encoder.encode_acp_json(acp_data)
    features = encoder.decode_genome_to_joke_features(acp_genome)
    
    print("\nACP Genome Features:")
    for category, features_dict in features.items():
        print(f"\n{category}:")
        for feature, value in features_dict.items():
            if isinstance(value, float):
                print(f"  {feature}: {value:.3f}")
            else:
                print(f"  {feature}: {value}")