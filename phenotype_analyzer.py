"""
Phenotype Analyzer - Joke-to-Genome Mapping Functions
=====================================================

This module implements sophisticated analysis functions that extract genetic
signatures from comedy performances, map observable humor traits back to
underlying genetic structures, and enable evolutionary breeding strategies
based on phenotypic success patterns.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Union, Callable, Any
from enum import Enum
import re
import json
from collections import defaultdict, Counter
import math
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import textstat

# Import our custom modules
from fitness_dimensions import HumorFitnessSpace, FitnessDimension
from joke_genome import JokeGenome, Gene, Chromosome, ChromosomeType
from humor_taxonomy import TaxonomicProfile, HumorTaxonomist
from trait_interactions import InteractionNetwork


class AnalysisLevel(Enum):
    """Depth of phenotypic analysis."""
    SURFACE = "surface"           # Basic observable traits
    STRUCTURAL = "structural"     # Deep architectural analysis  
    COGNITIVE = "cognitive"       # Mental processing patterns
    CULTURAL = "cultural"         # Contextual embedding analysis
    COMPLETE = "complete"         # Full multi-dimensional analysis


class PerformanceContext(Enum):
    """Context types that influence phenotype expression."""
    OPEN_MIC = "open_mic"
    CLUB_SET = "club_set"
    THEATER_SHOW = "theater_show"
    CORPORATE_GIG = "corporate_gig"
    TV_APPEARANCE = "tv_appearance"
    PODCAST = "podcast"
    SOCIAL_MEDIA = "social_media"
    COMEDY_COMPETITION = "competition"


@dataclass
class JokeAnalysis:
    """Comprehensive analysis of a single joke specimen."""
    joke_id: str
    text_content: str
    performance_context: Optional[PerformanceContext] = None
    
    # Raw measurements
    structural_metrics: Dict[str, float] = field(default_factory=dict)
    linguistic_metrics: Dict[str, float] = field(default_factory=dict)
    cognitive_metrics: Dict[str, float] = field(default_factory=dict)
    emotional_metrics: Dict[str, float] = field(default_factory=dict)
    cultural_metrics: Dict[str, float] = field(default_factory=dict)
    temporal_metrics: Dict[str, float] = field(default_factory=dict)
    meta_metrics: Dict[str, float] = field(default_factory=dict)
    
    # Derived properties
    fitness_profile: Optional[Dict[str, Any]] = None
    taxonomic_classification: Optional[TaxonomicProfile] = None
    genetic_signature: Optional[Dict[str, float]] = None
    interaction_effects: Optional[Dict[str, float]] = None
    
    # Performance data
    audience_response: Optional[Dict[str, float]] = None
    success_metrics: Optional[Dict[str, float]] = None


class TextAnalyzer:
    """Sophisticated text analysis for extracting humor characteristics."""
    
    def __init__(self):
        # Initialize NLP tools
        try:
            self.sentiment_analyzer = SentimentIntensityAnalyzer()
        except LookupError:
            print("Downloading NLTK data...")
            nltk.download('vader_lexicon')
            self.sentiment_analyzer = SentimentIntensityAnalyzer()
        
        # Humor-specific pattern dictionaries
        self.setup_patterns = [
            r"so (i|my|this)",
            r"you know (how|when|what)",
            r"have you ever",
            r"the other day",
            r"my (mom|dad|wife|husband|friend)",
            r"went to (the|a)",
            r"was at (the|a)"
        ]
        
        self.punchline_patterns = [
            r"turns out",
            r"but then",
            r"apparently",
            r"it was actually",
            r"little did i know",
            r"guess what",
            r"well"
        ]
        
        self.callback_patterns = [
            r"remember (when|that)",
            r"like i said",
            r"going back to",
            r"as i mentioned"
        ]
        
        self.wordplay_indicators = [
            "pun", "double meaning", "play on words", "literally", "figuratively",
            "ironic", "irony", "metaphor", "analogy"
        ]
    
    def analyze_structure(self, text: str) -> Dict[str, float]:
        """Analyze structural characteristics of joke text."""
        
        sentences = self._split_into_sentences(text)
        words = text.split()
        
        metrics = {}
        
        # Setup complexity
        setup_indicators = sum(1 for pattern in self.setup_patterns 
                             if re.search(pattern, text.lower()))
        metrics["setup_complexity"] = min(setup_indicators / 3.0, 1.0)
        
        # Punchline identification
        punchline_indicators = sum(1 for pattern in self.punchline_patterns 
                                 if re.search(pattern, text.lower()))
        metrics["punchline_impact"] = min(punchline_indicators / 2.0, 1.0)
        
        # Narrative coherence
        pronouns = len([w for w in words if w.lower() in ['i', 'me', 'my', 'we', 'us', 'our']])
        narrative_score = min(pronouns / len(words) * 5, 1.0) if words else 0.0
        metrics["narrative_coherence"] = narrative_score
        
        # Callback density
        callback_indicators = sum(1 for pattern in self.callback_patterns 
                                if re.search(pattern, text.lower()))
        metrics["callback_density"] = min(callback_indicators / len(sentences), 1.0) if sentences else 0.0
        
        # Structural surprise (unconventional patterns)
        question_ratio = len([s for s in sentences if s.strip().endswith('?')]) / max(len(sentences), 1)
        exclamation_ratio = len([s for s in sentences if s.strip().endswith('!')]) / max(len(sentences), 1)
        metrics["structural_surprise"] = min((question_ratio + exclamation_ratio) * 2, 1.0)
        
        return metrics
    
    def analyze_linguistics(self, text: str) -> Dict[str, float]:
        """Analyze linguistic characteristics."""
        
        words = text.split()
        metrics = {}
        
        # Wordplay sophistication
        wordplay_score = sum(1 for indicator in self.wordplay_indicators 
                           if indicator in text.lower()) / max(len(self.wordplay_indicators), 1)
        metrics["wordplay_sophistication"] = wordplay_score
        
        # Phonetic humor (alliteration, rhyme patterns)
        alliteration_score = self._calculate_alliteration(words)
        rhyme_score = self._calculate_rhyme_patterns(words)
        metrics["phonetic_humor"] = (alliteration_score + rhyme_score) / 2
        
        # Semantic ambiguity (words with multiple meanings)
        ambiguous_words = self._count_ambiguous_words(words)
        metrics["semantic_ambiguity"] = min(ambiguous_words / max(len(words), 1) * 10, 1.0)
        
        # Register shifting (formal/informal language mixing)
        formal_words = self._count_formal_words(words)
        informal_words = self._count_informal_words(words)
        if words:
            formal_ratio = formal_words / len(words)
            informal_ratio = informal_words / len(words)
            metrics["register_shifting"] = abs(formal_ratio - informal_ratio) * 2
        else:
            metrics["register_shifting"] = 0.0
        
        # Linguistic economy (humor density per word)
        if words:
            word_count = len(words)
            # Estimate humor density based on punchline indicators and wordplay
            humor_elements = (metrics["wordplay_sophistication"] + 
                            len([w for w in words if w.lower() in ["but", "however", "actually", "turns"]]))
            metrics["linguistic_economy"] = min(humor_elements / word_count * 5, 1.0)
        else:
            metrics["linguistic_economy"] = 0.0
        
        return metrics
    
    def analyze_cognitive_load(self, text: str) -> Dict[str, float]:
        """Analyze cognitive processing requirements."""
        
        metrics = {}
        
        # Incongruity resolution (contradiction patterns)
        contradiction_words = ["but", "however", "actually", "though", "except", "surprisingly"]
        contradiction_score = sum(1 for word in contradiction_words if word in text.lower())
        metrics["incongruity_resolution"] = min(contradiction_score / 3.0, 1.0)
        
        # Expectation violation (surprise indicators)
        surprise_words = ["unexpected", "suddenly", "surprise", "shock", "amazed", "unbelievable"]
        surprise_score = sum(1 for word in surprise_words if word in text.lower())
        metrics["expectation_violation"] = min(surprise_score / 2.0, 1.0)
        
        # Cognitive load balance using readability
        flesch_score = textstat.flesch_reading_ease(text)
        # Convert Flesch score (0-100) to 0-1 scale, inverted (higher Flesch = lower cognitive load)
        metrics["cognitive_load_balance"] = max(0, min(1, flesch_score / 100))
        
        # Pattern breaking (unusual sentence structures)
        sentences = self._split_into_sentences(text)
        avg_sentence_length = np.mean([len(s.split()) for s in sentences]) if sentences else 0
        length_variance = np.var([len(s.split()) for s in sentences]) if len(sentences) > 1 else 0
        metrics["pattern_breaking"] = min(length_variance / max(avg_sentence_length, 1) / 10, 1.0)
        
        # Mental model disruption (reality-questioning content)
        disruption_indicators = ["imagine", "what if", "suppose", "pretend", "reality", "actually"]
        disruption_score = sum(1 for word in disruption_indicators if word in text.lower())
        metrics["mental_model_disruption"] = min(disruption_score / 3.0, 1.0)
        
        return metrics
    
    def analyze_emotional_content(self, text: str) -> Dict[str, float]:
        """Analyze emotional characteristics using sentiment analysis."""
        
        sentiment_scores = self.sentiment_analyzer.polarity_scores(text)
        metrics = {}
        
        # Surprise intensity (based on emotional extremes)
        emotional_extremity = max(abs(sentiment_scores['pos']), abs(sentiment_scores['neg']))
        metrics["surprise_intensity"] = emotional_extremity
        
        # Relatability (personal pronouns and common experiences)
        personal_words = ['i', 'me', 'my', 'we', 'us', 'our', 'you', 'your']
        words = text.lower().split()
        personal_ratio = sum(1 for word in words if word in personal_words) / max(len(words), 1)
        metrics["relatability_index"] = min(personal_ratio * 5, 1.0)
        
        # Embarrassment factor (shame/awkwardness indicators)
        embarrassment_words = ['awkward', 'embarrassing', 'cringe', 'uncomfortable', 'shame', 'mortified']
        embarrassment_score = sum(1 for word in embarrassment_words if word in text.lower())
        metrics["embarrassment_factor"] = min(embarrassment_score / 2.0, 1.0)
        
        # Joy induction (positive sentiment strength)
        metrics["joy_induction"] = max(0, sentiment_scores['pos'])
        
        # Anxiety relief (tension words followed by resolution)
        tension_words = ['stress', 'worry', 'anxiety', 'nervous', 'scared', 'panic']
        relief_words = ['relief', 'calm', 'better', 'okay', 'fine', 'relaxed']
        tension_score = sum(1 for word in tension_words if word in text.lower())
        relief_score = sum(1 for word in relief_words if word in text.lower())
        metrics["anxiety_relief"] = min(min(tension_score, relief_score) / 2.0, 1.0)
        
        # Schadenfreude level (others' misfortune)
        other_pronouns = ['he', 'she', 'they', 'him', 'her', 'them']
        negative_outcomes = ['failed', 'fell', 'lost', 'broke', 'embarrassed', 'mistake']
        other_ratio = sum(1 for word in words if word in other_pronouns) / max(len(words), 1)
        negative_ratio = sum(1 for word in negative_outcomes if word in text.lower()) / max(len(words), 1)
        metrics["schadenfreude_level"] = min(other_ratio * negative_ratio * 10, 1.0)
        
        return metrics
    
    def analyze_cultural_context(self, text: str) -> Dict[str, float]:
        """Analyze cultural and contextual references."""
        
        metrics = {}
        
        # Cultural specificity (references to specific culture/location/time)
        cultural_indicators = [
            'american', 'british', 'millennial', 'boomer', 'gen z', 'new york', 'california',
            'tiktok', 'twitter', 'instagram', 'netflix', 'uber', 'amazon', 'google',
            'trump', 'biden', 'covid', 'pandemic', 'zoom', 'remote work'
        ]
        cultural_score = sum(1 for indicator in cultural_indicators if indicator in text.lower())
        metrics["cultural_specificity"] = min(cultural_score / 5.0, 1.0)
        
        # Zeitgeist relevance (current events, trending topics)
        zeitgeist_indicators = [
            'covid', 'pandemic', 'zoom', 'tiktok', 'instagram', 'social media', 'influencer',
            'streaming', 'netflix', 'remote work', 'climate change', 'ai', 'crypto'
        ]
        zeitgeist_score = sum(1 for indicator in zeitgeist_indicators if indicator in text.lower())
        metrics["zeitgeist_relevance"] = min(zeitgeist_score / 3.0, 1.0)
        
        # Reference accessibility (common vs obscure references)
        common_refs = ['mom', 'dad', 'work', 'school', 'car', 'phone', 'food', 'money', 'time']
        obscure_refs = ['cryptocurrency', 'quantum', 'algorithms', 'philosophy', 'existential']
        common_score = sum(1 for ref in common_refs if ref in text.lower())
        obscure_score = sum(1 for ref in obscure_refs if ref in text.lower())
        
        if common_score + obscure_score > 0:
            accessibility = common_score / (common_score + obscure_score)
        else:
            accessibility = 0.5  # Neutral if no references detected
        metrics["reference_accessibility"] = accessibility
        
        # Taboo navigation (sensitive topic handling)
        taboo_topics = ['sex', 'death', 'religion', 'politics', 'race', 'gender', 'money']
        taboo_score = sum(1 for topic in taboo_topics if topic in text.lower())
        metrics["taboo_navigation"] = min(taboo_score / 3.0, 1.0)
        
        # In-group signaling (specialized knowledge/identity markers)
        ingroup_markers = [
            'we all know', 'you know what i mean', 'fellow', 'community', 'culture',
            'generation', 'millennials', 'boomers', 'parents', 'adults'
        ]
        ingroup_score = sum(1 for marker in ingroup_markers if marker in text.lower())
        metrics["in_group_signaling"] = min(ingroup_score / 2.0, 1.0)
        
        return metrics
    
    def analyze_meta_properties(self, text: str) -> Dict[str, float]:
        """Analyze meta-cognitive and self-referential properties."""
        
        metrics = {}
        
        # Self-awareness (references to comedy itself)
        meta_indicators = [
            'joke', 'funny', 'comedy', 'laugh', 'punchline', 'bit', 'material',
            'audience', 'crowd', 'stage', 'microphone', 'comedian'
        ]
        meta_score = sum(1 for indicator in meta_indicators if indicator in text.lower())
        metrics["self_awareness"] = min(meta_score / 3.0, 1.0)
        
        # Genre conformity (traditional vs experimental structure)
        traditional_markers = ['setup', 'punchline', 'so', 'but', 'then']
        experimental_markers = ['meta', 'anti-joke', 'deconstruct', 'subvert', 'break']
        
        traditional_score = sum(1 for marker in traditional_markers if marker in text.lower())
        experimental_score = sum(1 for marker in experimental_markers if marker in text.lower())
        
        total_markers = traditional_score + experimental_score
        if total_markers > 0:
            conformity = traditional_score / total_markers
        else:
            conformity = 0.5  # Neutral if no markers
        metrics["genre_conformity"] = conformity
        
        # Originality score (uncommon word combinations, unique phrasing)
        words = text.lower().split()
        unique_bigrams = set(zip(words, words[1:])) if len(words) > 1 else set()
        common_bigrams = {('and', 'then'), ('but', 'then'), ('so', 'i'), ('you', 'know')}
        
        if unique_bigrams:
            originality = 1 - (len(common_bigrams & unique_bigrams) / len(unique_bigrams))
        else:
            originality = 0.5
        metrics["originality_score"] = originality
        
        # Memetic potential (shareable, quotable elements)
        shareable_indicators = [
            'like', 'when', 'that moment', 'relatable', 'mood', 'literally', 'basically'
        ]
        shareable_score = sum(1 for indicator in shareable_indicators if indicator in text.lower())
        metrics["memetic_potential"] = min(shareable_score / 3.0, 1.0)
        
        # Quotability (memorable phrases, standalone value)
        sentences = self._split_into_sentences(text)
        short_sentences = [s for s in sentences if len(s.split()) <= 10]  # Quotable length
        punchy_sentences = [s for s in short_sentences if any(word in s.lower() 
                                                            for word in ['never', 'always', 'every', 'all'])]
        
        quotability = len(punchy_sentences) / max(len(sentences), 1)
        metrics["quotability"] = quotability
        
        # Adaptability (context-independent vs context-dependent)
        context_dependent_words = [
            'here', 'this place', 'tonight', 'today', 'yesterday', 'local', 'nearby'
        ]
        context_score = sum(1 for word in context_dependent_words if word in text.lower())
        # Higher context dependence = lower adaptability
        metrics["adaptability"] = max(0, 1 - (context_score / max(len(words), 1) * 10))
        
        return metrics
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _calculate_alliteration(self, words: List[str]) -> float:
        """Calculate alliteration score."""
        if len(words) < 2:
            return 0.0
        
        alliterative_pairs = 0
        for i in range(len(words) - 1):
            if words[i] and words[i+1] and words[i][0].lower() == words[i+1][0].lower():
                alliterative_pairs += 1
        
        return alliterative_pairs / (len(words) - 1)
    
    def _calculate_rhyme_patterns(self, words: List[str]) -> float:
        """Simple rhyme pattern detection."""
        # Very basic rhyme detection based on word endings
        word_endings = [word[-2:].lower() if len(word) >= 2 else word.lower() for word in words]
        ending_counts = Counter(word_endings)
        
        rhyming_words = sum(count for count in ending_counts.values() if count > 1)
        return min(rhyming_words / max(len(words), 1), 1.0)
    
    def _count_ambiguous_words(self, words: List[str]) -> int:
        """Count words that commonly have multiple meanings."""
        ambiguous_words = [
            'bank', 'bark', 'bat', 'bow', 'can', 'close', 'fair', 'fine', 'left',
            'match', 'park', 'right', 'rock', 'rose', 'saw', 'watch', 'well'
        ]
        return sum(1 for word in words if word.lower() in ambiguous_words)
    
    def _count_formal_words(self, words: List[str]) -> int:
        """Count formal/academic vocabulary."""
        formal_words = [
            'furthermore', 'however', 'nevertheless', 'consequently', 'therefore',
            'subsequently', 'acquire', 'demonstrate', 'facilitate', 'implement'
        ]
        return sum(1 for word in words if word.lower() in formal_words)
    
    def _count_informal_words(self, words: List[str]) -> int:
        """Count informal/colloquial vocabulary."""
        informal_words = [
            'gonna', 'wanna', 'yeah', 'nah', 'cool', 'awesome', 'crazy', 'weird',
            'stuff', 'things', 'like', 'totally', 'literally', 'basically'
        ]
        return sum(1 for word in words if word.lower() in informal_words)


class PhenotypeAnalyzer:
    """Main analyzer class for extracting genetic signatures from comedy phenotypes."""
    
    def __init__(self):
        self.text_analyzer = TextAnalyzer()
        self.fitness_space = HumorFitnessSpace()
        self.taxonomist = HumorTaxonomist()
        self.interaction_network = InteractionNetwork()
        
        # Analysis history for learning
        self.analysis_history: List[JokeAnalysis] = []
        
        # Trained models (would be loaded from files in practice)
        self.genre_classifier = None
        self.success_predictor = None
    
    def analyze_joke(self, text: str, joke_id: Optional[str] = None,
                    context: Optional[PerformanceContext] = None,
                    audience_data: Optional[Dict[str, float]] = None,
                    analysis_level: AnalysisLevel = AnalysisLevel.COMPLETE) -> JokeAnalysis:
        """Perform comprehensive phenotypic analysis of a joke."""
        
        if joke_id is None:
            joke_id = f"joke_{len(self.analysis_history)}"
        
        analysis = JokeAnalysis(
            joke_id=joke_id,
            text_content=text,
            performance_context=context,
            audience_response=audience_data
        )
        
        # Extract raw metrics based on analysis level
        if analysis_level in [AnalysisLevel.STRUCTURAL, AnalysisLevel.COMPLETE]:
            analysis.structural_metrics = self.text_analyzer.analyze_structure(text)
        
        if analysis_level in [AnalysisLevel.STRUCTURAL, AnalysisLevel.COMPLETE]:
            analysis.linguistic_metrics = self.text_analyzer.analyze_linguistics(text)
        
        if analysis_level in [AnalysisLevel.COGNITIVE, AnalysisLevel.COMPLETE]:
            analysis.cognitive_metrics = self.text_analyzer.analyze_cognitive_load(text)
        
        if analysis_level in [AnalysisLevel.COMPLETE]:
            analysis.emotional_metrics = self.text_analyzer.analyze_emotional_content(text)
            analysis.cultural_metrics = self.text_analyzer.analyze_cultural_context(text)
            analysis.meta_metrics = self.text_analyzer.analyze_meta_properties(text)
        
        # Add temporal metrics (would require performance data in practice)
        if analysis_level == AnalysisLevel.COMPLETE:
            analysis.temporal_metrics = self._estimate_temporal_metrics(text, context)
        
        # Calculate derived properties
        if analysis_level == AnalysisLevel.COMPLETE:
            all_metrics = {}
            all_metrics.update(analysis.structural_metrics)
            all_metrics.update(analysis.linguistic_metrics)
            all_metrics.update(analysis.cognitive_metrics)
            all_metrics.update(analysis.emotional_metrics)
            all_metrics.update(analysis.cultural_metrics)
            all_metrics.update(analysis.temporal_metrics)
            all_metrics.update(analysis.meta_metrics)
            
            # Fitness profile
            analysis.fitness_profile = self.fitness_space.get_fitness_profile(all_metrics)
            
            # Taxonomic classification
            context_dict = {"venue_type": context.value} if context else None
            analysis.taxonomic_classification = self.taxonomist.classify_humor(
                all_metrics, context_dict
            )
            
            # Genetic signature extraction
            analysis.genetic_signature = self._extract_genetic_signature(all_metrics)
            
            # Interaction effects
            analysis.interaction_effects = self.interaction_network.calculate_network_effects(
                all_metrics
            )
            
            # Success prediction
            if audience_data:
                analysis.success_metrics = self._predict_success(all_metrics, audience_data)
        
        # Store analysis
        self.analysis_history.append(analysis)
        
        return analysis
    
    def _estimate_temporal_metrics(self, text: str, context: Optional[PerformanceContext]) -> Dict[str, float]:
        """Estimate temporal characteristics from text structure."""
        
        sentences = re.split(r'[.!?]+', text)
        words = text.split()
        
        metrics = {}
        
        # Timing precision (estimated from punctuation and structure)
        pause_indicators = text.count(',') + text.count('...') + text.count('--')
        metrics["timing_precision"] = min(pause_indicators / max(len(sentences), 1) / 2, 1.0)
        
        # Pace variation (sentence length variation)
        if len(sentences) > 1:
            sentence_lengths = [len(s.split()) for s in sentences if s.strip()]
            if sentence_lengths:
                length_variance = np.var(sentence_lengths)
                avg_length = np.mean(sentence_lengths)
                metrics["pace_variation"] = min(length_variance / max(avg_length, 1) / 5, 1.0)
            else:
                metrics["pace_variation"] = 0.0
        else:
            metrics["pace_variation"] = 0.0
        
        # Build effectiveness (escalating structure)
        escalation_words = ['more', 'even', 'worse', 'better', 'bigger', 'smaller']
        escalation_score = sum(1 for word in escalation_words if word in text.lower())
        metrics["build_effectiveness"] = min(escalation_score / 3.0, 1.0)
        
        # Pause optimization (strategic silence indicators)
        pause_markers = ['...', '--', 'wait', 'pause', '*pause*']
        pause_score = sum(text.lower().count(marker) for marker in pause_markers)
        metrics["pause_optimization"] = min(pause_score / 2.0, 1.0)
        
        # Rhythm quality (overall flow)
        if words:
            # Simple rhythm based on word length patterns
            word_lengths = [len(word) for word in words]
            rhythm_score = 1.0 - (np.var(word_lengths) / max(np.mean(word_lengths), 1) / 10)
            metrics["rhythm_quality"] = max(0, min(rhythm_score, 1.0))
        else:
            metrics["rhythm_quality"] = 0.0
        
        return metrics
    
    def _extract_genetic_signature(self, phenotype_metrics: Dict[str, float]) -> Dict[str, float]:
        """Extract genetic trait signatures from phenotypic measurements."""
        
        genetic_signature = {}
        
        # Map phenotype to genotype using reverse engineering
        # In practice, this would use machine learning models trained on genome-phenotype pairs
        
        # STRUCTURAL CHROMOSOME GENES
        genetic_signature["setup_arch"] = (
            phenotype_metrics.get("setup_complexity", 0) * 0.8 +
            phenotype_metrics.get("narrative_coherence", 0) * 0.2
        )
        
        genetic_signature["punchline_force"] = (
            phenotype_metrics.get("punchline_impact", 0) * 0.9 +
            phenotype_metrics.get("surprise_intensity", 0) * 0.1
        )
        
        genetic_signature["narrative_flow"] = (
            phenotype_metrics.get("narrative_coherence", 0) * 0.7 +
            phenotype_metrics.get("structural_surprise", 0) * -0.3  # Coherence vs surprise
        )
        
        genetic_signature["callback_weaving"] = phenotype_metrics.get("callback_density", 0)
        
        genetic_signature["format_innovation"] = (
            phenotype_metrics.get("structural_surprise", 0) * 0.6 +
            phenotype_metrics.get("originality_score", 0) * 0.4
        )
        
        # LINGUISTIC CHROMOSOME GENES
        genetic_signature["wordplay_engine"] = (
            phenotype_metrics.get("wordplay_sophistication", 0) * 0.8 +
            phenotype_metrics.get("semantic_ambiguity", 0) * 0.2
        )
        
        genetic_signature["phonetic_processor"] = phenotype_metrics.get("phonetic_humor", 0)
        
        genetic_signature["semantic_multiplexer"] = (
            phenotype_metrics.get("semantic_ambiguity", 0) * 0.7 +
            phenotype_metrics.get("incongruity_resolution", 0) * 0.3
        )
        
        genetic_signature["register_shifter"] = phenotype_metrics.get("register_shifting", 0)
        
        genetic_signature["economy_optimizer"] = phenotype_metrics.get("linguistic_economy", 0)
        
        # COGNITIVE CHROMOSOME GENES
        genetic_signature["incongruity_resolver"] = phenotype_metrics.get("incongruity_resolution", 0)
        
        genetic_signature["expectation_subverter"] = (
            phenotype_metrics.get("expectation_violation", 0) * 0.8 +
            phenotype_metrics.get("surprise_intensity", 0) * 0.2
        )
        
        genetic_signature["cognitive_load_balancer"] = phenotype_metrics.get("cognitive_load_balance", 0)
        
        genetic_signature["pattern_breaker"] = phenotype_metrics.get("pattern_breaking", 0)
        
        genetic_signature["assumption_challenger"] = phenotype_metrics.get("mental_model_disruption", 0)
        
        # EMOTIONAL CHROMOSOME GENES
        genetic_signature["surprise_amplifier"] = phenotype_metrics.get("surprise_intensity", 0)
        
        genetic_signature["relatability_matcher"] = phenotype_metrics.get("relatability_index", 0)
        
        genetic_signature["embarrassment_modulator"] = phenotype_metrics.get("embarrassment_factor", 0)
        
        genetic_signature["joy_inducer"] = phenotype_metrics.get("joy_induction", 0)
        
        genetic_signature["tension_releaser"] = phenotype_metrics.get("anxiety_relief", 0)
        
        genetic_signature["schadenfreude_limiter"] = max(0, 1 - phenotype_metrics.get("schadenfreude_level", 0))
        
        # CULTURAL CHROMOSOME GENES
        genetic_signature["cultural_depth_sensor"] = phenotype_metrics.get("cultural_specificity", 0)
        
        genetic_signature["zeitgeist_detector"] = phenotype_metrics.get("zeitgeist_relevance", 0)
        
        genetic_signature["reference_translator"] = phenotype_metrics.get("reference_accessibility", 0)
        
        genetic_signature["taboo_navigator"] = phenotype_metrics.get("taboo_navigation", 0)
        
        genetic_signature["in_group_signaler"] = phenotype_metrics.get("in_group_signaling", 0)
        
        # TEMPORAL CHROMOSOME GENES
        genetic_signature["timing_precision"] = phenotype_metrics.get("timing_precision", 0)
        
        genetic_signature["pace_modulator"] = phenotype_metrics.get("pace_variation", 0)
        
        genetic_signature["tension_builder"] = phenotype_metrics.get("build_effectiveness", 0)
        
        genetic_signature["pause_optimizer"] = phenotype_metrics.get("pause_optimization", 0)
        
        genetic_signature["rhythm_generator"] = phenotype_metrics.get("rhythm_quality", 0)
        
        # META CHROMOSOME GENES
        genetic_signature["meta_awareness"] = phenotype_metrics.get("self_awareness", 0)
        
        genetic_signature["genre_conformity_controller"] = phenotype_metrics.get("genre_conformity", 0)
        
        genetic_signature["originality_driver"] = phenotype_metrics.get("originality_score", 0)
        
        genetic_signature["meme_generator"] = phenotype_metrics.get("memetic_potential", 0)
        
        genetic_signature["quotability_enhancer"] = phenotype_metrics.get("quotability", 0)
        
        genetic_signature["adaptability_engine"] = phenotype_metrics.get("adaptability", 0)
        
        return genetic_signature
    
    def _predict_success(self, metrics: Dict[str, float], 
                        audience_data: Dict[str, float]) -> Dict[str, float]:
        """Predict success metrics based on joke characteristics and audience response."""
        
        success_metrics = {}
        
        # Laugh rate prediction (simplified model)
        laugh_predictors = [
            metrics.get("joy_induction", 0) * 0.3,
            metrics.get("surprise_intensity", 0) * 0.25,
            metrics.get("relatability_index", 0) * 0.2,
            metrics.get("timing_precision", 0) * 0.15,
            metrics.get("punchline_impact", 0) * 0.1
        ]
        predicted_laugh_rate = sum(laugh_predictors)
        success_metrics["predicted_laugh_rate"] = predicted_laugh_rate
        
        # Memorability prediction
        memory_predictors = [
            metrics.get("quotability", 0) * 0.4,
            metrics.get("surprise_intensity", 0) * 0.3,
            metrics.get("originality_score", 0) * 0.2,
            metrics.get("callback_density", 0) * 0.1
        ]
        predicted_memorability = sum(memory_predictors)
        success_metrics["predicted_memorability"] = predicted_memorability
        
        # Viral potential prediction
        viral_predictors = [
            metrics.get("memetic_potential", 0) * 0.4,
            metrics.get("zeitgeist_relevance", 0) * 0.3,
            metrics.get("adaptability", 0) * 0.2,
            metrics.get("quotability", 0) * 0.1
        ]
        predicted_viral_potential = sum(viral_predictors)
        success_metrics["predicted_viral_potential"] = predicted_viral_potential
        
        # Compare with actual audience response if available
        if audience_data:
            actual_laugh_rate = audience_data.get("laugh_rate", 0)
            success_metrics["prediction_accuracy"] = 1 - abs(predicted_laugh_rate - actual_laugh_rate)
            
            overall_rating = audience_data.get("overall_rating", 0)
            success_metrics["audience_satisfaction"] = overall_rating
        
        return success_metrics
    
    def create_genome_from_analysis(self, analysis: JokeAnalysis) -> JokeGenome:
        """Create a JokeGenome based on phenotypic analysis."""
        
        if not analysis.genetic_signature:
            raise ValueError("Analysis must include genetic signature")
        
        # Start with default genome structure
        genome = JokeGenome()
        
        # Update gene expression levels based on genetic signature
        for chromosome in genome.chromosomes.values():
            for gene in chromosome.genes:
                if gene.gene_id in analysis.genetic_signature:
                    target_expression = analysis.genetic_signature[gene.gene_id]
                    
                    # Set dominant allele to target expression
                    gene.alleles[0] = target_expression
                    
                    # Set expression level high if trait is strong
                    gene.expression_level = min(target_expression + 0.1, 1.0)
        
        return genome
    
    def batch_analyze_corpus(self, joke_texts: List[str], 
                           contexts: Optional[List[PerformanceContext]] = None,
                           audience_data: Optional[List[Dict[str, float]]] = None) -> List[JokeAnalysis]:
        """Analyze a corpus of jokes for pattern identification."""
        
        analyses = []
        
        for i, text in enumerate(joke_texts):
            context = contexts[i] if contexts and i < len(contexts) else None
            audience = audience_data[i] if audience_data and i < len(audience_data) else None
            
            analysis = self.analyze_joke(
                text=text,
                joke_id=f"corpus_{i}",
                context=context,
                audience_data=audience,
                analysis_level=AnalysisLevel.COMPLETE
            )
            analyses.append(analysis)
        
        return analyses
    
    def identify_successful_patterns(self, analyses: List[JokeAnalysis],
                                   success_threshold: float = 0.7) -> Dict[str, Any]:
        """Identify patterns that correlate with success across analyses."""
        
        if not analyses:
            return {}
        
        # Separate successful and unsuccessful jokes
        successful = [a for a in analyses 
                     if a.success_metrics and a.success_metrics.get("audience_satisfaction", 0) >= success_threshold]
        unsuccessful = [a for a in analyses 
                       if a.success_metrics and a.success_metrics.get("audience_satisfaction", 0) < success_threshold]
        
        if not successful:
            return {"error": "No successful jokes found"}
        
        patterns = {}
        
        # Analyze fitness dimension patterns
        if successful[0].fitness_profile:
            success_fitness = []
            failure_fitness = []
            
            for joke in successful:
                if joke.fitness_profile:
                    success_fitness.append(joke.fitness_profile['fitness_vector'])
            
            for joke in unsuccessful:
                if joke.fitness_profile:
                    failure_fitness.append(joke.fitness_profile['fitness_vector'])
            
            if success_fitness and failure_fitness:
                success_mean = np.mean(success_fitness, axis=0)
                failure_mean = np.mean(failure_fitness, axis=0)
                
                # Find dimensions with biggest differences
                differences = success_mean - failure_mean
                dimension_names = list(self.fitness_space.dimensions.keys())
                
                patterns["fitness_differentiators"] = [
                    {"dimension": dimension_names[i], "difference": diff}
                    for i, diff in enumerate(differences)
                    if abs(diff) > 0.1  # Meaningful difference threshold
                ]
                patterns["fitness_differentiators"].sort(key=lambda x: abs(x["difference"]), reverse=True)
        
        # Analyze taxonomic patterns
        taxonomic_success = defaultdict(int)
        taxonomic_total = defaultdict(int)
        
        for joke in analyses:
            if joke.taxonomic_classification:
                tax_key = joke.taxonomic_classification.get_taxonomic_string()
                taxonomic_total[tax_key] += 1
                
                if joke in successful:
                    taxonomic_success[tax_key] += 1
        
        taxonomic_success_rates = {
            tax: taxonomic_success[tax] / taxonomic_total[tax]
            for tax in taxonomic_total
            if taxonomic_total[tax] >= 2  # At least 2 examples
        }
        
        patterns["successful_taxonomies"] = sorted(
            taxonomic_success_rates.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        # Genetic signature patterns
        if successful[0].genetic_signature:
            successful_genes = []
            unsuccessful_genes = []
            
            for joke in successful:
                if joke.genetic_signature:
                    successful_genes.append(joke.genetic_signature)
            
            for joke in unsuccessful:
                if joke.genetic_signature:
                    unsuccessful_genes.append(joke.genetic_signature)
            
            if successful_genes and unsuccessful_genes:
                gene_patterns = {}
                all_genes = set()
                for signature in successful_genes + unsuccessful_genes:
                    all_genes.update(signature.keys())
                
                for gene in all_genes:
                    success_values = [sig.get(gene, 0) for sig in successful_genes]
                    failure_values = [sig.get(gene, 0) for sig in unsuccessful_genes]
                    
                    if success_values and failure_values:
                        success_mean = np.mean(success_values)
                        failure_mean = np.mean(failure_values)
                        difference = success_mean - failure_mean
                        
                        if abs(difference) > 0.1:
                            gene_patterns[gene] = {
                                "success_mean": success_mean,
                                "failure_mean": failure_mean,
                                "difference": difference
                            }
                
                patterns["genetic_differentiators"] = sorted(
                    gene_patterns.items(),
                    key=lambda x: abs(x[1]["difference"]),
                    reverse=True
                )[:15]
        
        return patterns
    
    def generate_breeding_recommendations(self, target_traits: Dict[str, float],
                                        available_genomes: List[JokeGenome]) -> Dict[str, Any]:
        """Generate breeding recommendations to achieve target traits."""
        
        if len(available_genomes) < 2:
            return {"error": "Need at least 2 genomes for breeding recommendations"}
        
        recommendations = {}
        
        # Calculate fitness of each genome for target traits
        genome_fitness = []
        for genome in available_genomes:
            phenotype = genome.express_phenotype()
            
            # Calculate how well this genome matches target traits
            fitness = 0.0
            trait_count = 0
            
            for trait, target_value in target_traits.items():
                if trait in phenotype:
                    trait_fitness = 1.0 - abs(phenotype[trait] - target_value)
                    fitness += trait_fitness
                    trait_count += 1
            
            average_fitness = fitness / trait_count if trait_count > 0 else 0.0
            genome_fitness.append((genome, average_fitness, phenotype))
        
        # Sort by fitness
        genome_fitness.sort(key=lambda x: x[1], reverse=True)
        
        # Recommend best breeding pairs
        best_pairs = []
        for i in range(min(3, len(genome_fitness) - 1)):  # Top 3 breeding strategies
            parent1 = genome_fitness[i]
            
            # Find complementary parent
            best_complement = None
            best_complement_score = 0.0
            
            for j in range(i + 1, len(genome_fitness)):
                parent2 = genome_fitness[j]
                
                # Calculate complementarity (how well they fill each other's gaps)
                complement_score = 0.0
                for trait, target_value in target_traits.items():
                    if trait in parent1[2] and trait in parent2[2]:
                        p1_gap = abs(parent1[2][trait] - target_value)
                        p2_gap = abs(parent2[2][trait] - target_value)
                        
                        # Reward pairs where one parent is strong where other is weak
                        if p1_gap < 0.3 and p2_gap > 0.3:
                            complement_score += (0.3 - p1_gap) * (p2_gap - 0.3)
                        elif p2_gap < 0.3 and p1_gap > 0.3:
                            complement_score += (0.3 - p2_gap) * (p1_gap - 0.3)
                
                if complement_score > best_complement_score:
                    best_complement = parent2
                    best_complement_score = complement_score
            
            if best_complement:
                best_pairs.append({
                    "parent1_fitness": parent1[1],
                    "parent2_fitness": best_complement[1],
                    "complementarity": best_complement_score,
                    "parent1_id": parent1[0].genome_id,
                    "parent2_id": best_complement[0].genome_id,
                    "expected_improvement": (parent1[1] + best_complement[1]) / 2 + best_complement_score * 0.1
                })
        
        recommendations["breeding_pairs"] = sorted(best_pairs, key=lambda x: x["expected_improvement"], reverse=True)
        
        # Identify missing traits that need external introduction
        missing_traits = {}
        for trait, target_value in target_traits.items():
            best_available = max(
                (phenotype.get(trait, 0) for _, _, phenotype in genome_fitness),
                default=0.0
            )
            
            if best_available < target_value - 0.2:  # Significant gap
                missing_traits[trait] = {
                    "target": target_value,
                    "best_available": best_available,
                    "gap": target_value - best_available
                }
        
        recommendations["missing_traits"] = missing_traits
        
        # Mutation recommendations
        mutation_targets = []
        for trait, gap_info in missing_traits.items():
            if gap_info["gap"] > 0.3:  # Large gap suggests mutation needed
                mutation_targets.append({
                    "trait": trait,
                    "recommended_mutation_strength": min(gap_info["gap"], 0.5),
                    "priority": gap_info["gap"]
                })
        
        recommendations["mutation_targets"] = sorted(mutation_targets, key=lambda x: x["priority"], reverse=True)
        
        return recommendations


# Convenience functions
def analyze_single_joke(text: str, context: Optional[PerformanceContext] = None) -> JokeAnalysis:
    """Quick analysis of a single joke."""
    analyzer = PhenotypeAnalyzer()
    return analyzer.analyze_joke(text, context=context)


def extract_genome_from_joke(text: str) -> JokeGenome:
    """Extract genetic signature and create genome from joke text."""
    analyzer = PhenotypeAnalyzer()
    analysis = analyzer.analyze_joke(text, analysis_level=AnalysisLevel.COMPLETE)
    return analyzer.create_genome_from_analysis(analysis)


# Example usage and testing
if __name__ == "__main__":
    # Test the analyzer
    analyzer = PhenotypeAnalyzer()
    
    test_joke = """
    So I went to the doctor last week, and he said I have the heart of a 20-year-old. 
    I was so excited! Then he said, "But we need to discuss where you got it."
    Apparently "I bought it online" isn't a satisfactory answer.
    """
    
    # Analyze the joke
    analysis = analyzer.analyze_joke(
        text=test_joke,
        joke_id="test_001",
        context=PerformanceContext.OPEN_MIC,
        analysis_level=AnalysisLevel.COMPLETE
    )
    
    print("Phenotype Analysis Results")
    print("=" * 40)
    print(f"Joke ID: {analysis.joke_id}")
    print(f"Context: {analysis.performance_context}")
    
    if analysis.fitness_profile:
        print(f"\nOverall Fitness: {analysis.fitness_profile['aggregate_metrics']['overall_fitness']:.3f}")
        print("Top Strengths:")
        for strength in analysis.fitness_profile['strengths'][:3]:
            score = analysis.fitness_profile['dimensional_scores'][strength]['score']
            print(f"  {strength}: {score:.3f}")
    
    if analysis.taxonomic_classification:
        print(f"\nTaxonomic Classification: {analysis.taxonomic_classification.get_binomial_nomenclature()}")
        print(f"Purity Score: {analysis.taxonomic_classification.purity_score:.3f}")
    
    if analysis.genetic_signature:
        print("\nTop Genetic Markers:")
        sorted_genes = sorted(analysis.genetic_signature.items(), key=lambda x: x[1], reverse=True)
        for gene, strength in sorted_genes[:5]:
            print(f"  {gene}: {strength:.3f}")
    
    # Create genome from analysis
    genome = analyzer.create_genome_from_analysis(analysis)
    print(f"\nGenome Created: {genome.genome_id}")
    print(f"Generation: {genome.generation}")
    
    # Test phenotype expression of created genome
    expressed_phenotype = genome.express_phenotype()
    print("\nExpressed Phenotype (top traits):")
    sorted_traits = sorted(expressed_phenotype.items(), key=lambda x: x[1], reverse=True)
    for trait, value in sorted_traits[:5]:
        print(f"  {trait}: {value:.3f}")