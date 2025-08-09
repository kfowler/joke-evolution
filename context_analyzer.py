"""
Context Analyzer - Advanced Cultural and Temporal Marker Extraction
Sophisticated system for identifying cultural context, temporal markers, and societal references in jokes.
"""

import re
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field
import spacy
import requests
from collections import defaultdict, Counter
import nltk
from nltk.chunk import ne_chunk
from nltk.tag import pos_tag
from nltk.tokenize import word_tokenize
import logging

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')

try:
    nltk.data.find('chunkers/maxent_ne_chunker')
except LookupError:
    nltk.download('maxent_ne_chunker')

try:
    nltk.data.find('corpora/words')
except LookupError:
    nltk.download('words')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ContextualMarker:
    """Represents a contextual marker with metadata."""
    text: str
    category: str
    subcategory: str
    confidence: float
    temporal_relevance: str  # 'timeless', 'dated', 'current', 'emerging'
    cultural_scope: str  # 'global', 'western', 'american', 'regional', 'niche'
    generation_appeal: List[str] = field(default_factory=list)  # Gen Z, Millennial, Gen X, Boomer
    context_clues: List[str] = field(default_factory=list)

@dataclass
class TemporalContext:
    """Represents temporal context of a joke."""
    creation_era: str = ""
    reference_period: str = ""
    cultural_moment: str = ""
    technology_level: str = ""
    social_context: str = ""
    relevance_decay: float = 0.0  # How quickly the joke becomes dated (0-1)
    longevity_score: float = 0.0  # How long the joke stays funny (0-1)

@dataclass
class CulturalContext:
    """Represents cultural context of a joke."""
    primary_culture: str = ""
    cultural_specificity: float = 0.0  # How culture-specific the joke is (0-1)
    cross_cultural_appeal: float = 0.0  # How well it translates across cultures (0-1)
    social_groups: List[str] = field(default_factory=list)
    cultural_knowledge_required: List[str] = field(default_factory=list)
    stereotypes_present: List[str] = field(default_factory=list)
    inclusivity_score: float = 0.0  # How inclusive the humor is (0-1)

class ContextAnalyzer:
    """Advanced context analysis system for cultural and temporal markers."""
    
    def __init__(self):
        # Load spaCy model for NLP
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found. Install with: python -m spacy download en_core_web_sm")
            self.nlp = None
        
        # Cultural knowledge bases
        self.cultural_entities = self._load_cultural_entities()
        self.temporal_markers = self._load_temporal_markers()
        self.generational_markers = self._load_generational_markers()
        self.technology_timeline = self._load_technology_timeline()
        self.pop_culture_timeline = self._load_pop_culture_timeline()
        
        # Cultural specificity patterns
        self.cultural_patterns = {
            'american_specific': [
                r'\b(american|usa|america|states|yankee)\b',
                r'\b(dollar|cents|mall|walmart|target|costco)\b',
                r'\b(nfl|nba|mlb|superbowl|march madness)\b',
                r'\b(thanksgiving|fourth of july|memorial day)\b',
                r'\b(democrat|republican|congress|senate|president)\b'
            ],
            'western_culture': [
                r'\b(christmas|easter|valentine|halloween)\b',
                r'\b(mcdonalds|coca cola|disney|hollywood)\b',
                r'\b(english|french|german|spanish|italian)\b',
                r'\b(europe|european|brexit|euro)\b'
            ],
            'global_references': [
                r'\b(internet|google|facebook|youtube|netflix)\b',
                r'\b(covid|pandemic|climate change|global warming)\b',
                r'\b(olympics|fifa|world cup|united nations)\b',
                r'\b(smartphone|computer|wifi|email)\b'
            ],
            'niche_communities': [
                r'\b(reddit|twitter|instagram|tiktok|discord)\b',
                r'\b(gamer|streamer|youtuber|influencer)\b',
                r'\b(programmer|developer|coding|debugging)\b',
                r'\b(anime|manga|cosplay|convention)\b'
            ]
        }
        
        # Temporal relevance patterns
        self.temporal_relevance_patterns = {
            'highly_dated': [
                r'\b(blockbuster|video store|payphone|pager|fax)\b',
                r'\b(dial-up|floppy disk|vhs|cassette|walkman)\b',
                r'\b(y2k|millennium bug|mp3|limewire|myspace)\b'
            ],
            'moderately_dated': [
                r'\b(dvd|cd|ipod|facebook|blackberry)\b',
                r'\b(wii|xbox 360|ps3|angry birds|farmville)\b',
                r'\b(2008 recession|obama|bush|clinton)\b'
            ],
            'current': [
                r'\b(covid|pandemic|zoom|tiktok|tesla)\b',
                r'\b(bitcoin|cryptocurrency|nft|metaverse)\b',
                r'\b(streaming|netflix|spotify|uber|lyft)\b',
                r'\b(iphone|android|alexa|siri|google assistant)\b'
            ],
            'emerging': [
                r'\b(ai|artificial intelligence|chatgpt|machine learning)\b',
                r'\b(vr|virtual reality|ar|augmented reality)\b',
                r'\b(blockchain|web3|dao|defi)\b',
                r'\b(climate change|sustainability|electric vehicle)\b'
            ]
        }
        
        # Generation-specific markers
        self.generation_patterns = {
            'gen_z': [
                r'\b(tiktok|snapchat|discord|among us|minecraft)\b',
                r'\b(simp|stan|cap|no cap|periodt|salty)\b',
                r'\b(vibe check|ok boomer|say less|it hits different)\b',
                r'\b(genz|zoomer|digital native)\b'
            ],
            'millennial': [
                r'\b(facebook|instagram|netflix|uber|spotify)\b',
                r'\b(adulting|basic|ghosting|netflix and chill)\b',
                r'\b(avocado toast|student loans|gig economy)\b',
                r'\b(friends|the office|harry potter|pokemon)\b'
            ],
            'gen_x': [
                r'\b(mtv|cd|email|internet|google|yahoo)\b',
                r'\b(grunge|alternative|indie|slacker)\b',
                r'\b(whatever|as if|talk to the hand)\b',
                r'\b(friends|seinfeld|x-files|simpsons)\b'
            ],
            'boomer': [
                r'\b(television|newspaper|landline|retirement)\b',
                r'\b(vietnam|cold war|moon landing|woodstock)\b',
                r'\b(back in my day|when i was young|kids these days)\b',
                r'\b(social security|pension|401k|medicare)\b'
            ]
        }
    
    def analyze_context(self, joke_text: str, metadata: Dict[str, Any] = None) -> Tuple[TemporalContext, CulturalContext, List[ContextualMarker]]:
        """Perform comprehensive context analysis of a joke."""
        if metadata is None:
            metadata = {}
        
        # Extract contextual markers
        markers = self._extract_contextual_markers(joke_text)
        
        # Analyze temporal context
        temporal_context = self._analyze_temporal_context(joke_text, markers, metadata)
        
        # Analyze cultural context
        cultural_context = self._analyze_cultural_context(joke_text, markers, metadata)
        
        return temporal_context, cultural_context, markers
    
    def _extract_contextual_markers(self, text: str) -> List[ContextualMarker]:
        """Extract all contextual markers from the text."""
        markers = []
        text_lower = text.lower()
        
        # Extract named entities using spaCy
        if self.nlp:
            doc = self.nlp(text)
            for ent in doc.ents:
                marker = self._classify_entity_marker(ent)
                if marker:
                    markers.append(marker)
        
        # Extract pattern-based markers
        markers.extend(self._extract_cultural_pattern_markers(text_lower))
        markers.extend(self._extract_temporal_pattern_markers(text_lower))
        markers.extend(self._extract_generational_markers(text_lower))
        
        # Extract technology markers
        markers.extend(self._extract_technology_markers(text_lower))
        
        # Extract pop culture markers
        markers.extend(self._extract_pop_culture_markers(text_lower))
        
        return self._deduplicate_markers(markers)
    
    def _classify_entity_marker(self, entity) -> Optional[ContextualMarker]:
        """Classify a named entity as a contextual marker."""
        entity_text = entity.text.lower()
        entity_label = entity.label_
        
        # Person entities (celebrities, politicians, etc.)
        if entity_label == "PERSON":
            if entity_text in self.cultural_entities.get('celebrities', []):
                return ContextualMarker(
                    text=entity_text,
                    category='cultural',
                    subcategory='celebrity',
                    confidence=0.9,
                    temporal_relevance='current',
                    cultural_scope='global'
                )
        
        # Organization entities (companies, brands, etc.)
        elif entity_label == "ORG":
            if entity_text in self.cultural_entities.get('brands', []):
                return ContextualMarker(
                    text=entity_text,
                    category='cultural',
                    subcategory='brand',
                    confidence=0.8,
                    temporal_relevance='current',
                    cultural_scope='global'
                )
        
        # Geographic entities
        elif entity_label in ["GPE", "LOC"]:
            cultural_scope = self._determine_geographic_scope(entity_text)
            return ContextualMarker(
                text=entity_text,
                category='cultural',
                subcategory='geographic',
                confidence=0.7,
                temporal_relevance='timeless',
                cultural_scope=cultural_scope
            )
        
        return None
    
    def _extract_cultural_pattern_markers(self, text: str) -> List[ContextualMarker]:
        """Extract cultural pattern markers."""
        markers = []
        
        for scope, patterns in self.cultural_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text)
                for match in matches:
                    marker = ContextualMarker(
                        text=match.group(),
                        category='cultural',
                        subcategory=scope,
                        confidence=0.8,
                        temporal_relevance='current',
                        cultural_scope=scope.replace('_specific', '').replace('_culture', '')
                    )
                    markers.append(marker)
        
        return markers
    
    def _extract_temporal_pattern_markers(self, text: str) -> List[ContextualMarker]:
        """Extract temporal pattern markers."""
        markers = []
        
        for relevance, patterns in self.temporal_relevance_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text)
                for match in matches:
                    marker = ContextualMarker(
                        text=match.group(),
                        category='temporal',
                        subcategory=relevance,
                        confidence=0.9,
                        temporal_relevance=relevance,
                        cultural_scope='global'
                    )
                    markers.append(marker)
        
        return markers
    
    def _extract_generational_markers(self, text: str) -> List[ContextualMarker]:
        """Extract generation-specific markers."""
        markers = []
        
        for generation, patterns in self.generation_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text)
                for match in matches:
                    marker = ContextualMarker(
                        text=match.group(),
                        category='generational',
                        subcategory=generation,
                        confidence=0.8,
                        temporal_relevance='current',
                        cultural_scope='western',
                        generation_appeal=[generation]
                    )
                    markers.append(marker)
        
        return markers
    
    def _extract_technology_markers(self, text: str) -> List[ContextualMarker]:
        """Extract technology-related markers with temporal context."""
        markers = []
        
        for tech, timeline_info in self.technology_timeline.items():
            if tech in text:
                temporal_relevance = self._determine_tech_temporal_relevance(timeline_info)
                marker = ContextualMarker(
                    text=tech,
                    category='technology',
                    subcategory='device' if 'device' in timeline_info else 'software',
                    confidence=0.9,
                    temporal_relevance=temporal_relevance,
                    cultural_scope='global',
                    context_clues=[f"era_{timeline_info.get('era', 'unknown')}"]
                )
                markers.append(marker)
        
        return markers
    
    def _extract_pop_culture_markers(self, text: str) -> List[ContextualMarker]:
        """Extract pop culture markers with temporal and cultural context."""
        markers = []
        
        for item, info in self.pop_culture_timeline.items():
            if item in text:
                marker = ContextualMarker(
                    text=item,
                    category='pop_culture',
                    subcategory=info.get('type', 'general'),
                    confidence=0.8,
                    temporal_relevance=info.get('relevance', 'dated'),
                    cultural_scope=info.get('scope', 'western'),
                    generation_appeal=info.get('generations', []),
                    context_clues=[f"peak_{info.get('peak_year', 'unknown')}"]
                )
                markers.append(marker)
        
        return markers
    
    def _analyze_temporal_context(self, text: str, markers: List[ContextualMarker], metadata: Dict[str, Any]) -> TemporalContext:
        """Analyze the temporal context of the joke."""
        context = TemporalContext()
        
        # Determine creation era based on markers
        era_scores = defaultdict(float)
        for marker in markers:
            if marker.category == 'temporal':
                era_scores[marker.subcategory] += marker.confidence
        
        if era_scores:
            context.creation_era = max(era_scores, key=era_scores.get)
        
        # Analyze technology level
        tech_markers = [m for m in markers if m.category == 'technology']
        if tech_markers:
            latest_tech = max(tech_markers, key=lambda m: self._get_tech_era_score(m.text))
            context.technology_level = latest_tech.temporal_relevance
        
        # Calculate relevance decay
        dated_markers = [m for m in markers if m.temporal_relevance == 'highly_dated']
        current_markers = [m for m in markers if m.temporal_relevance == 'current']
        
        if dated_markers and not current_markers:
            context.relevance_decay = 0.8  # High decay
        elif dated_markers and current_markers:
            context.relevance_decay = 0.5  # Medium decay
        else:
            context.relevance_decay = 0.2  # Low decay
        
        # Calculate longevity score (inverse of specificity)
        temporal_specificity = len([m for m in markers if m.temporal_relevance in ['highly_dated', 'current']]) / max(len(markers), 1)
        context.longevity_score = 1.0 - temporal_specificity
        
        # Determine cultural moment
        pop_culture_markers = [m for m in markers if m.category == 'pop_culture']
        if pop_culture_markers:
            # Find the most prominent cultural moment
            moment_counter = Counter([clue for m in pop_culture_markers for clue in m.context_clues])
            if moment_counter:
                context.cultural_moment = moment_counter.most_common(1)[0][0]
        
        return context
    
    def _analyze_cultural_context(self, text: str, markers: List[ContextualMarker], metadata: Dict[str, Any]) -> CulturalContext:
        """Analyze the cultural context of the joke."""
        context = CulturalContext()
        
        # Determine primary culture
        cultural_markers = [m for m in markers if m.category == 'cultural']
        if cultural_markers:
            scope_counter = Counter([m.cultural_scope for m in cultural_markers])
            context.primary_culture = scope_counter.most_common(1)[0][0]
        
        # Calculate cultural specificity
        specific_markers = [m for m in markers if m.cultural_scope in ['american', 'regional', 'niche']]
        context.cultural_specificity = len(specific_markers) / max(len(markers), 1)
        
        # Calculate cross-cultural appeal (inverse of specificity)
        global_markers = [m for m in markers if m.cultural_scope == 'global']
        context.cross_cultural_appeal = len(global_markers) / max(len(markers), 1)
        
        # Identify social groups
        generational_markers = [m for m in markers if m.category == 'generational']
        context.social_groups = list(set([m.subcategory for m in generational_markers]))
        
        # Identify required cultural knowledge
        cultural_knowledge = []
        for marker in cultural_markers:
            if marker.subcategory in ['celebrity', 'brand', 'event']:
                cultural_knowledge.append(f"{marker.subcategory}:{marker.text}")
        context.cultural_knowledge_required = cultural_knowledge
        
        # Analyze inclusivity (simplified - would need more sophisticated analysis)
        exclusive_patterns = [r'\b(us|we)\s+vs\s+(them|they)\b', r'\bonly\s+\w+\s+understand\b']
        exclusive_count = sum(len(re.findall(pattern, text.lower())) for pattern in exclusive_patterns)
        context.inclusivity_score = max(0, 1.0 - (exclusive_count * 0.2))
        
        return context
    
    def _deduplicate_markers(self, markers: List[ContextualMarker]) -> List[ContextualMarker]:
        """Remove duplicate markers and merge similar ones."""
        seen = set()
        deduped = []
        
        for marker in markers:
            key = (marker.text, marker.category, marker.subcategory)
            if key not in seen:
                seen.add(key)
                deduped.append(marker)
        
        return deduped
    
    def _load_cultural_entities(self) -> Dict[str, List[str]]:
        """Load cultural entities database (simplified version)."""
        return {
            'celebrities': ['taylor swift', 'elon musk', 'donald trump', 'joe biden', 'oprah', 'kardashian'],
            'brands': ['apple', 'google', 'microsoft', 'amazon', 'facebook', 'netflix', 'disney'],
            'politicians': ['trump', 'biden', 'obama', 'clinton', 'sanders', 'pelosi'],
            'athletes': ['lebron', 'brady', 'messi', 'ronaldo', 'williams', 'jordan']
        }
    
    def _load_temporal_markers(self) -> Dict[str, Dict[str, Any]]:
        """Load temporal markers with context."""
        return {
            'covid': {'era': '2020s', 'type': 'event', 'duration': '2020-present'},
            'y2k': {'era': '2000s', 'type': 'event', 'duration': '1999-2000'},
            'brexit': {'era': '2010s', 'type': 'event', 'duration': '2016-2020'},
            'obama': {'era': '2010s', 'type': 'person', 'duration': '2008-2016'}
        }
    
    def _load_generational_markers(self) -> Dict[str, Dict[str, Any]]:
        """Load generational markers with context."""
        return {
            'tiktok': {'generation': 'gen_z', 'era': '2020s'},
            'facebook': {'generation': 'millennial', 'era': '2010s'},
            'email': {'generation': 'gen_x', 'era': '1990s'},
            'television': {'generation': 'boomer', 'era': '1950s'}
        }
    
    def _load_technology_timeline(self) -> Dict[str, Dict[str, Any]]:
        """Load technology timeline for temporal analysis."""
        return {
            'smartphone': {'era': '2010s', 'relevance': 'current'},
            'iphone': {'era': '2010s', 'relevance': 'current'},
            'flip phone': {'era': '2000s', 'relevance': 'dated'},
            'pager': {'era': '1990s', 'relevance': 'highly_dated'},
            'fax machine': {'era': '1980s', 'relevance': 'highly_dated'}
        }
    
    def _load_pop_culture_timeline(self) -> Dict[str, Dict[str, Any]]:
        """Load pop culture timeline for context analysis."""
        return {
            'friends': {'type': 'tv_show', 'peak_year': '1990s', 'relevance': 'dated', 'scope': 'global', 'generations': ['millennial', 'gen_x']},
            'game of thrones': {'type': 'tv_show', 'peak_year': '2010s', 'relevance': 'current', 'scope': 'global', 'generations': ['millennial', 'gen_z']},
            'tiktok': {'type': 'platform', 'peak_year': '2020s', 'relevance': 'current', 'scope': 'global', 'generations': ['gen_z']},
            'blockbuster': {'type': 'business', 'peak_year': '1990s', 'relevance': 'highly_dated', 'scope': 'western', 'generations': ['gen_x', 'boomer']}
        }
    
    def _determine_geographic_scope(self, location: str) -> str:
        """Determine the geographic scope of a location reference."""
        american_locations = ['america', 'usa', 'united states', 'texas', 'california', 'new york']
        if any(loc in location.lower() for loc in american_locations):
            return 'american'
        
        western_locations = ['europe', 'britain', 'france', 'germany', 'canada']
        if any(loc in location.lower() for loc in western_locations):
            return 'western'
        
        return 'regional'
    
    def _determine_tech_temporal_relevance(self, timeline_info: Dict[str, Any]) -> str:
        """Determine temporal relevance of technology."""
        era = timeline_info.get('era', '')
        if '2020s' in era:
            return 'emerging'
        elif '2010s' in era:
            return 'current'
        elif '2000s' in era:
            return 'moderately_dated'
        else:
            return 'highly_dated'
    
    def _get_tech_era_score(self, tech: str) -> int:
        """Get numeric era score for technology (higher = more recent)."""
        tech_info = self.technology_timeline.get(tech, {})
        era = tech_info.get('era', '1980s')
        
        era_scores = {'2020s': 5, '2010s': 4, '2000s': 3, '1990s': 2, '1980s': 1}
        return era_scores.get(era, 1)
    
    def analyze_context_evolution(self, jokes_with_timestamps: List[Tuple[str, datetime]]) -> Dict[str, Any]:
        """Analyze how cultural and temporal context evolves over time."""
        timeline_analysis = defaultdict(list)
        
        for joke_text, timestamp in jokes_with_timestamps:
            temporal_context, cultural_context, markers = self.analyze_context(joke_text)
            
            year = timestamp.year
            timeline_analysis[year].append({
                'temporal_context': temporal_context,
                'cultural_context': cultural_context,
                'marker_count': len(markers),
                'cultural_specificity': cultural_context.cultural_specificity,
                'relevance_decay': temporal_context.relevance_decay
            })
        
        # Calculate trends
        trends = {}
        years = sorted(timeline_analysis.keys())
        
        if len(years) > 1:
            # Cultural specificity trend
            specificity_by_year = [(year, sum(j['cultural_specificity'] for j in timeline_analysis[year]) / len(timeline_analysis[year])) for year in years]
            trends['cultural_specificity_trend'] = specificity_by_year
            
            # Relevance decay trend
            decay_by_year = [(year, sum(j['relevance_decay'] for j in timeline_analysis[year]) / len(timeline_analysis[year])) for year in years]
            trends['relevance_decay_trend'] = decay_by_year
        
        return {
            'timeline_data': dict(timeline_analysis),
            'trends': trends,
            'total_years_analyzed': len(years),
            'total_jokes_analyzed': sum(len(jokes) for jokes in timeline_analysis.values())
        }

# Example usage and testing
if __name__ == "__main__":
    analyzer = ContextAnalyzer()
    
    # Test jokes with different contexts
    test_jokes = [
        "Why don't scientists trust atoms? Because they make up everything!",
        "I told my wife she was drawing her eyebrows too high. She looked surprised.",
        "Why did the iPhone go to therapy? It had too many apps-iety issues!",
        "Back in my day, we had to walk uphill both ways to school, and we liked it!",
        "TikTok is just Vine for Gen Z kids who think they invented short videos."
    ]
    
    for joke in test_jokes:
        print(f"\nAnalyzing: {joke}")
        temporal_context, cultural_context, markers = analyzer.analyze_context(joke)
        
        print(f"Temporal Context:")
        print(f"  - Creation Era: {temporal_context.creation_era}")
        print(f"  - Technology Level: {temporal_context.technology_level}")
        print(f"  - Relevance Decay: {temporal_context.relevance_decay:.2f}")
        print(f"  - Longevity Score: {temporal_context.longevity_score:.2f}")
        
        print(f"Cultural Context:")
        print(f"  - Primary Culture: {cultural_context.primary_culture}")
        print(f"  - Cultural Specificity: {cultural_context.cultural_specificity:.2f}")
        print(f"  - Cross-Cultural Appeal: {cultural_context.cross_cultural_appeal:.2f}")
        print(f"  - Social Groups: {cultural_context.social_groups}")
        
        print(f"Key Markers:")
        for marker in markers[:3]:  # Show top 3 markers
            print(f"  - {marker.text} ({marker.category}/{marker.subcategory}) - {marker.temporal_relevance}")