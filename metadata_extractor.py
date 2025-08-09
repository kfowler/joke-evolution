"""
Metadata Extractor - Context and Reaction Analysis
Advanced system for extracting metadata, context, and audience reactions from jokes.
"""

import re
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from textblob import TextBlob
import requests
from collections import Counter
import logging

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class JokeMetadata:
    """Comprehensive metadata for a joke."""
    # Reaction metrics
    engagement_score: float = 0.0
    virality_potential: float = 0.0
    audience_sentiment: str = "neutral"
    reaction_intensity: float = 0.0
    
    # Content analysis
    readability_score: float = 0.0
    offensiveness_score: float = 0.0
    originality_score: float = 0.0
    shareability_score: float = 0.0
    
    # Context markers
    cultural_references: List[str] = None
    temporal_references: List[str] = None
    demographic_markers: List[str] = None
    topic_categories: List[str] = None
    
    # Performance indicators
    platform_performance: Dict[str, float] = None
    audience_segments: List[str] = None
    optimal_timing: str = ""
    
    def __post_init__(self):
        if self.cultural_references is None:
            self.cultural_references = []
        if self.temporal_references is None:
            self.temporal_references = []
        if self.demographic_markers is None:
            self.demographic_markers = []
        if self.topic_categories is None:
            self.topic_categories = []
        if self.platform_performance is None:
            self.platform_performance = {}
        if self.audience_segments is None:
            self.audience_segments = []

class MetadataExtractor:
    """Advanced metadata extraction and analysis system."""
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        
        # Cultural reference patterns
        self.cultural_patterns = {
            'celebrities': [
                r'\b(kardashian|bieber|taylor swift|elon musk|trump|biden|oprah)\b',
                r'\b(einstein|shakespeare|da vinci|mozart|picasso)\b'
            ],
            'brands': [
                r'\b(apple|google|microsoft|amazon|facebook|tesla|disney)\b',
                r'\b(coca cola|pepsi|mcdonalds|starbucks|walmart)\b'
            ],
            'movies_tv': [
                r'\b(star wars|marvel|game of thrones|friends|the office)\b',
                r'\b(netflix|hollywood|oscar|emmy)\b'
            ],
            'technology': [
                r'\b(iphone|android|wifi|internet|social media|smartphone)\b',
                r'\b(ai|artificial intelligence|robot|computer|laptop)\b'
            ],
            'sports': [
                r'\b(nfl|nba|mlb|fifa|olympics|superbowl)\b',
                r'\b(football|basketball|baseball|soccer|golf|tennis)\b'
            ]
        }
        
        # Temporal reference patterns
        self.temporal_patterns = {
            'current_events': [
                r'\b(covid|pandemic|coronavirus|vaccine|quarantine)\b',
                r'\b(brexit|election|climate change|cryptocurrency|bitcoin)\b'
            ],
            'decades': [
                r'\b(90s|2000s|millennium|y2k|dial-up|blockbuster)\b',
                r'\b(80s|disco|walkman|vhs|arcade)\b'
            ],
            'seasonal': [
                r'\b(christmas|thanksgiving|halloween|valentine|easter)\b',
                r'\b(summer|winter|spring|fall|holiday|vacation)\b'
            ],
            'generational': [
                r'\b(boomer|gen x|millennial|gen z|zoomer)\b',
                r'\b(back in my day|when i was young|kids these days)\b'
            ]
        }
        
        # Demographic markers
        self.demographic_patterns = {
            'age_groups': [
                r'\b(teenager|young adult|middle aged|elderly|senior)\b',
                r'\b(kid|child|adult|parent|grandparent)\b'
            ],
            'professions': [
                r'\b(doctor|lawyer|teacher|engineer|programmer|manager)\b',
                r'\b(waiter|cashier|mechanic|plumber|electrician|carpenter)\b'
            ],
            'family_roles': [
                r'\b(mom|dad|parent|husband|wife|son|daughter|sibling)\b',
                r'\b(mother|father|married|single|divorced|dating)\b'
            ],
            'lifestyle': [
                r'\b(vegan|vegetarian|fitness|gym|diet|organic)\b',
                r'\b(urban|suburban|rural|city|country)\b'
            ]
        }
        
        # Topic categories
        self.topic_patterns = {
            'technology': [r'\b(computer|phone|app|software|internet|wifi)\b'],
            'relationships': [r'\b(dating|marriage|love|breakup|romance|couple)\b'],
            'work': [r'\b(job|work|boss|office|meeting|career|salary)\b'],
            'food': [r'\b(pizza|burger|coffee|restaurant|cooking|recipe)\b'],
            'travel': [r'\b(vacation|trip|flight|hotel|tourist|passport)\b'],
            'health': [r'\b(doctor|hospital|medicine|sick|diet|exercise)\b'],
            'animals': [r'\b(dog|cat|pet|zoo|animal|bird|fish)\b'],
            'education': [r'\b(school|college|university|student|teacher|homework)\b'],
            'money': [r'\b(bank|money|rich|poor|expensive|cheap|credit card)\b'],
            'weather': [r'\b(rain|snow|sun|hot|cold|weather|storm)\b']
        }
        
        # Offensive content patterns (for content moderation)
        self.offensive_patterns = [
            r'\b(hate|racist|sexist|homophobic)\b',
            r'\b(violence|kill|murder|death)\b',
            r'\b(drugs|alcohol|drunk|high)\b'
        ]
        
        # Platform-specific performance indicators
        self.platform_indicators = {
            'reddit': ['upvote', 'downvote', 'karma', 'gold', 'award'],
            'twitter': ['retweet', 'like', 'reply', 'mention', 'trending'],
            'facebook': ['share', 'comment', 'reaction', 'emoji'],
            'instagram': ['story', 'reel', 'hashtag', 'influencer'],
            'tiktok': ['viral', 'trend', 'challenge', 'duet', 'sound']
        }
    
    def extract_metadata(self, joke_text: str, source_data: Dict[str, Any] = None) -> JokeMetadata:
        """Extract comprehensive metadata from joke text and source data."""
        metadata = JokeMetadata()
        
        if source_data is None:
            source_data = {}
        
        # Analyze reaction metrics
        metadata.engagement_score = self._calculate_engagement_score(source_data)
        metadata.virality_potential = self._assess_virality_potential(joke_text, source_data)
        metadata.audience_sentiment = self._analyze_audience_sentiment(source_data)
        metadata.reaction_intensity = self._calculate_reaction_intensity(source_data)
        
        # Content analysis
        metadata.readability_score = self._calculate_readability(joke_text)
        metadata.offensiveness_score = self._assess_offensiveness(joke_text)
        metadata.originality_score = self._assess_originality(joke_text)
        metadata.shareability_score = self._calculate_shareability(joke_text, source_data)
        
        # Context extraction
        metadata.cultural_references = self._extract_cultural_references(joke_text)
        metadata.temporal_references = self._extract_temporal_references(joke_text)
        metadata.demographic_markers = self._extract_demographic_markers(joke_text)
        metadata.topic_categories = self._categorize_topics(joke_text)
        
        # Performance analysis
        metadata.platform_performance = self._analyze_platform_performance(source_data)
        metadata.audience_segments = self._identify_audience_segments(joke_text, source_data)
        metadata.optimal_timing = self._determine_optimal_timing(source_data)
        
        return metadata
    
    def _calculate_engagement_score(self, source_data: Dict[str, Any]) -> float:
        """Calculate engagement score based on reactions and interactions."""
        score = 0.0
        
        # Reddit metrics
        upvotes = source_data.get('upvotes', 0)
        downvotes = source_data.get('downvotes', 0)
        comments = source_data.get('comments_count', 0)
        
        if upvotes + downvotes > 0:
            upvote_ratio = upvotes / (upvotes + downvotes)
            score += upvote_ratio * 0.4
        
        # Normalize comments (assume 10 comments = high engagement)
        comment_score = min(comments / 10, 1.0) * 0.3
        score += comment_score
        
        # Twitter metrics
        likes = source_data.get('likes', 0)
        retweets = source_data.get('retweets', 0)
        replies = source_data.get('replies', 0)
        
        # Normalize based on typical viral content
        if likes > 0:
            like_score = min(likes / 1000, 1.0) * 0.3
            score += like_score
        
        if retweets > 0:
            retweet_score = min(retweets / 100, 1.0) * 0.4
            score += retweet_score
        
        return min(score, 1.0)
    
    def _assess_virality_potential(self, joke_text: str, source_data: Dict[str, Any]) -> float:
        """Assess the potential for a joke to go viral."""
        score = 0.0
        
        # Length factor (shorter jokes spread faster)
        length = len(joke_text)
        if length < 100:
            score += 0.2
        elif length < 200:
            score += 0.1
        
        # Question-answer format is more shareable
        if '?' in joke_text and joke_text.count('?') == 1:
            score += 0.15
        
        # Pop culture references increase virality
        cultural_refs = self._extract_cultural_references(joke_text)
        if cultural_refs:
            score += min(len(cultural_refs) * 0.1, 0.2)
        
        # Current/trending topics boost virality
        temporal_refs = self._extract_temporal_references(joke_text)
        current_events = [ref for ref in temporal_refs if 'current_events' in str(ref)]
        if current_events:
            score += 0.2
        
        # High engagement indicates viral potential
        engagement = self._calculate_engagement_score(source_data)
        score += engagement * 0.3
        
        # Platform-specific factors
        source = source_data.get('source', '').lower()
        if 'twitter' in source:
            score += 0.1  # Twitter has higher viral potential
        elif 'tiktok' in source:
            score += 0.15  # TikTok has highest viral potential
        
        return min(score, 1.0)
    
    def _analyze_audience_sentiment(self, source_data: Dict[str, Any]) -> str:
        """Analyze overall audience sentiment from reactions."""
        upvotes = source_data.get('upvotes', 0)
        downvotes = source_data.get('downvotes', 0)
        likes = source_data.get('likes', 0)
        
        total_positive = upvotes + likes
        total_negative = downvotes
        
        if total_positive + total_negative == 0:
            return "neutral"
        
        positive_ratio = total_positive / (total_positive + total_negative)
        
        if positive_ratio > 0.8:
            return "very_positive"
        elif positive_ratio > 0.6:
            return "positive"
        elif positive_ratio > 0.4:
            return "neutral"
        elif positive_ratio > 0.2:
            return "negative"
        else:
            return "very_negative"
    
    def _calculate_reaction_intensity(self, source_data: Dict[str, Any]) -> float:
        """Calculate intensity of audience reactions."""
        # Base metrics
        upvotes = source_data.get('upvotes', 0)
        comments = source_data.get('comments_count', 0)
        shares = source_data.get('retweets', 0) + source_data.get('shares', 0)
        
        # Awards and special reactions indicate high intensity
        awards = source_data.get('awards', 0)
        
        # Calculate intensity score
        intensity = 0.0
        
        # Comment ratio (high comments to upvotes indicates strong reactions)
        if upvotes > 0:
            comment_ratio = comments / upvotes
            intensity += min(comment_ratio, 1.0) * 0.4
        
        # Share factor
        if upvotes > 0:
            share_ratio = shares / max(upvotes, 1)
            intensity += min(share_ratio * 2, 1.0) * 0.3
        
        # Awards factor
        intensity += min(awards * 0.1, 0.3)
        
        return min(intensity, 1.0)
    
    def _calculate_readability(self, text: str) -> float:
        """Calculate readability score (Flesch Reading Ease approximation)."""
        sentences = text.count('.') + text.count('!') + text.count('?')
        words = len(text.split())
        syllables = sum([self._count_syllables(word) for word in text.split()])
        
        if sentences == 0 or words == 0:
            return 0.5
        
        # Simplified Flesch Reading Ease
        avg_sentence_length = words / sentences
        avg_syllables_per_word = syllables / words
        
        score = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables_per_word)
        
        # Normalize to 0-1 scale
        return max(0, min(score / 100, 1.0))
    
    def _count_syllables(self, word: str) -> int:
        """Estimate syllable count in a word."""
        word = word.lower().strip(".,!?;:")
        if not word:
            return 0
        
        vowels = "aeiouy"
        syllables = 0
        prev_was_vowel = False
        
        for char in word:
            is_vowel = char in vowels
            if is_vowel and not prev_was_vowel:
                syllables += 1
            prev_was_vowel = is_vowel
        
        # Handle silent 'e'
        if word.endswith('e') and syllables > 1:
            syllables -= 1
        
        return max(1, syllables)
    
    def _assess_offensiveness(self, text: str) -> float:
        """Assess potential offensiveness of content."""
        text_lower = text.lower()
        offensive_count = 0
        
        for pattern in self.offensive_patterns:
            matches = len(re.findall(pattern, text_lower))
            offensive_count += matches
        
        # Normalize based on text length
        words = len(text.split())
        if words == 0:
            return 0.0
        
        offensive_ratio = offensive_count / words
        return min(offensive_ratio * 10, 1.0)  # Scale to 0-1
    
    def _assess_originality(self, text: str) -> float:
        """Assess originality of the joke (placeholder - would need large joke database)."""
        # This is a simplified version - in production, you'd compare against a database
        # For now, we'll use text complexity and uniqueness indicators
        
        words = text.split()
        unique_words = set(word.lower() for word in words)
        word_variety = len(unique_words) / len(words) if words else 0
        
        # Longer, more varied jokes tend to be more original
        length_factor = min(len(text) / 200, 1.0) * 0.3
        variety_factor = word_variety * 0.4
        
        # Check for common joke formats (less original)
        common_starts = ['why did', 'what do you call', 'how many', 'a man walks into']
        format_penalty = 0.0
        for start in common_starts:
            if text.lower().startswith(start):
                format_penalty = 0.3
                break
        
        originality = length_factor + variety_factor - format_penalty
        return max(0, min(originality, 1.0))
    
    def _calculate_shareability(self, text: str, source_data: Dict[str, Any]) -> float:
        """Calculate how shareable the joke is."""
        score = 0.0
        
        # Length factor (medium length is most shareable)
        length = len(text)
        if 50 <= length <= 200:
            score += 0.3
        elif 200 < length <= 300:
            score += 0.2
        elif length < 50:
            score += 0.1
        
        # Format factors
        if '?' in text and text.count('?') == 1:
            score += 0.2  # Q&A format is shareable
        
        # Cultural relevance
        cultural_refs = len(self._extract_cultural_references(text))
        score += min(cultural_refs * 0.1, 0.2)
        
        # Clean content is more shareable
        offensiveness = self._assess_offensiveness(text)
        score += (1 - offensiveness) * 0.3
        
        return min(score, 1.0)
    
    def _extract_cultural_references(self, text: str) -> List[str]:
        """Extract cultural references from joke text."""
        references = []
        text_lower = text.lower()
        
        for category, patterns in self.cultural_patterns.items():
            for pattern in patterns:
                matches = re.findall(pattern, text_lower)
                for match in matches:
                    references.append(f"{category}:{match}")
        
        return list(set(references))
    
    def _extract_temporal_references(self, text: str) -> List[str]:
        """Extract temporal references from joke text."""
        references = []
        text_lower = text.lower()
        
        for category, patterns in self.temporal_patterns.items():
            for pattern in patterns:
                matches = re.findall(pattern, text_lower)
                for match in matches:
                    references.append(f"{category}:{match}")
        
        return list(set(references))
    
    def _extract_demographic_markers(self, text: str) -> List[str]:
        """Extract demographic markers from joke text."""
        markers = []
        text_lower = text.lower()
        
        for category, patterns in self.demographic_patterns.items():
            for pattern in patterns:
                matches = re.findall(pattern, text_lower)
                for match in matches:
                    markers.append(f"{category}:{match}")
        
        return list(set(markers))
    
    def _categorize_topics(self, text: str) -> List[str]:
        """Categorize joke topics."""
        categories = []
        text_lower = text.lower()
        
        for category, patterns in self.topic_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    categories.append(category)
                    break  # One match per category is enough
        
        return categories
    
    def _analyze_platform_performance(self, source_data: Dict[str, Any]) -> Dict[str, float]:
        """Analyze performance across different platforms."""
        performance = {}
        source = source_data.get('source', '').lower()
        
        if 'reddit' in source:
            upvotes = source_data.get('upvotes', 0)
            comments = source_data.get('comments_count', 0)
            performance['reddit'] = min((upvotes + comments * 2) / 100, 1.0)
        
        elif 'twitter' in source:
            likes = source_data.get('likes', 0)
            retweets = source_data.get('retweets', 0)
            performance['twitter'] = min((likes + retweets * 3) / 500, 1.0)
        
        elif 'facebook' in source:
            reactions = source_data.get('reactions', 0)
            shares = source_data.get('shares', 0)
            performance['facebook'] = min((reactions + shares * 2) / 200, 1.0)
        
        return performance
    
    def _identify_audience_segments(self, text: str, source_data: Dict[str, Any]) -> List[str]:
        """Identify target audience segments."""
        segments = []
        
        # Demographic-based segments
        demographics = self._extract_demographic_markers(text)
        for demo in demographics:
            if 'age_groups' in demo:
                segments.append(demo.split(':')[1])
        
        # Topic-based segments
        topics = self._categorize_topics(text)
        for topic in topics:
            segments.append(f"{topic}_enthusiasts")
        
        # Platform-based segments
        source = source_data.get('source', '').lower()
        if 'reddit' in source:
            segments.append('reddit_users')
        elif 'twitter' in source:
            segments.append('twitter_users')
        
        return list(set(segments))
    
    def _determine_optimal_timing(self, source_data: Dict[str, Any]) -> str:
        """Determine optimal timing for joke sharing."""
        created_at = source_data.get('created_at')
        
        if isinstance(created_at, datetime):
            hour = created_at.hour
            day_of_week = created_at.weekday()
            
            # Peak social media hours
            if 12 <= hour <= 14:
                return "lunch_break"
            elif 17 <= hour <= 19:
                return "evening_commute"
            elif 20 <= hour <= 22:
                return "prime_time"
            elif day_of_week >= 5:  # Weekend
                return "weekend"
            else:
                return "weekday"
        
        return "unknown"
    
    def batch_extract_metadata(self, joke_data_list: List[Dict[str, Any]]) -> List[JokeMetadata]:
        """Extract metadata for multiple jokes efficiently."""
        results = []
        
        for joke_data in joke_data_list:
            try:
                text = joke_data.get('text', '')
                metadata = self.extract_metadata(text, joke_data)
                results.append(metadata)
            except Exception as e:
                logger.error(f"Error extracting metadata: {e}")
                results.append(JokeMetadata())
        
        return results

# Example usage and testing
if __name__ == "__main__":
    extractor = MetadataExtractor()
    
    # Test joke with metadata
    joke_text = "Why don't scientists trust atoms? Because they make up everything!"
    source_data = {
        'upvotes': 1500,
        'downvotes': 25,
        'comments_count': 89,
        'source': 'reddit_r_jokes',
        'created_at': datetime.now()
    }
    
    metadata = extractor.extract_metadata(joke_text, source_data)
    
    print(f"Joke: {joke_text}")
    print(f"Engagement Score: {metadata.engagement_score:.3f}")
    print(f"Virality Potential: {metadata.virality_potential:.3f}")
    print(f"Audience Sentiment: {metadata.audience_sentiment}")
    print(f"Topic Categories: {metadata.topic_categories}")
    print(f"Cultural References: {metadata.cultural_references}")
    print(f"Readability Score: {metadata.readability_score:.3f}")
    print(f"Shareability Score: {metadata.shareability_score:.3f}")
    print(f"Audience Segments: {metadata.audience_segments}")