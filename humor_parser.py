"""
Humor Parser - Advanced Joke Structure Analysis
Automatically parses jokes to identify setup, development, punchline, and structural elements.
"""

import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
import spacy
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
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

try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class JokeStructure:
    """Represents the parsed structure of a joke."""
    setup: str = ""
    development: str = ""
    punchline: str = ""
    humor_type: str = ""
    complexity_score: float = 0.0
    keywords: List[str] = None
    sentiment_scores: Dict[str, float] = None
    question_answer: bool = False
    has_callback: bool = False
    wordplay_elements: List[str] = None
    timing_markers: List[str] = None
    
    def __post_init__(self):
        if self.keywords is None:
            self.keywords = []
        if self.sentiment_scores is None:
            self.sentiment_scores = {}
        if self.wordplay_elements is None:
            self.wordplay_elements = []
        if self.timing_markers is None:
            self.timing_markers = []

class HumorParser:
    """Advanced humor parsing system for joke structure analysis."""
    
    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()
        self.stop_words = set(stopwords.words('english'))
        
        # Load spaCy model for advanced NLP
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found. Install with: python -m spacy download en_core_web_sm")
            self.nlp = None
        
        # Joke structure patterns
        self.setup_patterns = [
            r"^(Why|What|How|When|Where|Who)\s+.*\?",  # Question setup
            r"^(A|An|There|So)\s+.*",  # Story setup
            r"^\w+\s+(walks?|goes?|says?|asks?)\s+.*",  # Action setup
            r"^(I|My|You|Your)\s+.*"  # Personal setup
        ]
        
        self.punchline_indicators = [
            r"because\s+",
            r"but\s+",
            r"so\s+",
            r"then\s+",
            r"and\s+(he|she|it|they)\s+",
            r"!\s*$",  # Exclamation ending
            r"\.\.\.$"  # Ellipsis ending
        ]
        
        self.humor_types = {
            'pun': [r'\b\w+\s+\w+\b.*\b\w+\s+\w+\b', r'play on words', r'double meaning'],
            'one_liner': [r'^[^.!?]*[.!?]$'],
            'observational': [r'\bever notice\b', r'\bisn\'t it funny\b', r'\bwhy is it\b'],
            'self_deprecating': [r'\bi\'m so\b', r'\bi\'m such\b', r'\bmy\s+\w+\s+is\s+so\b'],
            'absurd': [r'\brandom\b', r'\bweird\b', r'\bstrange\b'],
            'callback': [r'\bthat reminds me\b', r'\blike i said\b', r'\bremember when\b']
        }
        
        self.timing_markers = [
            r'\bso\b', r'\bthen\b', r'\bsuddenly\b', r'\bfinally\b',
            r'\bmeanwhile\b', r'\blater\b', r'\bnext\b'
        ]
        
        self.wordplay_patterns = [
            r'\b(\w+)\s+.*\b\1\b',  # Word repetition
            r'\b\w*(\w{3,})\w*\s+.*\b\w*\1\w*\b',  # Similar sound patterns
            r'\b(\w+)\s+.*\b(\w+)\b.*\1.*\2\b'  # Cross patterns
        ]
    
    def parse_joke(self, text: str) -> JokeStructure:
        """Parse a joke and extract its structure."""
        text = text.strip()
        structure = JokeStructure()
        
        # Clean and normalize text
        cleaned_text = self._clean_text(text)
        sentences = sent_tokenize(cleaned_text)
        
        # Analyze overall structure
        structure.setup, structure.development, structure.punchline = self._identify_structure(sentences)
        structure.humor_type = self._classify_humor_type(cleaned_text)
        structure.complexity_score = self._calculate_complexity(cleaned_text, sentences)
        structure.keywords = self._extract_keywords(cleaned_text)
        structure.sentiment_scores = self._analyze_sentiment(cleaned_text)
        structure.question_answer = self._is_question_answer_format(sentences)
        structure.has_callback = self._detect_callback(cleaned_text)
        structure.wordplay_elements = self._detect_wordplay(cleaned_text)
        structure.timing_markers = self._extract_timing_markers(cleaned_text)
        
        return structure
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize joke text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Fix common punctuation issues
        text = re.sub(r'\s+([.!?])', r'\1', text)
        text = re.sub(r'([.!?])\s*([A-Z])', r'\1 \2', text)
        
        # Remove Reddit/social media artifacts
        text = re.sub(r'\[removed\]|\[deleted\]', '', text)
        text = re.sub(r'Edit:.*$', '', text, flags=re.IGNORECASE)
        text = re.sub(r'/s\b', '', text)  # Remove sarcasm markers
        
        return text.strip()
    
    def _identify_structure(self, sentences: List[str]) -> Tuple[str, str, str]:
        """Identify setup, development, and punchline in joke sentences."""
        if not sentences:
            return "", "", ""
        
        if len(sentences) == 1:
            # Single sentence joke - try to split on common markers
            sentence = sentences[0]
            for pattern in self.punchline_indicators:
                match = re.search(pattern, sentence, re.IGNORECASE)
                if match:
                    setup = sentence[:match.start()].strip()
                    punchline = sentence[match.start():].strip()
                    return setup, "", punchline
            
            # If no clear split, treat as one-liner
            return "", "", sentence
        
        elif len(sentences) == 2:
            # Two sentences - likely setup and punchline
            return sentences[0], "", sentences[1]
        
        else:
            # Multiple sentences - first is setup, last is punchline, middle is development
            setup = sentences[0]
            punchline = sentences[-1]
            development = " ".join(sentences[1:-1]) if len(sentences) > 2 else ""
            return setup, development, punchline
    
    def _classify_humor_type(self, text: str) -> str:
        """Classify the type of humor used in the joke."""
        text_lower = text.lower()
        
        # Check each humor type
        for humor_type, patterns in self.humor_types.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return humor_type
        
        # Additional classification logic
        if '?' in text and len(text.split('?')) == 2:
            return 'question_answer'
        
        if len(text.split()) <= 15:
            return 'one_liner'
        
        if re.search(r'\b(dad|father)\b', text_lower):
            return 'dad_joke'
        
        return 'general'
    
    def _calculate_complexity(self, text: str, sentences: List[str]) -> float:
        """Calculate joke complexity score (0-1)."""
        score = 0.0
        
        # Sentence count factor
        score += min(len(sentences) * 0.1, 0.3)
        
        # Word count factor
        word_count = len(word_tokenize(text))
        score += min(word_count * 0.01, 0.2)
        
        # Vocabulary complexity
        unique_words = set(word_tokenize(text.lower()))
        common_words = unique_words.intersection(self.stop_words)
        vocab_complexity = 1 - (len(common_words) / len(unique_words)) if unique_words else 0
        score += vocab_complexity * 0.2
        
        # Structural complexity
        if re.search(r'\b(because|but|however|although)\b', text, re.IGNORECASE):
            score += 0.1
        
        # Wordplay detection adds complexity
        if self._detect_wordplay(text):
            score += 0.2
        
        return min(score, 1.0)
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract key content words from the joke."""
        words = word_tokenize(text.lower())
        
        # Remove stop words and punctuation
        keywords = [word for word in words if word.isalnum() and word not in self.stop_words]
        
        # Use spaCy for better keyword extraction if available
        if self.nlp:
            doc = self.nlp(text)
            spacy_keywords = [token.lemma_.lower() for token in doc 
                            if not token.is_stop and not token.is_punct and token.pos_ in ['NOUN', 'VERB', 'ADJ']]
            keywords.extend(spacy_keywords)
        
        # Remove duplicates and return top keywords
        return list(set(keywords))[:10]
    
    def _analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Analyze sentiment of the joke."""
        scores = self.sia.polarity_scores(text)
        return {
            'positive': scores['pos'],
            'negative': scores['neg'],
            'neutral': scores['neu'],
            'compound': scores['compound']
        }
    
    def _is_question_answer_format(self, sentences: List[str]) -> bool:
        """Check if joke follows question-answer format."""
        if not sentences:
            return False
        
        first_sentence = sentences[0]
        return bool(re.match(r'^(Why|What|How|When|Where|Who).*\?', first_sentence, re.IGNORECASE))
    
    def _detect_callback(self, text: str) -> bool:
        """Detect if joke contains callback elements."""
        callback_patterns = [
            r'\bthat reminds me\b',
            r'\blike i said\b',
            r'\bremember when\b',
            r'\bas i mentioned\b',
            r'\bgoing back to\b'
        ]
        
        for pattern in callback_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        
        return False
    
    def _detect_wordplay(self, text: str) -> List[str]:
        """Detect wordplay elements in the joke."""
        wordplay_elements = []
        
        # Check for puns and word substitutions
        for pattern in self.wordplay_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                wordplay_elements.extend([match for match in matches if isinstance(match, str)])
        
        # Check for common pun patterns
        pun_patterns = [
            r'\b(\w+)\b.*\b(\w+)\b',  # Look for similar sounding words
            r'\b(\w+)ly\b.*\b\1\b',   # Adverb play
            r'\b(\w+)ing\b.*\b\1\b'   # Verb form play
        ]
        
        for pattern in pun_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            wordplay_elements.extend([f"{m[0]}-{m[1]}" for m in matches if isinstance(m, tuple)])
        
        return list(set(wordplay_elements))[:5]
    
    def _extract_timing_markers(self, text: str) -> List[str]:
        """Extract timing and transition markers."""
        markers = []
        
        for pattern in self.timing_markers:
            matches = re.findall(pattern, text, re.IGNORECASE)
            markers.extend(matches)
        
        return list(set(markers))
    
    def analyze_batch(self, jokes: List[str]) -> List[JokeStructure]:
        """Analyze multiple jokes efficiently."""
        results = []
        
        for joke in jokes:
            try:
                structure = self.parse_joke(joke)
                results.append(structure)
            except Exception as e:
                logger.error(f"Error parsing joke: {e}")
                results.append(JokeStructure())
        
        return results
    
    def get_parsing_statistics(self, structures: List[JokeStructure]) -> Dict[str, any]:
        """Generate statistics from parsed joke structures."""
        if not structures:
            return {}
        
        humor_types = [s.humor_type for s in structures]
        complexities = [s.complexity_score for s in structures]
        
        stats = {
            'total_jokes': len(structures),
            'humor_type_distribution': {ht: humor_types.count(ht) for ht in set(humor_types)},
            'average_complexity': sum(complexities) / len(complexities),
            'question_answer_ratio': sum(1 for s in structures if s.question_answer) / len(structures),
            'callback_ratio': sum(1 for s in structures if s.has_callback) / len(structures),
            'wordplay_ratio': sum(1 for s in structures if s.wordplay_elements) / len(structures)
        }
        
        return stats

# Example usage and testing
if __name__ == "__main__":
    parser = HumorParser()
    
    # Test jokes
    test_jokes = [
        "Why don't scientists trust atoms? Because they make up everything!",
        "I told my wife she was drawing her eyebrows too high. She looked surprised.",
        "A man walks into a library and asks for books on paranoia. The librarian whispers, 'They're right behind you!'",
        "I'm reading a book about anti-gravity. It's impossible to put down!",
        "Why don't eggs tell jokes? They'd crack each other up!"
    ]
    
    for joke in test_jokes:
        structure = parser.parse_joke(joke)
        print(f"\nJoke: {joke}")
        print(f"Setup: {structure.setup}")
        print(f"Punchline: {structure.punchline}")
        print(f"Type: {structure.humor_type}")
        print(f"Complexity: {structure.complexity_score:.2f}")
        print(f"Keywords: {structure.keywords[:5]}")
        print(f"Wordplay: {structure.wordplay_elements}")
    
    # Generate statistics
    structures = parser.analyze_batch(test_jokes)
    stats = parser.get_parsing_statistics(structures)
    print(f"\nParsing Statistics: {stats}")