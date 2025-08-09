"""
Multi-Source Joke Crawler
Comprehensive web scraping system for gathering jokes from diverse humor sources.
"""

import requests
import time
import json
import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Generator, Any
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
import praw
import tweepy
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass 
class CrawlConfig:
    """Configuration for crawling operations."""
    max_requests_per_minute: int = 30
    delay_between_requests: float = 2.0
    timeout: int = 10
    max_retries: int = 3
    user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    use_selenium: bool = False
    headless_browser: bool = True

class RateLimiter:
    """Rate limiting utility for respectful crawling."""
    
    def __init__(self, max_requests_per_minute: int = 30):
        self.max_requests_per_minute = max_requests_per_minute
        self.requests = []
    
    def wait_if_needed(self):
        """Wait if rate limit would be exceeded."""
        now = datetime.now()
        
        # Remove old requests (older than 1 minute)
        self.requests = [req_time for req_time in self.requests 
                        if (now - req_time).seconds < 60]
        
        # Check if we need to wait
        if len(self.requests) >= self.max_requests_per_minute:
            sleep_time = 60 - (now - self.requests[0]).seconds + 1
            logger.info(f"Rate limit reached. Sleeping for {sleep_time} seconds.")
            time.sleep(sleep_time)
        
        self.requests.append(now)

class BaseJokeCrawler:
    """Base class for all joke crawlers."""
    
    def __init__(self, config: CrawlConfig):
        self.config = config
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': config.user_agent})
        self.rate_limiter = RateLimiter(config.max_requests_per_minute)
        self.driver = None
        
        if config.use_selenium:
            self._setup_selenium()
    
    def _setup_selenium(self):
        """Setup Selenium WebDriver."""
        chrome_options = Options()
        if self.config.headless_browser:
            chrome_options.add_argument("--headless")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument(f"--user-agent={self.config.user_agent}")
        
        try:
            self.driver = webdriver.Chrome(options=chrome_options)
            logger.info("Selenium WebDriver initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Selenium: {e}")
            self.driver = None
    
    def make_request(self, url: str, **kwargs) -> Optional[requests.Response]:
        """Make a rate-limited HTTP request."""
        self.rate_limiter.wait_if_needed()
        
        for attempt in range(self.config.max_retries):
            try:
                response = self.session.get(
                    url, 
                    timeout=self.config.timeout,
                    **kwargs
                )
                response.raise_for_status()
                return response
                
            except Exception as e:
                logger.warning(f"Request failed (attempt {attempt + 1}): {e}")
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.delay_between_requests * (attempt + 1))
        
        return None
    
    def crawl(self) -> Generator[Dict[str, Any], None, None]:
        """Override in subclasses to implement specific crawling logic."""
        raise NotImplementedError
    
    def cleanup(self):
        """Clean up resources."""
        if self.driver:
            self.driver.quit()

class RedditJokeCrawler(BaseJokeCrawler):
    """Crawler for Reddit humor subreddits."""
    
    def __init__(self, config: CrawlConfig, reddit_credentials: Dict[str, str]):
        super().__init__(config)
        self.reddit = praw.Reddit(**reddit_credentials)
        
        self.humor_subreddits = [
            'Jokes', 'dadjokes', 'cleanjokes', 'AntiJokes', 'shortjokes',
            'oneliners', 'puns', 'standupshots', '3amjokes', 'darkjokes',
            'programmerhumor', 'funny', 'humor', 'comedyheaven'
        ]
    
    def crawl(self, limit_per_subreddit: int = 100) -> Generator[Dict[str, Any], None, None]:
        """Crawl jokes from Reddit subreddits."""
        for subreddit_name in self.humor_subreddits:
            logger.info(f"Crawling r/{subreddit_name}")
            
            try:
                subreddit = self.reddit.subreddit(subreddit_name)
                
                # Get hot, top, and new posts
                for sort_method in ['hot', 'top', 'new']:
                    posts = getattr(subreddit, sort_method)(limit=limit_per_subreddit // 3)
                    
                    for post in posts:
                        if self._is_valid_joke_post(post):
                            joke_data = {
                                'text': self._clean_reddit_text(post.selftext or post.title),
                                'title': post.title,
                                'source': f'reddit_r_{subreddit_name}',
                                'source_url': f'https://reddit.com{post.permalink}',
                                'author': str(post.author) if post.author else 'unknown',
                                'upvotes': post.ups,
                                'downvotes': post.downs,
                                'comments_count': post.num_comments,
                                'created_at': datetime.fromtimestamp(post.created_utc),
                                'category': subreddit_name.lower(),
                                'audience_reaction': f"upvote_ratio:{post.upvote_ratio}"
                            }
                            yield joke_data
                            
            except Exception as e:
                logger.error(f"Error crawling r/{subreddit_name}: {e}")
    
    def _is_valid_joke_post(self, post) -> bool:
        """Check if Reddit post is a valid joke."""
        if post.is_self and post.selftext and len(post.selftext) > 10:
            return True
        if not post.is_self and post.title and len(post.title) > 20:
            return True
        return False
    
    def _clean_reddit_text(self, text: str) -> str:
        """Clean Reddit-specific formatting."""
        # Remove Reddit markdown
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # Bold
        text = re.sub(r'\*(.*?)\*', r'\1', text)      # Italic
        text = re.sub(r'^&gt;\s*', '', text, flags=re.MULTILINE)  # Quotes
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)     # Links
        
        # Remove common Reddit artifacts
        text = re.sub(r'\[removed\]|\[deleted\]', '', text)
        text = re.sub(r'Edit:.*$', '', text, flags=re.IGNORECASE | re.MULTILINE)
        text = re.sub(r'/s\b', '', text)
        
        return text.strip()

class TwitterJokeCrawler(BaseJokeCrawler):
    """Crawler for Twitter/X joke content."""
    
    def __init__(self, config: CrawlConfig, twitter_credentials: Dict[str, str]):
        super().__init__(config)
        self.twitter_api = tweepy.API(
            tweepy.OAuth1UserHandler(**twitter_credentials),
            wait_on_rate_limit=True
        )
        
        self.humor_accounts = [
            'dadjokesuk', 'badjokesbyjeff', 'onelinefun',
            'thepunnyworld', 'jokeoftheday', 'cleanfunnyjokes'
        ]
        
        self.joke_hashtags = [
            '#jokes', '#dadjokes', '#puns', '#oneliners',
            '#funny', '#humor', '#comedy', '#cleanjokes'
        ]
    
    def crawl(self, tweets_per_source: int = 200) -> Generator[Dict[str, Any], None, None]:
        """Crawl jokes from Twitter."""
        # Crawl specific humor accounts
        for account in self.humor_accounts:
            logger.info(f"Crawling @{account}")
            
            try:
                tweets = tweepy.Cursor(
                    self.twitter_api.user_timeline,
                    screen_name=account,
                    tweet_mode='extended',
                    exclude_replies=True,
                    include_rts=False
                ).items(tweets_per_source)
                
                for tweet in tweets:
                    if self._is_joke_tweet(tweet):
                        joke_data = {
                            'text': self._clean_tweet_text(tweet.full_text),
                            'source': f'twitter_{account}',
                            'source_url': f'https://twitter.com/{account}/status/{tweet.id}',
                            'author': account,
                            'upvotes': tweet.favorite_count,
                            'comments_count': tweet.reply_count,
                            'created_at': tweet.created_at,
                            'category': 'twitter_humor',
                            'audience_reaction': f"retweets:{tweet.retweet_count},likes:{tweet.favorite_count}"
                        }
                        yield joke_data
                        
            except Exception as e:
                logger.error(f"Error crawling @{account}: {e}")
        
        # Crawl hashtag searches
        for hashtag in self.joke_hashtags:
            logger.info(f"Crawling {hashtag}")
            
            try:
                tweets = tweepy.Cursor(
                    self.twitter_api.search_tweets,
                    q=f"{hashtag} -filter:retweets",
                    tweet_mode='extended',
                    result_type='mixed'
                ).items(tweets_per_source // 2)
                
                for tweet in tweets:
                    if self._is_joke_tweet(tweet):
                        joke_data = {
                            'text': self._clean_tweet_text(tweet.full_text),
                            'source': f'twitter_hashtag_{hashtag[1:]}',
                            'source_url': f'https://twitter.com/status/{tweet.id}',
                            'author': tweet.user.screen_name,
                            'upvotes': tweet.favorite_count,
                            'comments_count': tweet.reply_count,
                            'created_at': tweet.created_at,
                            'category': 'twitter_humor',
                            'tags': [hashtag[1:]],
                            'audience_reaction': f"retweets:{tweet.retweet_count},likes:{tweet.favorite_count}"
                        }
                        yield joke_data
                        
            except Exception as e:
                logger.error(f"Error crawling {hashtag}: {e}")
    
    def _is_joke_tweet(self, tweet) -> bool:
        """Check if tweet contains a joke."""
        text = tweet.full_text.lower()
        
        # Check for joke indicators
        joke_indicators = [
            'why', 'what', 'how', 'joke', 'funny', 'lol', 'haha',
            '?', '!', 'pun', 'dad joke'
        ]
        
        return any(indicator in text for indicator in joke_indicators) and len(text) > 20
    
    def _clean_tweet_text(self, text: str) -> str:
        """Clean Twitter-specific formatting."""
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove mentions and hashtags at the end
        text = re.sub(r'\s*@\w+', '', text)
        text = re.sub(r'\s*#\w+$', '', text)
        
        return text.strip()

class WebJokeCrawler(BaseJokeCrawler):
    """Crawler for general web-based joke sources."""
    
    def __init__(self, config: CrawlConfig):
        super().__init__(config)
        
        self.joke_websites = [
            {
                'name': 'jokes4us',
                'base_url': 'https://www.jokes4us.com',
                'category_urls': [
                    '/miscjokes/onolinerjokes.html',
                    '/miscjokes/cleanjokes.html',
                    '/miscjokes/dadjokes.html'
                ],
                'joke_selector': '.joke-text, p'
            },
            {
                'name': 'rd_jokes',
                'base_url': 'https://www.rd.com',
                'category_urls': [
                    '/jokes/one-liners/',
                    '/jokes/dad-jokes/',
                    '/jokes/clean-jokes/'
                ],
                'joke_selector': '.content-wrapper p'
            }
        ]
    
    def crawl(self) -> Generator[Dict[str, Any], None, None]:
        """Crawl jokes from various websites."""
        for website in self.joke_websites:
            logger.info(f"Crawling {website['name']}")
            
            for category_url in website['category_urls']:
                full_url = urljoin(website['base_url'], category_url)
                
                try:
                    response = self.make_request(full_url)
                    if not response:
                        continue
                    
                    soup = BeautifulSoup(response.content, 'html.parser')
                    joke_elements = soup.select(website['joke_selector'])
                    
                    for element in joke_elements:
                        joke_text = element.get_text(strip=True)
                        
                        if self._is_valid_joke_text(joke_text):
                            joke_data = {
                                'text': joke_text,
                                'source': website['name'],
                                'source_url': full_url,
                                'category': self._extract_category_from_url(category_url),
                                'scraped_at': datetime.now()
                            }
                            yield joke_data
                            
                except Exception as e:
                    logger.error(f"Error crawling {full_url}: {e}")
    
    def _is_valid_joke_text(self, text: str) -> bool:
        """Check if text is a valid joke."""
        if len(text) < 20 or len(text) > 1000:
            return False
        
        # Filter out non-joke content
        non_joke_patterns = [
            r'advertisement', r'subscribe', r'newsletter',
            r'copyright', r'©', r'all rights reserved'
        ]
        
        for pattern in non_joke_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return False
        
        return True
    
    def _extract_category_from_url(self, url: str) -> str:
        """Extract category from URL path."""
        categories = ['dad', 'clean', 'one-liner', 'pun', 'office']
        url_lower = url.lower()
        
        for category in categories:
            if category in url_lower:
                return category
        
        return 'general'

class JokeCrawlerOrchestrator:
    """Orchestrates multiple crawlers and manages the crawling process."""
    
    def __init__(self, config: CrawlConfig):
        self.config = config
        self.crawlers = []
        self.total_jokes_crawled = 0
    
    def add_reddit_crawler(self, reddit_credentials: Dict[str, str]):
        """Add Reddit crawler."""
        self.crawlers.append(('reddit', RedditJokeCrawler(self.config, reddit_credentials)))
    
    def add_twitter_crawler(self, twitter_credentials: Dict[str, str]):
        """Add Twitter crawler."""
        self.crawlers.append(('twitter', TwitterJokeCrawler(self.config, twitter_credentials)))
    
    def add_web_crawler(self):
        """Add web crawler."""
        self.crawlers.append(('web', WebJokeCrawler(self.config)))
    
    def crawl_all(self, target_joke_count: int = 10000) -> Generator[Dict[str, Any], None, None]:
        """Crawl jokes from all configured sources."""
        jokes_per_source = target_joke_count // len(self.crawlers) if self.crawlers else target_joke_count
        
        for crawler_name, crawler in self.crawlers:
            logger.info(f"Starting {crawler_name} crawler")
            source_joke_count = 0
            
            try:
                for joke_data in crawler.crawl():
                    if source_joke_count >= jokes_per_source:
                        break
                    
                    joke_data['crawler_type'] = crawler_name
                    yield joke_data
                    
                    source_joke_count += 1
                    self.total_jokes_crawled += 1
                    
                    if self.total_jokes_crawled >= target_joke_count:
                        logger.info(f"Target of {target_joke_count} jokes reached")
                        return
                
                logger.info(f"Completed {crawler_name} crawler: {source_joke_count} jokes")
                
            except Exception as e:
                logger.error(f"Error in {crawler_name} crawler: {e}")
            
            finally:
                crawler.cleanup()
    
    def get_crawling_statistics(self) -> Dict[str, Any]:
        """Get statistics about the crawling process."""
        return {
            'total_jokes_crawled': self.total_jokes_crawled,
            'active_crawlers': len(self.crawlers),
            'crawler_types': [name for name, _ in self.crawlers]
        }

# Example usage and configuration
if __name__ == "__main__":
    # Configuration
    config = CrawlConfig(
        max_requests_per_minute=20,
        delay_between_requests=3.0,
        max_retries=3
    )
    
    orchestrator = JokeCrawlerOrchestrator(config)
    
    # Add crawlers (credentials would come from environment variables)
    # orchestrator.add_reddit_crawler({
    #     'client_id': 'your_reddit_client_id',
    #     'client_secret': 'your_reddit_client_secret',
    #     'user_agent': 'JokeCrawler/1.0'
    # })
    
    # orchestrator.add_twitter_crawler({
    #     'consumer_key': 'your_twitter_consumer_key',
    #     'consumer_secret': 'your_twitter_consumer_secret',
    #     'access_token': 'your_twitter_access_token',
    #     'access_token_secret': 'your_twitter_access_token_secret'
    # })
    
    orchestrator.add_web_crawler()
    
    # Crawl jokes
    jokes = list(orchestrator.crawl_all(target_joke_count=100))
    
    print(f"Crawled {len(jokes)} jokes")
    print(f"Statistics: {orchestrator.get_crawling_statistics()}")
    
    # Print sample jokes
    for i, joke in enumerate(jokes[:5]):
        print(f"\nJoke {i+1}:")
        print(f"Text: {joke['text'][:100]}...")
        print(f"Source: {joke['source']}")
        print(f"Category: {joke.get('category', 'unknown')}")