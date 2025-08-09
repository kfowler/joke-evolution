"""
Configuration System for Joke Crawling and Extraction Pipeline
Centralized configuration management with environment variable support.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import json
import yaml
from pathlib import Path

@dataclass
class DatabaseConfig:
    """Database configuration settings."""
    type: str = "sqlite"  # sqlite, postgresql
    host: str = "localhost"
    port: int = 5432
    username: str = ""
    password: str = ""
    database: str = "jokes.db"
    
    # SQLite specific
    sqlite_path: str = "./data/jokes.db"
    
    # Connection pool settings
    pool_size: int = 10
    max_overflow: int = 20
    pool_timeout: int = 30

@dataclass
class CrawlerConfig:
    """Web crawler configuration settings."""
    max_requests_per_minute: int = 30
    delay_between_requests: float = 2.0
    timeout: int = 10
    max_retries: int = 3
    user_agent: str = "JokeCrawler/1.0 (Educational Research)"
    
    # Selenium settings
    use_selenium: bool = False
    headless_browser: bool = True
    browser_binary_path: str = ""
    
    # Proxy settings
    use_proxy: bool = False
    proxy_list: List[str] = field(default_factory=list)
    
    # Rate limiting
    respect_robots_txt: bool = True
    concurrent_requests: int = 1

@dataclass
class RedditConfig:
    """Reddit API configuration."""
    client_id: str = ""
    client_secret: str = ""
    user_agent: str = "JokeCrawler/1.0 by /u/username"
    username: str = ""
    password: str = ""
    
    # Crawling parameters
    subreddits: List[str] = field(default_factory=lambda: [
        'Jokes', 'dadjokes', 'cleanjokes', 'AntiJokes', 'shortjokes',
        'oneliners', 'puns', 'standupshots', '3amjokes', 'darkjokes',
        'programmerhumor', 'funny', 'humor', 'comedyheaven'
    ])
    posts_per_subreddit: int = 100
    sort_methods: List[str] = field(default_factory=lambda: ['hot', 'top', 'new'])

@dataclass
class TwitterConfig:
    """Twitter API configuration."""
    consumer_key: str = ""
    consumer_secret: str = ""
    access_token: str = ""
    access_token_secret: str = ""
    bearer_token: str = ""
    
    # Crawling parameters
    humor_accounts: List[str] = field(default_factory=lambda: [
        'dadjokesuk', 'badjokesbyjeff', 'onelinefun',
        'thepunnyworld', 'jokeoftheday', 'cleanfunnyjokes'
    ])
    joke_hashtags: List[str] = field(default_factory=lambda: [
        '#jokes', '#dadjokes', '#puns', '#oneliners',
        '#funny', '#humor', '#comedy', '#cleanjokes'
    ])
    tweets_per_source: int = 200

@dataclass
class ProcessingConfig:
    """Data processing configuration."""
    # Humor parser settings
    enable_advanced_nlp: bool = True
    spacy_model: str = "en_core_web_sm"
    
    # Metadata extraction settings
    extract_cultural_markers: bool = True
    extract_temporal_markers: bool = True
    extract_audience_reactions: bool = True
    
    # Context analysis settings
    perform_context_analysis: bool = True
    analyze_generational_appeal: bool = True
    
    # Quality filters
    min_joke_length: int = 10
    max_joke_length: int = 1000
    min_engagement_score: float = 0.0
    
    # Deduplication settings
    enable_deduplication: bool = True
    similarity_threshold: float = 0.8

@dataclass
class OutputConfig:
    """Output and storage configuration."""
    # Directory settings
    data_directory: str = "./data"
    output_directory: str = "./output"
    logs_directory: str = "./logs"
    
    # Export formats
    export_json: bool = True
    export_csv: bool = True
    export_excel: bool = False
    export_parquet: bool = False
    
    # Backup settings
    create_backups: bool = True
    backup_frequency: str = "daily"  # hourly, daily, weekly
    max_backups: int = 7

@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # File logging
    log_to_file: bool = True
    log_file: str = "./logs/joke_crawler.log"
    max_file_size: str = "10MB"
    backup_count: int = 5
    
    # Console logging
    log_to_console: bool = True
    colored_output: bool = True
    
    # Structured logging
    use_structured_logging: bool = False
    json_logging: bool = False

@dataclass
class PerformanceConfig:
    """Performance and optimization settings."""
    # Batch processing
    batch_size: int = 100
    parallel_processing: bool = True
    max_workers: int = 4
    
    # Memory management
    max_memory_usage: str = "1GB"
    memory_check_interval: int = 100
    
    # Caching
    enable_caching: bool = True
    cache_ttl: int = 3600  # seconds
    cache_size: int = 1000

@dataclass
class Config:
    """Main configuration class containing all settings."""
    # Component configurations
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    crawler: CrawlerConfig = field(default_factory=CrawlerConfig)
    reddit: RedditConfig = field(default_factory=RedditConfig)
    twitter: TwitterConfig = field(default_factory=TwitterConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    
    # Global settings
    project_name: str = "Evolutionary Comedy System"
    version: str = "1.0.0"
    debug_mode: bool = False
    target_joke_count: int = 10000
    
    @classmethod
    def from_env(cls) -> 'Config':
        """Create configuration from environment variables."""
        config = cls()
        
        # Database configuration from environment
        if os.getenv('DB_TYPE'):
            config.database.type = os.getenv('DB_TYPE', 'sqlite')
        if os.getenv('DB_HOST'):
            config.database.host = os.getenv('DB_HOST', 'localhost')
        if os.getenv('DB_PORT'):
            config.database.port = int(os.getenv('DB_PORT', '5432'))
        if os.getenv('DB_USER'):
            config.database.username = os.getenv('DB_USER', '')
        if os.getenv('DB_PASSWORD'):
            config.database.password = os.getenv('DB_PASSWORD', '')
        if os.getenv('DB_NAME'):
            config.database.database = os.getenv('DB_NAME', 'jokes.db')
        
        # Reddit configuration from environment
        config.reddit.client_id = os.getenv('REDDIT_CLIENT_ID', '')
        config.reddit.client_secret = os.getenv('REDDIT_CLIENT_SECRET', '')
        config.reddit.username = os.getenv('REDDIT_USERNAME', '')
        config.reddit.password = os.getenv('REDDIT_PASSWORD', '')
        
        # Twitter configuration from environment
        config.twitter.consumer_key = os.getenv('TWITTER_CONSUMER_KEY', '')
        config.twitter.consumer_secret = os.getenv('TWITTER_CONSUMER_SECRET', '')
        config.twitter.access_token = os.getenv('TWITTER_ACCESS_TOKEN', '')
        config.twitter.access_token_secret = os.getenv('TWITTER_ACCESS_TOKEN_SECRET', '')
        config.twitter.bearer_token = os.getenv('TWITTER_BEARER_TOKEN', '')
        
        # General settings
        if os.getenv('DEBUG'):
            config.debug_mode = os.getenv('DEBUG', 'false').lower() == 'true'
        if os.getenv('TARGET_JOKE_COUNT'):
            config.target_joke_count = int(os.getenv('TARGET_JOKE_COUNT', '10000'))
        if os.getenv('LOG_LEVEL'):
            config.logging.level = os.getenv('LOG_LEVEL', 'INFO')
        
        return config
    
    @classmethod
    def from_file(cls, config_path: str) -> 'Config':
        """Load configuration from file (JSON or YAML)."""
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        if config_path.suffix.lower() == '.json':
            with open(config_path, 'r') as f:
                config_data = json.load(f)
        elif config_path.suffix.lower() in ['.yaml', '.yml']:
            with open(config_path, 'r') as f:
                config_data = yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")
        
        return cls.from_dict(config_data)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create configuration from dictionary."""
        config = cls()
        
        # Update configuration fields from dictionary
        for section_name, section_data in config_dict.items():
            if hasattr(config, section_name) and isinstance(section_data, dict):
                section_config = getattr(config, section_name)
                for field_name, field_value in section_data.items():
                    if hasattr(section_config, field_name):
                        setattr(section_config, field_name, field_value)
        
        return config
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        config_dict = {}
        
        for field_name in self.__dataclass_fields__:
            field_value = getattr(self, field_name)
            
            if hasattr(field_value, '__dataclass_fields__'):
                # Nested dataclass
                config_dict[field_name] = {
                    nested_field: getattr(field_value, nested_field)
                    for nested_field in field_value.__dataclass_fields__
                }
            else:
                config_dict[field_name] = field_value
        
        return config_dict
    
    def save_to_file(self, config_path: str):
        """Save configuration to file."""
        config_path = Path(config_path)
        config_data = self.to_dict()
        
        # Create directory if it doesn't exist
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        if config_path.suffix.lower() == '.json':
            with open(config_path, 'w') as f:
                json.dump(config_data, f, indent=2, default=str)
        elif config_path.suffix.lower() in ['.yaml', '.yml']:
            with open(config_path, 'w') as f:
                yaml.dump(config_data, f, default_flow_style=False, indent=2)
        else:
            raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")
    
    def validate(self) -> List[str]:
        """Validate configuration and return list of errors."""
        errors = []
        
        # Database validation
        if self.database.type == 'postgresql':
            if not self.database.host:
                errors.append("PostgreSQL host is required")
            if not self.database.username:
                errors.append("PostgreSQL username is required")
            if not self.database.password:
                errors.append("PostgreSQL password is required")
        
        # Reddit validation
        if not self.reddit.client_id or not self.reddit.client_secret:
            errors.append("Reddit API credentials are required")
        
        # Twitter validation
        if (not self.twitter.consumer_key or not self.twitter.consumer_secret or 
            not self.twitter.access_token or not self.twitter.access_token_secret):
            errors.append("Twitter API credentials are required")
        
        # General validation
        if self.target_joke_count <= 0:
            errors.append("Target joke count must be positive")
        
        if self.crawler.max_requests_per_minute <= 0:
            errors.append("Max requests per minute must be positive")
        
        return errors
    
    def create_directories(self):
        """Create necessary directories."""
        directories = [
            self.output.data_directory,
            self.output.output_directory,
            self.output.logs_directory
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)

# Default configuration instance
default_config = Config()

def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration with fallback hierarchy."""
    # Try to load from file first
    if config_path and Path(config_path).exists():
        try:
            return Config.from_file(config_path)
        except Exception as e:
            print(f"Error loading config file: {e}")
    
    # Try default config file locations
    default_locations = [
        './config.yaml',
        './config.yml',
        './config.json',
        './configs/config.yaml',
        './configs/config.yml',
        './configs/config.json'
    ]
    
    for location in default_locations:
        if Path(location).exists():
            try:
                return Config.from_file(location)
            except Exception:
                continue
    
    # Fall back to environment variables
    return Config.from_env()

# Example configuration file generation
def generate_example_config():
    """Generate an example configuration file."""
    config = Config()
    config.save_to_file('./config_example.yaml')
    print("Example configuration saved to config_example.yaml")

if __name__ == "__main__":
    # Generate example configuration
    generate_example_config()
    
    # Test configuration loading
    config = load_config()
    errors = config.validate()
    
    if errors:
        print("Configuration errors:")
        for error in errors:
            print(f"  - {error}")
    else:
        print("Configuration is valid!")
    
    print(f"Target jokes: {config.target_joke_count}")
    print(f"Database type: {config.database.type}")
    print(f"Reddit subreddits: {len(config.reddit.subreddits)}")