"""
Main Joke Crawling and Extraction Pipeline Orchestrator
Coordinates all components for comprehensive joke data collection and analysis.
"""

import os
import sys
import logging
import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Generator
import json
import csv
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from tqdm import tqdm

# Import pipeline components
from config import Config, load_config
from joke_database import JokeDatabase, Joke
from joke_crawler import JokeCrawlerOrchestrator, CrawlConfig
from humor_parser import HumorParser
from metadata_extractor import MetadataExtractor
from context_analyzer import ContextAnalyzer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('joke_pipeline.log')
    ]
)
logger = logging.getLogger(__name__)

class JokePipelineOrchestrator:
    """Main orchestrator for the joke crawling and analysis pipeline."""
    
    def __init__(self, config: Config):
        self.config = config
        self.database = None
        self.crawler_orchestrator = None
        self.humor_parser = None
        self.metadata_extractor = None
        self.context_analyzer = None
        self.statistics = {
            'start_time': None,
            'end_time': None,
            'jokes_crawled': 0,
            'jokes_processed': 0,
            'jokes_stored': 0,
            'errors': 0,
            'sources_used': [],
            'processing_time': 0.0
        }
        
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize all pipeline components."""
        logger.info("Initializing pipeline components...")
        
        # Create necessary directories
        self.config.create_directories()
        
        # Initialize database
        try:
            if self.config.database.type == 'postgresql':
                db_kwargs = {
                    'host': self.config.database.host,
                    'port': self.config.database.port,
                    'user': self.config.database.username,
                    'password': self.config.database.password,
                    'database': self.config.database.database
                }
                self.database = JokeDatabase(db_type='postgresql', **db_kwargs)
            else:
                self.database = JokeDatabase(
                    db_type='sqlite',
                    db_path=self.config.database.sqlite_path
                )
            logger.info(f"Database initialized: {self.config.database.type}")
            
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise
        
        # Initialize crawler orchestrator
        try:
            crawl_config = CrawlConfig(
                max_requests_per_minute=self.config.crawler.max_requests_per_minute,
                delay_between_requests=self.config.crawler.delay_between_requests,
                timeout=self.config.crawler.timeout,
                max_retries=self.config.crawler.max_retries,
                user_agent=self.config.crawler.user_agent,
                use_selenium=self.config.crawler.use_selenium,
                headless_browser=self.config.crawler.headless_browser
            )
            
            self.crawler_orchestrator = JokeCrawlerOrchestrator(crawl_config)
            
            # Add crawlers based on configuration
            if self.config.reddit.client_id and self.config.reddit.client_secret:
                reddit_credentials = {
                    'client_id': self.config.reddit.client_id,
                    'client_secret': self.config.reddit.client_secret,
                    'user_agent': self.config.reddit.user_agent
                }
                self.crawler_orchestrator.add_reddit_crawler(reddit_credentials)
                self.statistics['sources_used'].append('reddit')
                logger.info("Reddit crawler configured")
            
            if (self.config.twitter.consumer_key and self.config.twitter.consumer_secret and
                self.config.twitter.access_token and self.config.twitter.access_token_secret):
                twitter_credentials = {
                    'consumer_key': self.config.twitter.consumer_key,
                    'consumer_secret': self.config.twitter.consumer_secret,
                    'access_token': self.config.twitter.access_token,
                    'access_token_secret': self.config.twitter.access_token_secret
                }
                self.crawler_orchestrator.add_twitter_crawler(twitter_credentials)
                self.statistics['sources_used'].append('twitter')
                logger.info("Twitter crawler configured")
            
            # Always add web crawler
            self.crawler_orchestrator.add_web_crawler()
            self.statistics['sources_used'].append('web')
            logger.info("Web crawler configured")
            
        except Exception as e:
            logger.error(f"Failed to initialize crawlers: {e}")
            raise
        
        # Initialize processing components
        try:
            self.humor_parser = HumorParser()
            self.metadata_extractor = MetadataExtractor()
            
            if self.config.processing.perform_context_analysis:
                self.context_analyzer = ContextAnalyzer()
            
            logger.info("Processing components initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize processing components: {e}")
            raise
    
    def run_pipeline(self, resume_from_crawl: bool = False) -> Dict[str, Any]:
        """Run the complete joke pipeline."""
        self.statistics['start_time'] = datetime.now()
        logger.info(f"Starting joke pipeline at {self.statistics['start_time']}")
        
        try:
            if not resume_from_crawl:
                # Phase 1: Crawling
                logger.info("Phase 1: Starting joke crawling...")
                self._crawl_jokes()
            
            # Phase 2: Processing and Analysis
            logger.info("Phase 2: Starting joke processing and analysis...")
            self._process_jokes()
            
            # Phase 3: Export and Reporting
            logger.info("Phase 3: Generating reports and exports...")
            self._generate_reports()
            
            self.statistics['end_time'] = datetime.now()
            self.statistics['processing_time'] = (
                self.statistics['end_time'] - self.statistics['start_time']
            ).total_seconds()
            
            logger.info(f"Pipeline completed successfully in {self.statistics['processing_time']:.2f} seconds")
            return self.statistics
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            self.statistics['errors'] += 1
            raise
        finally:
            self._cleanup()
    
    def _crawl_jokes(self):
        """Crawl jokes from all configured sources."""
        logger.info(f"Crawling {self.config.target_joke_count} jokes from {len(self.statistics['sources_used'])} sources")
        
        crawled_jokes = []
        
        # Use progress bar for crawling
        with tqdm(total=self.config.target_joke_count, desc="Crawling jokes") as pbar:
            try:
                for joke_data in self.crawler_orchestrator.crawl_all(self.config.target_joke_count):
                    crawled_jokes.append(joke_data)
                    self.statistics['jokes_crawled'] += 1
                    pbar.update(1)
                    
                    # Process in batches to avoid memory issues
                    if len(crawled_jokes) >= self.config.performance.batch_size:
                        self._process_joke_batch(crawled_jokes)
                        crawled_jokes = []
                        
                        # Memory check
                        if self.statistics['jokes_crawled'] % self.config.performance.memory_check_interval == 0:
                            logger.info(f"Processed {self.statistics['jokes_crawled']} jokes so far...")
                
                # Process remaining jokes
                if crawled_jokes:
                    self._process_joke_batch(crawled_jokes)
                
            except Exception as e:
                logger.error(f"Error during crawling: {e}")
                self.statistics['errors'] += 1
        
        logger.info(f"Crawling completed: {self.statistics['jokes_crawled']} jokes collected")
    
    def _process_joke_batch(self, joke_data_list: List[Dict[str, Any]]):
        """Process a batch of jokes through the analysis pipeline."""
        processed_jokes = []
        
        for joke_data in joke_data_list:
            try:
                # Create joke object
                joke = self._create_joke_from_data(joke_data)
                
                # Parse humor structure
                if self.humor_parser:
                    structure = self.humor_parser.parse_joke(joke.text)
                    joke.setup = structure.setup
                    joke.development = structure.development
                    joke.punchline = structure.punchline
                    joke.humor_type = structure.humor_type
                    joke.complexity_score = structure.complexity_score
                
                # Extract metadata
                if self.metadata_extractor:
                    metadata = self.metadata_extractor.extract_metadata(joke.text, joke_data)
                    joke.audience_reaction = f"engagement:{metadata.engagement_score:.2f}"
                
                # Context analysis
                if self.context_analyzer:
                    temporal_context, cultural_context, markers = self.context_analyzer.analyze_context(joke.text, joke_data)
                    
                    # Extract cultural and temporal markers
                    joke.cultural_markers = [f"{m.category}:{m.text}" for m in markers if m.category == 'cultural'][:5]
                    joke.temporal_markers = [f"{m.category}:{m.text}" for m in markers if m.category == 'temporal'][:5]
                
                processed_jokes.append(joke)
                self.statistics['jokes_processed'] += 1
                
            except Exception as e:
                logger.warning(f"Error processing joke: {e}")
                self.statistics['errors'] += 1
                continue
        
        # Store processed jokes in database
        if processed_jokes:
            stored_count = self.database.bulk_insert_jokes(processed_jokes)
            self.statistics['jokes_stored'] += stored_count
    
    def _create_joke_from_data(self, joke_data: Dict[str, Any]) -> Joke:
        """Create a Joke object from crawled data."""
        return Joke(
            text=joke_data.get('text', ''),
            source=joke_data.get('source', ''),
            source_url=joke_data.get('source_url', ''),
            author=joke_data.get('author', ''),
            category=joke_data.get('category', ''),
            tags=joke_data.get('tags', []),
            upvotes=joke_data.get('upvotes', 0),
            downvotes=joke_data.get('downvotes', 0),
            comments_count=joke_data.get('comments_count', 0),
            created_at=joke_data.get('created_at'),
            scraped_at=datetime.now()
        )
    
    def _process_jokes(self):
        """Process existing jokes in the database for analysis."""
        if not self.config.processing.perform_context_analysis:
            logger.info("Skipping additional processing (disabled in config)")
            return
        
        # Get jokes that need processing
        jokes = self.database.search_jokes(limit=1000)  # Process in chunks
        
        if not jokes:
            logger.info("No jokes found for processing")
            return
        
        logger.info(f"Processing {len(jokes)} jokes for analysis")
        
        with tqdm(total=len(jokes), desc="Processing jokes") as pbar:
            for joke in jokes:
                try:
                    # Additional processing can be added here
                    # For now, just update the progress bar
                    pbar.update(1)
                    time.sleep(0.01)  # Small delay to show progress
                    
                except Exception as e:
                    logger.warning(f"Error in additional processing: {e}")
                    self.statistics['errors'] += 1
    
    def _generate_reports(self):
        """Generate reports and export data."""
        logger.info("Generating reports and exports...")
        
        # Get database statistics
        db_stats = self.database.get_statistics()
        
        # Generate summary report
        report = {
            'pipeline_statistics': self.statistics,
            'database_statistics': db_stats,
            'configuration_summary': {
                'target_jokes': self.config.target_joke_count,
                'sources_configured': self.statistics['sources_used'],
                'processing_enabled': self.config.processing.perform_context_analysis,
                'database_type': self.config.database.type
            },
            'generated_at': datetime.now().isoformat()
        }
        
        # Save report
        report_path = Path(self.config.output.output_directory) / f"pipeline_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Pipeline report saved to {report_path}")
        
        # Export data if configured
        if self.config.output.export_json or self.config.output.export_csv:
            self._export_data()
    
    def _export_data(self):
        """Export joke data in various formats."""
        # Get sample of jokes for export
        jokes = self.database.search_jokes(limit=1000)
        
        if not jokes:
            logger.warning("No jokes available for export")
            return
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = Path(self.config.output.output_directory)
        
        # Export as JSON
        if self.config.output.export_json:
            json_path = output_dir / f"jokes_export_{timestamp}.json"
            joke_dicts = [asdict(joke) for joke in jokes]
            
            with open(json_path, 'w') as f:
                json.dump(joke_dicts, f, indent=2, default=str)
            
            logger.info(f"JSON export saved to {json_path}")
        
        # Export as CSV
        if self.config.output.export_csv:
            csv_path = output_dir / f"jokes_export_{timestamp}.csv"
            
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                if jokes:
                    fieldnames = asdict(jokes[0]).keys()
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    
                    for joke in jokes:
                        row = asdict(joke)
                        # Convert lists to strings for CSV
                        for key, value in row.items():
                            if isinstance(value, list):
                                row[key] = ','.join(map(str, value))
                        writer.writerow(row)
            
            logger.info(f"CSV export saved to {csv_path}")
    
    def _cleanup(self):
        """Clean up resources."""
        if self.database:
            self.database.close()
        
        if self.crawler_orchestrator:
            # Cleanup crawlers
            pass
        
        logger.info("Pipeline cleanup completed")
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current pipeline status."""
        return {
            'statistics': self.statistics,
            'database_stats': self.database.get_statistics() if self.database else {},
            'config_summary': {
                'target_jokes': self.config.target_joke_count,
                'sources': self.statistics['sources_used'],
                'processing_enabled': self.config.processing.perform_context_analysis
            }
        }

def main():
    """Main entry point for the joke pipeline."""
    parser = argparse.ArgumentParser(description='Joke Crawling and Analysis Pipeline')
    parser.add_argument('--config', '-c', help='Configuration file path')
    parser.add_argument('--target-jokes', '-t', type=int, help='Target number of jokes to collect')
    parser.add_argument('--resume', '-r', action='store_true', help='Resume from crawling phase')
    parser.add_argument('--debug', '-d', action='store_true', help='Enable debug mode')
    parser.add_argument('--export-only', '-e', action='store_true', help='Only export existing data')
    
    args = parser.parse_args()
    
    try:
        # Load configuration
        config = load_config(args.config)
        
        if args.target_jokes:
            config.target_joke_count = args.target_jokes
        
        if args.debug:
            config.debug_mode = True
            logging.getLogger().setLevel(logging.DEBUG)
        
        # Validate configuration
        errors = config.validate()
        if errors:
            logger.error("Configuration validation failed:")
            for error in errors:
                logger.error(f"  - {error}")
            sys.exit(1)
        
        # Initialize and run pipeline
        pipeline = JokePipelineOrchestrator(config)
        
        if args.export_only:
            pipeline._generate_reports()
        else:
            results = pipeline.run_pipeline(resume_from_crawl=args.resume)
            
            # Print summary
            print("\n" + "="*50)
            print("JOKE PIPELINE SUMMARY")
            print("="*50)
            print(f"Total jokes crawled: {results['jokes_crawled']:,}")
            print(f"Total jokes processed: {results['jokes_processed']:,}")
            print(f"Total jokes stored: {results['jokes_stored']:,}")
            print(f"Processing time: {results['processing_time']:.2f} seconds")
            print(f"Sources used: {', '.join(results['sources_used'])}")
            print(f"Errors encountered: {results['errors']}")
            print("="*50)
    
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()