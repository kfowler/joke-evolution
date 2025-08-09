"""
Joke Database Management System
Handles storage, retrieval, and management of jokes with metadata for evolutionary comedy system.
"""

import sqlite3
import json
import hashlib
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
import psycopg2
from psycopg2.extras import RealDictCursor
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class Joke:
    """Represents a joke with all metadata."""
    id: Optional[int] = None
    text: str = ""
    setup: str = ""
    development: str = ""
    punchline: str = ""
    source: str = ""
    source_url: str = ""
    author: str = ""
    category: str = ""
    tags: List[str] = None
    upvotes: int = 0
    downvotes: int = 0
    comments_count: int = 0
    created_at: Optional[datetime] = None
    scraped_at: Optional[datetime] = None
    cultural_markers: List[str] = None
    temporal_markers: List[str] = None
    audience_reaction: str = ""
    humor_type: str = ""
    complexity_score: float = 0.0
    uniqueness_hash: str = ""
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []
        if self.cultural_markers is None:
            self.cultural_markers = []
        if self.temporal_markers is None:
            self.temporal_markers = []
        if not self.uniqueness_hash:
            self.uniqueness_hash = self._generate_hash()
    
    def _generate_hash(self) -> str:
        """Generate unique hash for deduplication."""
        content = f"{self.text}{self.setup}{self.punchline}".lower().strip()
        return hashlib.md5(content.encode()).hexdigest()

class JokeDatabase:
    """Database interface supporting both SQLite and PostgreSQL."""
    
    def __init__(self, db_type: str = "sqlite", db_path: str = "jokes.db", **kwargs):
        self.db_type = db_type.lower()
        self.db_path = db_path
        self.connection = None
        self.kwargs = kwargs
        self._initialize_database()
    
    def _initialize_database(self):
        """Initialize database connection and create tables."""
        try:
            if self.db_type == "sqlite":
                self.connection = sqlite3.connect(self.db_path, check_same_thread=False)
                self.connection.row_factory = sqlite3.Row
            elif self.db_type == "postgresql":
                self.connection = psycopg2.connect(**self.kwargs)
                self.connection.autocommit = True
            
            self._create_tables()
            logger.info(f"Database initialized: {self.db_type}")
            
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            raise
    
    def _create_tables(self):
        """Create database tables."""
        jokes_table_sql = """
        CREATE TABLE IF NOT EXISTS jokes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            setup TEXT,
            development TEXT,
            punchline TEXT,
            source VARCHAR(255),
            source_url TEXT,
            author VARCHAR(255),
            category VARCHAR(100),
            tags TEXT,
            upvotes INTEGER DEFAULT 0,
            downvotes INTEGER DEFAULT 0,
            comments_count INTEGER DEFAULT 0,
            created_at TIMESTAMP,
            scraped_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            cultural_markers TEXT,
            temporal_markers TEXT,
            audience_reaction TEXT,
            humor_type VARCHAR(100),
            complexity_score REAL DEFAULT 0.0,
            uniqueness_hash VARCHAR(32) UNIQUE NOT NULL
        );
        """
        
        # PostgreSQL version uses SERIAL instead of AUTOINCREMENT
        if self.db_type == "postgresql":
            jokes_table_sql = jokes_table_sql.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
            jokes_table_sql = jokes_table_sql.replace("TIMESTAMP DEFAULT CURRENT_TIMESTAMP", "TIMESTAMP DEFAULT NOW()")
        
        cursor = self.connection.cursor()
        cursor.execute(jokes_table_sql)
        
        # Create indexes for performance
        indexes = [
            "CREATE INDEX IF NOT EXISTS idx_jokes_source ON jokes(source);",
            "CREATE INDEX IF NOT EXISTS idx_jokes_category ON jokes(category);",
            "CREATE INDEX IF NOT EXISTS idx_jokes_hash ON jokes(uniqueness_hash);",
            "CREATE INDEX IF NOT EXISTS idx_jokes_scraped_at ON jokes(scraped_at);"
        ]
        
        for index_sql in indexes:
            cursor.execute(index_sql)
        
        if self.db_type == "sqlite":
            self.connection.commit()
        cursor.close()
    
    def insert_joke(self, joke: Joke) -> Optional[int]:
        """Insert a joke into the database. Returns joke ID if successful."""
        try:
            cursor = self.connection.cursor()
            
            # Check for duplicates
            if self.joke_exists(joke.uniqueness_hash):
                logger.info(f"Duplicate joke found, skipping: {joke.uniqueness_hash[:8]}")
                return None
            
            sql = """
            INSERT INTO jokes (
                text, setup, development, punchline, source, source_url, author,
                category, tags, upvotes, downvotes, comments_count, created_at,
                scraped_at, cultural_markers, temporal_markers, audience_reaction,
                humor_type, complexity_score, uniqueness_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            
            values = (
                joke.text, joke.setup, joke.development, joke.punchline,
                joke.source, joke.source_url, joke.author, joke.category,
                json.dumps(joke.tags), joke.upvotes, joke.downvotes,
                joke.comments_count, joke.created_at, joke.scraped_at,
                json.dumps(joke.cultural_markers), json.dumps(joke.temporal_markers),
                joke.audience_reaction, joke.humor_type, joke.complexity_score,
                joke.uniqueness_hash
            )
            
            if self.db_type == "postgresql":
                sql = sql.replace("?", "%s")
            
            cursor.execute(sql, values)
            
            if self.db_type == "sqlite":
                joke_id = cursor.lastrowid
                self.connection.commit()
            else:
                cursor.execute("SELECT lastval();")
                joke_id = cursor.fetchone()[0]
            
            cursor.close()
            logger.info(f"Inserted joke ID: {joke_id}")
            return joke_id
            
        except Exception as e:
            logger.error(f"Error inserting joke: {e}")
            return None
    
    def joke_exists(self, uniqueness_hash: str) -> bool:
        """Check if a joke already exists in the database."""
        cursor = self.connection.cursor()
        sql = "SELECT COUNT(*) FROM jokes WHERE uniqueness_hash = ?"
        
        if self.db_type == "postgresql":
            sql = sql.replace("?", "%s")
        
        cursor.execute(sql, (uniqueness_hash,))
        count = cursor.fetchone()[0]
        cursor.close()
        return count > 0
    
    def get_joke(self, joke_id: int) -> Optional[Joke]:
        """Retrieve a joke by ID."""
        cursor = self.connection.cursor()
        sql = "SELECT * FROM jokes WHERE id = ?"
        
        if self.db_type == "postgresql":
            sql = sql.replace("?", "%s")
        
        cursor.execute(sql, (joke_id,))
        row = cursor.fetchone()
        cursor.close()
        
        if row:
            return self._row_to_joke(row)
        return None
    
    def search_jokes(self, category: str = None, source: str = None, 
                    tags: List[str] = None, limit: int = 100) -> List[Joke]:
        """Search jokes by various criteria."""
        cursor = self.connection.cursor()
        conditions = []
        params = []
        
        if category:
            conditions.append("category = ?")
            params.append(category)
        
        if source:
            conditions.append("source = ?")
            params.append(source)
        
        if tags:
            for tag in tags:
                conditions.append("tags LIKE ?")
                params.append(f"%{tag}%")
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        sql = f"SELECT * FROM jokes WHERE {where_clause} ORDER BY scraped_at DESC LIMIT ?"
        params.append(limit)
        
        if self.db_type == "postgresql":
            sql = sql.replace("?", "%s")
        
        cursor.execute(sql, params)
        rows = cursor.fetchall()
        cursor.close()
        
        return [self._row_to_joke(row) for row in rows]
    
    def get_random_jokes(self, count: int = 10) -> List[Joke]:
        """Get random jokes from the database."""
        cursor = self.connection.cursor()
        
        if self.db_type == "sqlite":
            sql = "SELECT * FROM jokes ORDER BY RANDOM() LIMIT ?"
        else:
            sql = "SELECT * FROM jokes ORDER BY RANDOM() LIMIT %s"
        
        cursor.execute(sql, (count,))
        rows = cursor.fetchall()
        cursor.close()
        
        return [self._row_to_joke(row) for row in rows]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics."""
        cursor = self.connection.cursor()
        
        stats = {}
        
        # Total jokes
        cursor.execute("SELECT COUNT(*) FROM jokes")
        stats['total_jokes'] = cursor.fetchone()[0]
        
        # Jokes by source
        cursor.execute("SELECT source, COUNT(*) FROM jokes GROUP BY source ORDER BY COUNT(*) DESC")
        stats['jokes_by_source'] = dict(cursor.fetchall())
        
        # Jokes by category
        cursor.execute("SELECT category, COUNT(*) FROM jokes WHERE category IS NOT NULL GROUP BY category ORDER BY COUNT(*) DESC")
        stats['jokes_by_category'] = dict(cursor.fetchall())
        
        # Recent activity
        cursor.execute("SELECT DATE(scraped_at) as date, COUNT(*) FROM jokes GROUP BY DATE(scraped_at) ORDER BY date DESC LIMIT 7")
        stats['recent_activity'] = dict(cursor.fetchall())
        
        cursor.close()
        return stats
    
    def _row_to_joke(self, row) -> Joke:
        """Convert database row to Joke object."""
        return Joke(
            id=row['id'],
            text=row['text'],
            setup=row['setup'] or "",
            development=row['development'] or "",
            punchline=row['punchline'] or "",
            source=row['source'] or "",
            source_url=row['source_url'] or "",
            author=row['author'] or "",
            category=row['category'] or "",
            tags=json.loads(row['tags']) if row['tags'] else [],
            upvotes=row['upvotes'],
            downvotes=row['downvotes'],
            comments_count=row['comments_count'],
            created_at=row['created_at'],
            scraped_at=row['scraped_at'],
            cultural_markers=json.loads(row['cultural_markers']) if row['cultural_markers'] else [],
            temporal_markers=json.loads(row['temporal_markers']) if row['temporal_markers'] else [],
            audience_reaction=row['audience_reaction'] or "",
            humor_type=row['humor_type'] or "",
            complexity_score=row['complexity_score'],
            uniqueness_hash=row['uniqueness_hash']
        )
    
    def bulk_insert_jokes(self, jokes: List[Joke]) -> int:
        """Insert multiple jokes efficiently."""
        inserted_count = 0
        cursor = self.connection.cursor()
        
        for joke in jokes:
            if not self.joke_exists(joke.uniqueness_hash):
                if self.insert_joke(joke):
                    inserted_count += 1
        
        cursor.close()
        logger.info(f"Bulk inserted {inserted_count} jokes")
        return inserted_count
    
    def close(self):
        """Close database connection."""
        if self.connection:
            self.connection.close()
            logger.info("Database connection closed")

# Example usage and testing
if __name__ == "__main__":
    # Initialize database
    db = JokeDatabase()
    
    # Create sample joke
    sample_joke = Joke(
        text="Why don't scientists trust atoms? Because they make up everything!",
        setup="Why don't scientists trust atoms?",
        punchline="Because they make up everything!",
        source="test",
        category="science",
        tags=["science", "atoms", "wordplay"],
        humor_type="pun"
    )
    
    # Insert joke
    joke_id = db.insert_joke(sample_joke)
    print(f"Inserted joke with ID: {joke_id}")
    
    # Get statistics
    stats = db.get_statistics()
    print(f"Database stats: {stats}")
    
    # Close database
    db.close()