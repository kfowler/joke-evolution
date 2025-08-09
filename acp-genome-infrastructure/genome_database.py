#!/usr/bin/env python3
"""
High-Performance Genome Database
===============================

Optimized genome storage and retrieval system for evolutionary joke processing.
Features memory mapping, efficient SQLite operations, and concurrent access support.

Performance Features:
- Memory-mapped file storage for large genome datasets
- Optimized SQLite schema with proper indexing
- Batch operations for high-throughput processing
- Connection pooling for concurrent access
- Efficient serialization of 37D phenotype vectors
- Write-ahead logging (WAL) mode for concurrent reads/writes
"""

import sqlite3
import json
import time
import threading
import mmap
import struct
import hashlib
import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union, Any, Tuple, Iterator, BinaryIO
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import queue
from enum import Enum

# Try to use faster JSON libraries
try:
    import orjson as fast_json
    JSON_BACKEND = "orjson"
    def json_serialize(data): return fast_json.dumps(data).decode('utf-8')
    def json_deserialize(data): return fast_json.loads(data)
except ImportError:
    try:
        import ujson as fast_json
        JSON_BACKEND = "ujson"
        def json_serialize(data): return fast_json.dumps(data)
        def json_deserialize(data): return fast_json.loads(data)
    except ImportError:
        import json as fast_json
        JSON_BACKEND = "stdlib"
        def json_serialize(data): return fast_json.dumps(data)
        def json_deserialize(data): return fast_json.loads(data)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StorageBackend(Enum):
    """Available storage backends."""
    SQLITE_ONLY = "sqlite_only"
    MMAP_HYBRID = "mmap_hybrid"
    MMAP_PRIMARY = "mmap_primary"

@dataclass
class GenomeRecord:
    """Optimized genome record structure."""
    joke_id: str
    content: str
    phenotype_vector: List[float]  # 37D vector
    fitness_scores: Dict[str, float]
    generation: int
    parent_ids: List[str]
    metadata: Dict[str, Any]
    timestamp: float
    content_hash: str = field(init=False)
    
    def __post_init__(self):
        """Calculate content hash for deduplication."""
        content_bytes = (self.content + str(self.phenotype_vector)).encode('utf-8')
        self.content_hash = hashlib.sha256(content_bytes).hexdigest()[:16]

@dataclass
class QueryStats:
    """Query performance statistics."""
    query_time_ms: float
    rows_affected: int
    cache_hits: int = 0
    cache_misses: int = 0

@dataclass
class DatabaseMetrics:
    """Database performance metrics."""
    total_genomes: int
    storage_size_mb: float
    average_query_time_ms: float
    peak_queries_per_second: float
    memory_mapped_size_mb: float
    cache_hit_rate: float

class MemoryMappedGenomeStorage:
    """
    Memory-mapped file storage for ultra-fast genome access.
    Optimized for read-heavy workloads with occasional batch writes.
    """
    
    # Binary format: joke_id_len(4) + joke_id + content_len(4) + content + 37*float64 + metadata_len(4) + metadata_json
    HEADER_SIZE = 8  # Magic number + version
    RECORD_HEADER_SIZE = 16  # Record size + flags
    MAGIC_NUMBER = b'GENM'
    VERSION = 1
    
    def __init__(self, file_path: str, max_size: int = 1024 * 1024 * 1024):  # 1GB default
        """Initialize memory-mapped storage."""
        self.file_path = Path(file_path)
        self.max_size = max_size
        self.file_handle: Optional[BinaryIO] = None
        self.mmap_handle: Optional[mmap.mmap] = None
        self.write_offset = 0
        self.index = {}  # joke_id -> (offset, size)
        self._lock = threading.RLock()
        
    def __enter__(self):
        self.open()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        
    def open(self):
        """Open and initialize memory-mapped file."""
        with self._lock:
            # Create file if it doesn't exist
            if not self.file_path.exists():
                self.file_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.file_path, 'wb') as f:
                    # Write header
                    f.write(self.MAGIC_NUMBER)
                    f.write(struct.pack('<I', self.VERSION))
                    # Pre-allocate space
                    f.seek(self.max_size - 1)
                    f.write(b'\0')
            
            # Open file and create memory map
            self.file_handle = open(self.file_path, 'r+b')
            self.mmap_handle = mmap.mmap(self.file_handle.fileno(), 0)
            
            # Verify header and build index
            self._verify_header()
            self._build_index()
            
    def close(self):
        """Close memory-mapped file."""
        with self._lock:
            if self.mmap_handle:
                self.mmap_handle.close()
                self.mmap_handle = None
            if self.file_handle:
                self.file_handle.close()
                self.file_handle = None
                
    def _verify_header(self):
        """Verify file header."""
        self.mmap_handle.seek(0)
        magic = self.mmap_handle.read(4)
        version = struct.unpack('<I', self.mmap_handle.read(4))[0]
        
        if magic != self.MAGIC_NUMBER:
            raise ValueError(f"Invalid magic number in {self.file_path}")
        if version != self.VERSION:
            raise ValueError(f"Unsupported version {version} in {self.file_path}")
            
        self.write_offset = self.HEADER_SIZE
        
    def _build_index(self):
        """Build index of stored genomes."""
        self.index.clear()
        offset = self.HEADER_SIZE
        
        while offset < len(self.mmap_handle):
            self.mmap_handle.seek(offset)
            
            # Try to read record header
            try:
                header_data = self.mmap_handle.read(self.RECORD_HEADER_SIZE)
                if len(header_data) < self.RECORD_HEADER_SIZE:
                    break
                    
                record_size, flags = struct.unpack('<QQ', header_data)
                if record_size == 0:
                    break
                    
                # Read joke_id
                joke_id_len = struct.unpack('<I', self.mmap_handle.read(4))[0]
                joke_id = self.mmap_handle.read(joke_id_len).decode('utf-8')
                
                # Store in index
                self.index[joke_id] = (offset, record_size)
                offset += record_size
                
            except (struct.error, UnicodeDecodeError):
                break
                
        self.write_offset = offset
        
    def store_genome(self, genome: GenomeRecord) -> bool:
        """Store genome in memory-mapped file."""
        with self._lock:
            try:
                # Serialize data
                content_bytes = genome.content.encode('utf-8')
                vector_bytes = struct.pack('<' + 'd' * len(genome.phenotype_vector), *genome.phenotype_vector)
                metadata_bytes = json_serialize({
                    'fitness_scores': genome.fitness_scores,
                    'generation': genome.generation,
                    'parent_ids': genome.parent_ids,
                    'metadata': genome.metadata,
                    'timestamp': genome.timestamp,
                    'content_hash': genome.content_hash
                }).encode('utf-8')
                
                joke_id_bytes = genome.joke_id.encode('utf-8')
                
                # Calculate total record size
                record_size = (self.RECORD_HEADER_SIZE + 4 + len(joke_id_bytes) + 
                              4 + len(content_bytes) + len(vector_bytes) + 
                              4 + len(metadata_bytes))
                
                # Check space
                if self.write_offset + record_size > self.max_size:
                    logger.warning(f"Memory-mapped storage full: {self.write_offset + record_size} > {self.max_size}")
                    return False
                
                # Write record
                self.mmap_handle.seek(self.write_offset)
                
                # Record header
                self.mmap_handle.write(struct.pack('<QQ', record_size, 0))  # size, flags
                
                # Joke ID
                self.mmap_handle.write(struct.pack('<I', len(joke_id_bytes)))
                self.mmap_handle.write(joke_id_bytes)
                
                # Content
                self.mmap_handle.write(struct.pack('<I', len(content_bytes)))
                self.mmap_handle.write(content_bytes)
                
                # Phenotype vector
                self.mmap_handle.write(vector_bytes)
                
                # Metadata
                self.mmap_handle.write(struct.pack('<I', len(metadata_bytes)))
                self.mmap_handle.write(metadata_bytes)
                
                # Update index
                self.index[genome.joke_id] = (self.write_offset, record_size)
                self.write_offset += record_size
                
                # Flush to disk
                self.mmap_handle.flush()
                
                return True
                
            except Exception as e:
                logger.error(f"Error storing genome {genome.joke_id}: {str(e)}")
                return False
    
    def retrieve_genome(self, joke_id: str) -> Optional[GenomeRecord]:
        """Retrieve genome from memory-mapped file."""
        with self._lock:
            if joke_id not in self.index:
                return None
                
            try:
                offset, record_size = self.index[joke_id]
                self.mmap_handle.seek(offset + self.RECORD_HEADER_SIZE)
                
                # Read joke_id (verify)
                joke_id_len = struct.unpack('<I', self.mmap_handle.read(4))[0]
                stored_joke_id = self.mmap_handle.read(joke_id_len).decode('utf-8')
                
                # Read content
                content_len = struct.unpack('<I', self.mmap_handle.read(4))[0]
                content = self.mmap_handle.read(content_len).decode('utf-8')
                
                # Read phenotype vector (37 doubles)
                vector_bytes = self.mmap_handle.read(37 * 8)
                phenotype_vector = list(struct.unpack('<' + 'd' * 37, vector_bytes))
                
                # Read metadata
                metadata_len = struct.unpack('<I', self.mmap_handle.read(4))[0]
                metadata_json = self.mmap_handle.read(metadata_len).decode('utf-8')
                metadata_dict = json_deserialize(metadata_json)
                
                # Reconstruct genome record
                genome = GenomeRecord(
                    joke_id=stored_joke_id,
                    content=content,
                    phenotype_vector=phenotype_vector,
                    fitness_scores=metadata_dict['fitness_scores'],
                    generation=metadata_dict['generation'],
                    parent_ids=metadata_dict['parent_ids'],
                    metadata=metadata_dict['metadata'],
                    timestamp=metadata_dict['timestamp']
                )
                
                return genome
                
            except Exception as e:
                logger.error(f"Error retrieving genome {joke_id}: {str(e)}")
                return None

class HighPerformanceGenomeDatabase:
    """
    High-performance genome database with multiple storage backends.
    Optimized for evolutionary joke processing with concurrent access support.
    """
    
    # Optimized SQLite schema
    SCHEMA_SQL = """
    PRAGMA journal_mode=WAL;
    PRAGMA synchronous=NORMAL;
    PRAGMA cache_size=-262144;  -- 256MB cache
    PRAGMA temp_store=MEMORY;
    PRAGMA mmap_size=268435456;  -- 256MB mmap
    
    CREATE TABLE IF NOT EXISTS genomes (
        joke_id TEXT PRIMARY KEY,
        content TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        phenotype_vector BLOB NOT NULL,  -- 37 doubles = 296 bytes
        fitness_scores TEXT NOT NULL,    -- JSON
        generation INTEGER NOT NULL,
        parent_ids TEXT,                 -- JSON array
        metadata TEXT,                   -- JSON
        timestamp REAL NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    
    CREATE INDEX IF NOT EXISTS idx_generation ON genomes(generation);
    CREATE INDEX IF NOT EXISTS idx_content_hash ON genomes(content_hash);
    CREATE INDEX IF NOT EXISTS idx_timestamp ON genomes(timestamp);
    CREATE INDEX IF NOT EXISTS idx_fitness ON genomes(json_extract(fitness_scores, '$.humor'));
    
    CREATE TABLE IF NOT EXISTS evolution_stats (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        generation INTEGER NOT NULL,
        total_genomes INTEGER NOT NULL,
        average_fitness REAL NOT NULL,
        best_fitness REAL NOT NULL,
        diversity_score REAL NOT NULL,
        timestamp REAL NOT NULL
    );
    
    CREATE INDEX IF NOT EXISTS idx_evolution_generation ON evolution_stats(generation);
    """
    
    def __init__(self, 
                 db_path: str,
                 storage_backend: StorageBackend = StorageBackend.SQLITE_ONLY,
                 mmap_path: Optional[str] = None,
                 connection_pool_size: int = 8,
                 enable_write_cache: bool = True):
        """
        Initialize high-performance genome database.
        
        Args:
            db_path: SQLite database file path
            storage_backend: Storage backend type
            mmap_path: Memory-mapped file path (for hybrid/mmap backends)
            connection_pool_size: Size of connection pool for concurrent access
            enable_write_cache: Enable write caching for batch operations
        """
        self.db_path = Path(db_path)
        self.storage_backend = storage_backend
        self.mmap_path = mmap_path
        self.connection_pool_size = connection_pool_size
        self.enable_write_cache = enable_write_cache
        
        # Connection management
        self.connection_pool = queue.Queue(maxsize=connection_pool_size)
        self.pool_lock = threading.Lock()
        
        # Memory-mapped storage
        self.mmap_storage: Optional[MemoryMappedGenomeStorage] = None
        
        # Write cache for batch operations
        self.write_cache = []
        self.write_cache_size = 1000
        self.cache_lock = threading.Lock()
        
        # Performance metrics
        self.metrics = {
            'total_queries': 0,
            'total_query_time_ms': 0.0,
            'peak_qps': 0.0,
            'cache_hits': 0,
            'cache_misses': 0,
            'last_qps_calculation': time.time(),
            'queries_in_last_second': 0
        }
        
        # Initialize database
        self._initialize_database()
        self._initialize_connection_pool()
        
        # Initialize memory-mapped storage if needed
        if storage_backend in [StorageBackend.MMAP_HYBRID, StorageBackend.MMAP_PRIMARY]:
            if not mmap_path:
                mmap_path = str(self.db_path.with_suffix('.mmap'))
            self.mmap_storage = MemoryMappedGenomeStorage(mmap_path)
            self.mmap_storage.open()
            
        logger.info(f"Genome database initialized: {storage_backend.value}, {JSON_BACKEND} backend")
        
    def _initialize_database(self):
        """Initialize database schema."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(self.SCHEMA_SQL)
            
    def _initialize_connection_pool(self):
        """Initialize connection pool."""
        for _ in range(self.connection_pool_size):
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self.connection_pool.put(conn)
            
    @contextmanager
    def get_connection(self):
        """Get database connection from pool."""
        conn = self.connection_pool.get()
        try:
            yield conn
        finally:
            self.connection_pool.put(conn)
            
    def _serialize_phenotype_vector(self, vector: List[float]) -> bytes:
        """Serialize phenotype vector to binary format."""
        return struct.pack('<' + 'd' * len(vector), *vector)
    
    def _deserialize_phenotype_vector(self, data: bytes) -> List[float]:
        """Deserialize phenotype vector from binary format."""
        return list(struct.unpack('<' + 'd' * (len(data) // 8), data))
    
    def store_genome(self, genome: GenomeRecord) -> bool:
        """
        Store genome with optimized backend selection.
        
        Args:
            genome: Genome record to store
            
        Returns:
            Success status
        """
        start_time = time.perf_counter()
        
        try:
            # Store in memory-mapped storage first (if hybrid/mmap backend)
            if self.storage_backend in [StorageBackend.MMAP_HYBRID, StorageBackend.MMAP_PRIMARY]:
                if self.mmap_storage and self.mmap_storage.store_genome(genome):
                    # Only store metadata in SQLite for hybrid mode
                    if self.storage_backend == StorageBackend.MMAP_HYBRID:
                        return self._store_genome_metadata(genome)
                    else:
                        return True
            
            # Store in SQLite (full storage or fallback)
            return self._store_genome_sqlite(genome)
            
        finally:
            # Update performance metrics
            query_time = (time.perf_counter() - start_time) * 1000.0
            self.metrics['total_queries'] += 1
            self.metrics['total_query_time_ms'] += query_time
            
    def _store_genome_sqlite(self, genome: GenomeRecord) -> bool:
        """Store genome in SQLite database."""
        try:
            with self.get_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO genomes 
                    (joke_id, content, content_hash, phenotype_vector, fitness_scores,
                     generation, parent_ids, metadata, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    genome.joke_id,
                    genome.content,
                    genome.content_hash,
                    self._serialize_phenotype_vector(genome.phenotype_vector),
                    json_serialize(genome.fitness_scores),
                    genome.generation,
                    json_serialize(genome.parent_ids),
                    json_serialize(genome.metadata),
                    genome.timestamp
                ))
                conn.commit()
                return True
                
        except Exception as e:
            logger.error(f"Error storing genome {genome.joke_id}: {str(e)}")
            return False
            
    def _store_genome_metadata(self, genome: GenomeRecord) -> bool:
        """Store only genome metadata in SQLite (for hybrid mode)."""
        try:
            with self.get_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO genomes 
                    (joke_id, content, content_hash, phenotype_vector, fitness_scores,
                     generation, parent_ids, metadata, timestamp)
                    VALUES (?, '', ?, ?, ?, ?, ?, ?, ?)
                """, (
                    genome.joke_id,
                    genome.content_hash,
                    b'',  # Empty vector - stored in mmap
                    json_serialize(genome.fitness_scores),
                    genome.generation,
                    json_serialize(genome.parent_ids),
                    json_serialize(genome.metadata),
                    genome.timestamp
                ))
                conn.commit()
                return True
                
        except Exception as e:
            logger.error(f"Error storing genome metadata {genome.joke_id}: {str(e)}")
            return False
    
    def retrieve_genome(self, joke_id: str) -> Optional[GenomeRecord]:
        """
        Retrieve genome with optimized backend selection.
        
        Args:
            joke_id: Unique joke identifier
            
        Returns:
            Genome record or None if not found
        """
        start_time = time.perf_counter()
        
        try:
            # Try memory-mapped storage first
            if self.storage_backend in [StorageBackend.MMAP_HYBRID, StorageBackend.MMAP_PRIMARY]:
                if self.mmap_storage:
                    genome = self.mmap_storage.retrieve_genome(joke_id)
                    if genome:
                        self.metrics['cache_hits'] += 1
                        return genome
                    self.metrics['cache_misses'] += 1
            
            # Fallback to SQLite
            return self._retrieve_genome_sqlite(joke_id)
            
        finally:
            # Update performance metrics
            query_time = (time.perf_counter() - start_time) * 1000.0
            self.metrics['total_queries'] += 1
            self.metrics['total_query_time_ms'] += query_time
            
    def _retrieve_genome_sqlite(self, joke_id: str) -> Optional[GenomeRecord]:
        """Retrieve genome from SQLite database."""
        try:
            with self.get_connection() as conn:
                cursor = conn.execute("""
                    SELECT joke_id, content, content_hash, phenotype_vector, fitness_scores,
                           generation, parent_ids, metadata, timestamp
                    FROM genomes WHERE joke_id = ?
                """, (joke_id,))
                
                row = cursor.fetchone()
                if not row:
                    return None
                
                # Reconstruct genome record
                genome = GenomeRecord(
                    joke_id=row['joke_id'],
                    content=row['content'],
                    phenotype_vector=self._deserialize_phenotype_vector(row['phenotype_vector']),
                    fitness_scores=json_deserialize(row['fitness_scores']),
                    generation=row['generation'],
                    parent_ids=json_deserialize(row['parent_ids']) if row['parent_ids'] else [],
                    metadata=json_deserialize(row['metadata']) if row['metadata'] else {},
                    timestamp=row['timestamp']
                )
                
                return genome
                
        except Exception as e:
            logger.error(f"Error retrieving genome {joke_id}: {str(e)}")
            return None
    
    def batch_store_genomes(self, genomes: List[GenomeRecord]) -> int:
        """
        High-performance batch storage of genomes.
        
        Args:
            genomes: List of genome records to store
            
        Returns:
            Number of successfully stored genomes
        """
        start_time = time.perf_counter()
        stored_count = 0
        
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                # Prepare batch data
                batch_data = []
                for genome in genomes:
                    batch_data.append((
                        genome.joke_id,
                        genome.content,
                        genome.content_hash,
                        self._serialize_phenotype_vector(genome.phenotype_vector),
                        json_serialize(genome.fitness_scores),
                        genome.generation,
                        json_serialize(genome.parent_ids),
                        json_serialize(genome.metadata),
                        genome.timestamp
                    ))
                
                # Execute batch insert
                cursor.executemany("""
                    INSERT OR REPLACE INTO genomes 
                    (joke_id, content, content_hash, phenotype_vector, fitness_scores,
                     generation, parent_ids, metadata, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, batch_data)
                
                conn.commit()
                stored_count = len(genomes)
                
                # Also store in memory-mapped storage if available
                if self.mmap_storage:
                    for genome in genomes:
                        self.mmap_storage.store_genome(genome)
                
        except Exception as e:
            logger.error(f"Error in batch store: {str(e)}")
            
        # Performance logging
        elapsed_time = (time.perf_counter() - start_time) * 1000.0
        throughput = stored_count / (elapsed_time / 1000.0) if elapsed_time > 0 else 0
        logger.info(f"Batch stored {stored_count} genomes in {elapsed_time:.2f}ms ({throughput:.1f} genomes/sec)")
        
        return stored_count
    
    def get_generation_genomes(self, generation: int, limit: Optional[int] = None) -> List[GenomeRecord]:
        """
        Retrieve all genomes from a specific generation.
        
        Args:
            generation: Generation number
            limit: Maximum number of genomes to retrieve
            
        Returns:
            List of genome records
        """
        try:
            with self.get_connection() as conn:
                query = """
                    SELECT joke_id, content, content_hash, phenotype_vector, fitness_scores,
                           generation, parent_ids, metadata, timestamp
                    FROM genomes WHERE generation = ?
                    ORDER BY json_extract(fitness_scores, '$.humor') DESC
                """
                
                if limit:
                    query += f" LIMIT {limit}"
                
                cursor = conn.execute(query, (generation,))
                rows = cursor.fetchall()
                
                genomes = []
                for row in rows:
                    genome = GenomeRecord(
                        joke_id=row['joke_id'],
                        content=row['content'],
                        phenotype_vector=self._deserialize_phenotype_vector(row['phenotype_vector']),
                        fitness_scores=json_deserialize(row['fitness_scores']),
                        generation=row['generation'],
                        parent_ids=json_deserialize(row['parent_ids']) if row['parent_ids'] else [],
                        metadata=json_deserialize(row['metadata']) if row['metadata'] else {},
                        timestamp=row['timestamp']
                    )
                    genomes.append(genome)
                
                return genomes
                
        except Exception as e:
            logger.error(f"Error retrieving generation {generation}: {str(e)}")
            return []
    
    def get_database_metrics(self) -> DatabaseMetrics:
        """Get comprehensive database performance metrics."""
        try:
            with self.get_connection() as conn:
                cursor = conn.execute("SELECT COUNT(*) as total FROM genomes")
                total_genomes = cursor.fetchone()['total']
                
                # Database file size
                db_size_mb = self.db_path.stat().st_size / (1024 * 1024) if self.db_path.exists() else 0
                
                # Memory-mapped size
                mmap_size_mb = 0
                if self.mmap_storage and self.mmap_storage.file_path.exists():
                    mmap_size_mb = self.mmap_storage.file_path.stat().st_size / (1024 * 1024)
                
                # Calculate averages
                avg_query_time = (self.metrics['total_query_time_ms'] / self.metrics['total_queries'] 
                                 if self.metrics['total_queries'] > 0 else 0.0)
                
                cache_hit_rate = (self.metrics['cache_hits'] / 
                                 (self.metrics['cache_hits'] + self.metrics['cache_misses']) 
                                 if (self.metrics['cache_hits'] + self.metrics['cache_misses']) > 0 else 0.0)
                
                return DatabaseMetrics(
                    total_genomes=total_genomes,
                    storage_size_mb=db_size_mb + mmap_size_mb,
                    average_query_time_ms=avg_query_time,
                    peak_queries_per_second=self.metrics['peak_qps'],
                    memory_mapped_size_mb=mmap_size_mb,
                    cache_hit_rate=cache_hit_rate
                )
                
        except Exception as e:
            logger.error(f"Error getting database metrics: {str(e)}")
            return DatabaseMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    
    def close(self):
        """Close database connections and resources."""
        # Close memory-mapped storage
        if self.mmap_storage:
            self.mmap_storage.close()
            
        # Close connection pool
        while not self.connection_pool.empty():
            try:
                conn = self.connection_pool.get_nowait()
                conn.close()
            except queue.Empty:
                break


def benchmark_genome_database(num_genomes: int = 10000):
    """Benchmark the genome database with synthetic data."""
    print(f"Benchmarking Genome Database with {num_genomes} genomes...")
    
    # Test both storage backends
    backends = [StorageBackend.SQLITE_ONLY, StorageBackend.MMAP_HYBRID]
    
    for backend in backends:
        print(f"\nTesting {backend.value} backend:")
        
        # Create temporary database
        db_path = f"/tmp/genome_bench_{backend.value}.db"
        mmap_path = f"/tmp/genome_bench_{backend.value}.mmap"
        
        # Clean up previous test files
        for path in [db_path, mmap_path]:
            if os.path.exists(path):
                os.remove(path)
        
        db = HighPerformanceGenomeDatabase(
            db_path=db_path,
            storage_backend=backend,
            mmap_path=mmap_path if backend == StorageBackend.MMAP_HYBRID else None
        )
        
        # Generate test genomes
        test_genomes = []
        for i in range(num_genomes):
            genome = GenomeRecord(
                joke_id=f"test_{i:06d}",
                content=f"Test joke #{i}: Why do databases tell jokes? For better query performance!",
                phenotype_vector=[0.5 + (i % 37) * 0.01] * 37,  # Vary the vector
                fitness_scores={"humor": 0.5 + (i % 100) * 0.005, "originality": 0.6},
                generation=i // 100,
                parent_ids=[f"parent_{j}" for j in range(min(2, i))],
                metadata={"test": True, "index": i},
                timestamp=time.time()
            )
            test_genomes.append(genome)
        
        # Benchmark batch storage
        print("  Batch storage...")
        start_time = time.perf_counter()
        stored = db.batch_store_genomes(test_genomes)
        storage_time = time.perf_counter() - start_time
        
        print(f"    Stored {stored}/{num_genomes} genomes in {storage_time:.2f}s")
        print(f"    Storage throughput: {stored / storage_time:.1f} genomes/sec")
        
        # Benchmark retrieval
        print("  Random retrieval...")
        retrieval_times = []
        successful_retrievals = 0
        
        import random
        test_ids = random.sample([g.joke_id for g in test_genomes], min(1000, num_genomes))
        
        for joke_id in test_ids:
            start_time = time.perf_counter()
            genome = db.retrieve_genome(joke_id)
            retrieval_time = time.perf_counter() - start_time
            retrieval_times.append(retrieval_time * 1000.0)  # Convert to ms
            
            if genome:
                successful_retrievals += 1
        
        avg_retrieval_time = sum(retrieval_times) / len(retrieval_times)
        retrieval_throughput = 1000.0 / avg_retrieval_time  # queries per second
        
        print(f"    Retrieved {successful_retrievals}/{len(test_ids)} genomes")
        print(f"    Average retrieval time: {avg_retrieval_time:.3f}ms")
        print(f"    Retrieval throughput: {retrieval_throughput:.1f} queries/sec")
        
        # Get metrics
        metrics = db.get_database_metrics()
        print(f"    Database metrics:")
        print(f"      Total genomes: {metrics.total_genomes}")
        print(f"      Storage size: {metrics.storage_size_mb:.2f}MB")
        print(f"      Cache hit rate: {metrics.cache_hit_rate:.2%}")
        
        db.close()
        
        # Clean up
        for path in [db_path, mmap_path]:
            if os.path.exists(path):
                os.remove(path)


if __name__ == "__main__":
    benchmark_genome_database(10000)