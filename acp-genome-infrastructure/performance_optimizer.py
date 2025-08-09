#!/usr/bin/env python3
"""
High-Performance System Optimizer
=================================

Advanced performance monitoring, profiling, and optimization tools for 
evolutionary joke processing infrastructure. Provides real-time system
analysis, bottleneck detection, and automated optimization suggestions.

Performance Features:
- Real-time CPU, memory, and I/O monitoring
- Advanced profiling with line-level granularity
- Bottleneck detection and analysis
- Automated optimization recommendations
- Performance regression detection
- Resource usage prediction
- System health monitoring
"""

import time
import threading
import psutil
import resource
import gc
import traceback
import sys
import os
import json
import logging
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any, Tuple, Iterator
from pathlib import Path
from collections import deque, defaultdict
from enum import Enum
import numpy as np
import sqlite3

# Profiling imports
try:
    import cProfile
    import pstats
    import io
    PROFILING_AVAILABLE = True
except ImportError:
    PROFILING_AVAILABLE = False

# Memory profiling
try:
    import psutil
    import resource
    MEMORY_PROFILING_AVAILABLE = True
except ImportError:
    MEMORY_PROFILING_AVAILABLE = False

# Line profiling (optional)
try:
    import line_profiler
    LINE_PROFILER_AVAILABLE = True
except ImportError:
    LINE_PROFILER_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PerformanceLevel(Enum):
    """Performance classification levels."""
    EXCELLENT = "excellent"
    GOOD = "good" 
    FAIR = "fair"
    POOR = "poor"
    CRITICAL = "critical"

class BottleneckType(Enum):
    """Types of performance bottlenecks."""
    CPU_BOUND = "cpu_bound"
    MEMORY_BOUND = "memory_bound"
    IO_BOUND = "io_bound"
    NETWORK_BOUND = "network_bound"
    LOCK_CONTENTION = "lock_contention"
    CACHE_MISS = "cache_miss"
    ALGORITHM_INEFFICIENCY = "algorithm_inefficiency"

@dataclass
class SystemMetrics:
    """System performance metrics snapshot."""
    timestamp: float
    cpu_percent: float
    cpu_cores_usage: List[float]
    memory_percent: float
    memory_used_mb: float
    memory_available_mb: float
    disk_io_read_mb_per_sec: float
    disk_io_write_mb_per_sec: float
    network_sent_mb_per_sec: float
    network_recv_mb_per_sec: float
    load_average: Tuple[float, float, float]
    process_count: int
    thread_count: int
    file_descriptors: int

@dataclass
class PerformanceProfile:
    """Performance profile for a specific operation."""
    operation_name: str
    execution_time_ms: float
    cpu_time_ms: float
    memory_peak_mb: float
    memory_delta_mb: float
    function_calls: Dict[str, int]
    hotspots: List[Tuple[str, float]]  # (function, time_percent)
    bottleneck_type: Optional[BottleneckType]
    optimization_suggestions: List[str]

@dataclass
class PerformanceBaseline:
    """Performance baseline for comparison."""
    operation_name: str
    baseline_time_ms: float
    baseline_memory_mb: float
    baseline_cpu_percent: float
    created_at: float
    sample_count: int

@dataclass
class OptimizationRecommendation:
    """Optimization recommendation."""
    category: str
    priority: int  # 1-5, 5 being highest
    description: str
    expected_improvement: float  # Expected % improvement
    implementation_effort: str  # "low", "medium", "high"
    code_location: Optional[str]

class PerformanceMonitor:
    """Real-time performance monitoring system."""
    
    def __init__(self, 
                 sampling_interval: float = 0.5,
                 history_size: int = 3600,  # 30 minutes at 0.5s intervals
                 enable_detailed_monitoring: bool = True):
        """
        Initialize performance monitor.
        
        Args:
            sampling_interval: Seconds between samples
            history_size: Number of historical samples to keep
            enable_detailed_monitoring: Enable detailed process monitoring
        """
        self.sampling_interval = sampling_interval
        self.history_size = history_size
        self.enable_detailed_monitoring = enable_detailed_monitoring
        
        # Monitoring state
        self.is_monitoring = False
        self.monitor_thread = None
        self._lock = threading.RLock()
        
        # Historical data
        self.metrics_history = deque(maxlen=history_size)
        self.process = psutil.Process()
        
        # Performance baselines
        self.baselines: Dict[str, PerformanceBaseline] = {}
        
        # Alerts and thresholds
        self.cpu_threshold = 80.0  # %
        self.memory_threshold = 80.0  # %
        self.response_time_threshold_ms = 1000.0
        
        # I/O counters for rate calculation
        self._last_disk_io = None
        self._last_network_io = None
        self._last_sample_time = None
        
    def start_monitoring(self):
        """Start background performance monitoring."""
        with self._lock:
            if not self.is_monitoring:
                self.is_monitoring = True
                self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
                self.monitor_thread.start()
                logger.info("Performance monitoring started")
    
    def stop_monitoring(self):
        """Stop performance monitoring."""
        with self._lock:
            if self.is_monitoring:
                self.is_monitoring = False
                if self.monitor_thread:
                    self.monitor_thread.join(timeout=2.0)
                logger.info("Performance monitoring stopped")
    
    def _monitor_loop(self):
        """Main monitoring loop."""
        while self.is_monitoring:
            try:
                metrics = self._collect_metrics()
                
                with self._lock:
                    self.metrics_history.append(metrics)
                
                # Check for performance alerts
                self._check_performance_alerts(metrics)
                
                time.sleep(self.sampling_interval)
                
            except Exception as e:
                logger.warning(f"Error in performance monitoring: {str(e)}")
                time.sleep(self.sampling_interval)
    
    def _collect_metrics(self) -> SystemMetrics:
        """Collect current system metrics."""
        current_time = time.time()
        
        # CPU metrics
        cpu_percent = psutil.cpu_percent(interval=None)
        cpu_cores = psutil.cpu_percent(interval=None, percpu=True)
        
        # Memory metrics
        memory_info = psutil.virtual_memory()
        
        # I/O metrics with rate calculation
        disk_io = psutil.disk_io_counters()
        network_io = psutil.net_io_counters()
        
        disk_read_rate = 0.0
        disk_write_rate = 0.0
        network_sent_rate = 0.0
        network_recv_rate = 0.0
        
        if self._last_disk_io and self._last_sample_time:
            time_delta = current_time - self._last_sample_time
            if time_delta > 0:
                # Calculate rates in MB/s
                disk_read_rate = (disk_io.read_bytes - self._last_disk_io.read_bytes) / time_delta / (1024 * 1024)
                disk_write_rate = (disk_io.write_bytes - self._last_disk_io.write_bytes) / time_delta / (1024 * 1024)
                network_sent_rate = (network_io.bytes_sent - self._last_network_io.bytes_sent) / time_delta / (1024 * 1024)
                network_recv_rate = (network_io.bytes_recv - self._last_network_io.bytes_recv) / time_delta / (1024 * 1024)
        
        # Update for next iteration
        self._last_disk_io = disk_io
        self._last_network_io = network_io
        self._last_sample_time = current_time
        
        # System load and process counts
        load_avg = os.getloadavg() if hasattr(os, 'getloadavg') else (0.0, 0.0, 0.0)
        
        # Process information
        if self.enable_detailed_monitoring:
            try:
                process_count = len(psutil.pids())
                thread_count = self.process.num_threads()
                
                # File descriptors (Unix only)
                try:
                    fd_count = self.process.num_fds()
                except (AttributeError, psutil.AccessDenied):
                    fd_count = 0
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                process_count = 0
                thread_count = 0
                fd_count = 0
        else:
            process_count = 0
            thread_count = 0
            fd_count = 0
        
        return SystemMetrics(
            timestamp=current_time,
            cpu_percent=cpu_percent,
            cpu_cores_usage=cpu_cores,
            memory_percent=memory_info.percent,
            memory_used_mb=memory_info.used / (1024 * 1024),
            memory_available_mb=memory_info.available / (1024 * 1024),
            disk_io_read_mb_per_sec=disk_read_rate,
            disk_io_write_mb_per_sec=disk_write_rate,
            network_sent_mb_per_sec=network_sent_rate,
            network_recv_mb_per_sec=network_recv_rate,
            load_average=load_avg,
            process_count=process_count,
            thread_count=thread_count,
            file_descriptors=fd_count
        )
    
    def _check_performance_alerts(self, metrics: SystemMetrics):
        """Check for performance alerts and warnings."""
        if metrics.cpu_percent > self.cpu_threshold:
            logger.warning(f"High CPU usage detected: {metrics.cpu_percent:.1f}%")
        
        if metrics.memory_percent > self.memory_threshold:
            logger.warning(f"High memory usage detected: {metrics.memory_percent:.1f}%")
        
        # Check for rapid memory growth
        if len(self.metrics_history) >= 10:
            recent_memory = [m.memory_used_mb for m in list(self.metrics_history)[-10:]]
            if len(recent_memory) >= 2:
                memory_growth_rate = (recent_memory[-1] - recent_memory[0]) / len(recent_memory)
                if memory_growth_rate > 50:  # 50MB per sample
                    logger.warning(f"Rapid memory growth detected: {memory_growth_rate:.1f}MB/sample")
    
    def get_current_metrics(self) -> Optional[SystemMetrics]:
        """Get the most recent metrics."""
        with self._lock:
            return self.metrics_history[-1] if self.metrics_history else None
    
    def get_metrics_summary(self, window_minutes: int = 5) -> Dict[str, float]:
        """Get performance metrics summary over a time window."""
        with self._lock:
            if not self.metrics_history:
                return {}
            
            # Calculate samples in window
            samples_in_window = min(int(window_minutes * 60 / self.sampling_interval), len(self.metrics_history))
            recent_metrics = list(self.metrics_history)[-samples_in_window:]
            
            if not recent_metrics:
                return {}
            
            return {
                'avg_cpu_percent': np.mean([m.cpu_percent for m in recent_metrics]),
                'max_cpu_percent': max([m.cpu_percent for m in recent_metrics]),
                'avg_memory_percent': np.mean([m.memory_percent for m in recent_metrics]),
                'max_memory_percent': max([m.memory_percent for m in recent_metrics]),
                'avg_memory_used_mb': np.mean([m.memory_used_mb for m in recent_metrics]),
                'peak_memory_used_mb': max([m.memory_used_mb for m in recent_metrics]),
                'total_disk_read_mb': sum([m.disk_io_read_mb_per_sec * self.sampling_interval for m in recent_metrics]),
                'total_disk_write_mb': sum([m.disk_io_write_mb_per_sec * self.sampling_interval for m in recent_metrics]),
                'avg_load_1min': np.mean([m.load_average[0] for m in recent_metrics]),
                'sample_count': len(recent_metrics),
                'window_minutes': window_minutes
            }

class PerformanceProfiler:
    """Advanced performance profiler with hotspot detection."""
    
    def __init__(self, 
                 enable_line_profiling: bool = False,
                 profile_memory: bool = True,
                 profile_cpu: bool = True):
        """
        Initialize performance profiler.
        
        Args:
            enable_line_profiling: Enable line-by-line profiling (requires line_profiler)
            profile_memory: Enable memory profiling
            profile_cpu: Enable CPU profiling
        """
        self.enable_line_profiling = enable_line_profiling and LINE_PROFILER_AVAILABLE
        self.profile_memory = profile_memory and MEMORY_PROFILING_AVAILABLE
        self.profile_cpu = profile_cpu and PROFILING_AVAILABLE
        
        self.active_profiles = {}
        self._lock = threading.Lock()
        
    @contextmanager
    def profile_operation(self, operation_name: str):
        """Context manager for profiling operations."""
        profile_data = {
            'start_time': time.perf_counter(),
            'start_cpu_time': time.process_time(),
            'start_memory': 0,
            'profiler': None
        }
        
        # Initialize memory tracking
        if self.profile_memory:
            try:
                process = psutil.Process()
                profile_data['start_memory'] = process.memory_info().rss / (1024 * 1024)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                profile_data['start_memory'] = 0
        
        # Initialize CPU profiler
        if self.profile_cpu:
            profile_data['profiler'] = cProfile.Profile()
            profile_data['profiler'].enable()
        
        try:
            yield profile_data
        finally:
            # Finalize profiling
            end_time = time.perf_counter()
            end_cpu_time = time.process_time()
            end_memory = 0
            
            if self.profile_cpu and profile_data['profiler']:
                profile_data['profiler'].disable()
            
            if self.profile_memory:
                try:
                    process = psutil.Process()
                    end_memory = process.memory_info().rss / (1024 * 1024)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    end_memory = profile_data['start_memory']
            
            # Create performance profile
            performance_profile = self._create_profile(
                operation_name,
                profile_data,
                end_time,
                end_cpu_time,
                end_memory
            )
            
            with self._lock:
                self.active_profiles[operation_name] = performance_profile
    
    def _create_profile(self, 
                       operation_name: str,
                       profile_data: Dict,
                       end_time: float,
                       end_cpu_time: float,
                       end_memory: float) -> PerformanceProfile:
        """Create performance profile from collected data."""
        
        execution_time_ms = (end_time - profile_data['start_time']) * 1000.0
        cpu_time_ms = (end_cpu_time - profile_data['start_cpu_time']) * 1000.0
        memory_delta_mb = end_memory - profile_data['start_memory']
        memory_peak_mb = max(end_memory, profile_data['start_memory'])
        
        # Analyze profiler data
        function_calls = {}
        hotspots = []
        bottleneck_type = None
        
        if self.profile_cpu and profile_data['profiler']:
            # Analyze CPU profiler results
            s = io.StringIO()
            ps = pstats.Stats(profile_data['profiler'], stream=s)
            ps.sort_stats('cumulative')
            
            # Get function call counts
            for (filename, line, function), (cc, nc, tt, ct) in ps.stats.items():
                func_name = f"{filename}:{function}"
                function_calls[func_name] = nc
            
            # Get hotspots (top time consumers)
            ps.sort_stats('tottime')
            stats_items = list(ps.stats.items())[:10]  # Top 10
            total_time = sum(stat[1][3] for stat in stats_items) if stats_items else 1.0
            
            for (filename, line, function), (cc, nc, tt, ct) in stats_items:
                if total_time > 0:
                    time_percent = (tt / total_time) * 100.0
                    hotspots.append((f"{function} ({filename}:{line})", time_percent))
        
        # Determine bottleneck type
        if execution_time_ms > 0:
            cpu_efficiency = (cpu_time_ms / execution_time_ms) * 100.0
            
            if cpu_efficiency > 90:
                bottleneck_type = BottleneckType.CPU_BOUND
            elif memory_delta_mb > 100:  # 100MB allocation
                bottleneck_type = BottleneckType.MEMORY_BOUND
            elif cpu_efficiency < 30:
                bottleneck_type = BottleneckType.IO_BOUND
            else:
                bottleneck_type = BottleneckType.ALGORITHM_INEFFICIENCY
        
        # Generate optimization suggestions
        optimization_suggestions = self._generate_optimization_suggestions(
            execution_time_ms, cpu_time_ms, memory_delta_mb, bottleneck_type, hotspots
        )
        
        return PerformanceProfile(
            operation_name=operation_name,
            execution_time_ms=execution_time_ms,
            cpu_time_ms=cpu_time_ms,
            memory_peak_mb=memory_peak_mb,
            memory_delta_mb=memory_delta_mb,
            function_calls=function_calls,
            hotspots=hotspots,
            bottleneck_type=bottleneck_type,
            optimization_suggestions=optimization_suggestions
        )
    
    def _generate_optimization_suggestions(self,
                                         execution_time_ms: float,
                                         cpu_time_ms: float,
                                         memory_delta_mb: float,
                                         bottleneck_type: Optional[BottleneckType],
                                         hotspots: List[Tuple[str, float]]) -> List[str]:
        """Generate optimization suggestions based on profile data."""
        suggestions = []
        
        if bottleneck_type == BottleneckType.CPU_BOUND:
            suggestions.append("Consider parallelizing CPU-intensive operations")
            suggestions.append("Look into vectorization and SIMD optimizations")
            if len(hotspots) > 0:
                top_hotspot = hotspots[0][0]
                suggestions.append(f"Optimize hotspot function: {top_hotspot}")
        
        elif bottleneck_type == BottleneckType.MEMORY_BOUND:
            suggestions.append("Consider memory optimization techniques")
            suggestions.append("Review data structures for memory efficiency")
            if memory_delta_mb > 500:
                suggestions.append("Investigate potential memory leaks")
        
        elif bottleneck_type == BottleneckType.IO_BOUND:
            suggestions.append("Consider asynchronous I/O operations")
            suggestions.append("Implement caching to reduce I/O operations")
            suggestions.append("Review database query efficiency")
        
        if execution_time_ms > 1000:
            suggestions.append("Consider breaking operation into smaller chunks")
            suggestions.append("Implement progress indicators for long operations")
        
        if len(hotspots) > 3:
            suggestions.append("Multiple hotspots detected - consider algorithmic optimization")
        
        return suggestions
    
    def get_profile(self, operation_name: str) -> Optional[PerformanceProfile]:
        """Get performance profile for an operation."""
        with self._lock:
            return self.active_profiles.get(operation_name)
    
    def get_all_profiles(self) -> Dict[str, PerformanceProfile]:
        """Get all performance profiles."""
        with self._lock:
            return self.active_profiles.copy()

class PerformanceOptimizer:
    """Comprehensive performance optimization system."""
    
    def __init__(self, 
                 monitor: Optional[PerformanceMonitor] = None,
                 profiler: Optional[PerformanceProfiler] = None,
                 baseline_db_path: Optional[str] = None):
        """
        Initialize performance optimizer.
        
        Args:
            monitor: Performance monitor instance
            profiler: Performance profiler instance
            baseline_db_path: Path for baseline storage database
        """
        self.monitor = monitor or PerformanceMonitor()
        self.profiler = profiler or PerformanceProfiler()
        
        # Baseline storage
        self.baseline_db_path = baseline_db_path or "/tmp/performance_baselines.db"
        self._init_baseline_db()
        
        # Optimization history
        self.optimization_history = []
        self._lock = threading.Lock()
        
    def _init_baseline_db(self):
        """Initialize baseline storage database."""
        try:
            with sqlite3.connect(self.baseline_db_path) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS baselines (
                        operation_name TEXT PRIMARY KEY,
                        baseline_time_ms REAL NOT NULL,
                        baseline_memory_mb REAL NOT NULL,
                        baseline_cpu_percent REAL NOT NULL,
                        created_at REAL NOT NULL,
                        sample_count INTEGER NOT NULL
                    )
                """)
        except Exception as e:
            logger.error(f"Error initializing baseline database: {str(e)}")
    
    @contextmanager
    def optimize_operation(self, operation_name: str):
        """Context manager for operation optimization."""
        # Start monitoring if not already running
        was_monitoring = self.monitor.is_monitoring
        if not was_monitoring:
            self.monitor.start_monitoring()
        
        try:
            with self.profiler.profile_operation(operation_name):
                yield
        finally:
            if not was_monitoring:
                self.monitor.stop_monitoring()
            
            # Analyze performance and generate recommendations
            self._analyze_and_recommend(operation_name)
    
    def _analyze_and_recommend(self, operation_name: str):
        """Analyze performance and generate recommendations."""
        profile = self.profiler.get_profile(operation_name)
        if not profile:
            return
        
        # Compare against baseline if available
        baseline = self._get_baseline(operation_name)
        recommendations = []
        
        if baseline:
            # Performance regression detection
            time_regression = ((profile.execution_time_ms - baseline.baseline_time_ms) / 
                              baseline.baseline_time_ms) * 100.0
            memory_regression = ((profile.memory_peak_mb - baseline.baseline_memory_mb) / 
                                baseline.baseline_memory_mb) * 100.0
            
            if time_regression > 20:  # 20% slower
                recommendations.append(
                    OptimizationRecommendation(
                        category="performance_regression",
                        priority=4,
                        description=f"Execution time increased by {time_regression:.1f}% compared to baseline",
                        expected_improvement=time_regression,
                        implementation_effort="medium"
                    )
                )
            
            if memory_regression > 30:  # 30% more memory
                recommendations.append(
                    OptimizationRecommendation(
                        category="memory_regression",
                        priority=3,
                        description=f"Memory usage increased by {memory_regression:.1f}% compared to baseline",
                        expected_improvement=memory_regression,
                        implementation_effort="low"
                    )
                )
        
        # Add profile-based recommendations
        for suggestion in profile.optimization_suggestions:
            recommendations.append(
                OptimizationRecommendation(
                    category="profile_analysis",
                    priority=2,
                    description=suggestion,
                    expected_improvement=15.0,  # Estimated
                    implementation_effort="medium"
                )
            )
        
        # Store recommendations
        with self._lock:
            self.optimization_history.append({
                'operation_name': operation_name,
                'timestamp': time.time(),
                'profile': profile,
                'recommendations': recommendations
            })
        
        # Log important recommendations
        high_priority_recs = [r for r in recommendations if r.priority >= 3]
        if high_priority_recs:
            logger.info(f"High-priority optimizations for {operation_name}:")
            for rec in high_priority_recs:
                logger.info(f"  - {rec.description}")
    
    def set_baseline(self, operation_name: str, profile: PerformanceProfile):
        """Set performance baseline for an operation."""
        try:
            with sqlite3.connect(self.baseline_db_path) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO baselines 
                    (operation_name, baseline_time_ms, baseline_memory_mb, baseline_cpu_percent, 
                     created_at, sample_count)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    operation_name,
                    profile.execution_time_ms,
                    profile.memory_peak_mb,
                    (profile.cpu_time_ms / profile.execution_time_ms) * 100.0 if profile.execution_time_ms > 0 else 0.0,
                    time.time(),
                    1
                ))
                
            logger.info(f"Baseline set for {operation_name}: {profile.execution_time_ms:.1f}ms")
            
        except Exception as e:
            logger.error(f"Error setting baseline: {str(e)}")
    
    def _get_baseline(self, operation_name: str) -> Optional[PerformanceBaseline]:
        """Get performance baseline for an operation."""
        try:
            with sqlite3.connect(self.baseline_db_path) as conn:
                cursor = conn.execute("""
                    SELECT * FROM baselines WHERE operation_name = ?
                """, (operation_name,))
                
                row = cursor.fetchone()
                if row:
                    return PerformanceBaseline(
                        operation_name=row[0],
                        baseline_time_ms=row[1],
                        baseline_memory_mb=row[2],
                        baseline_cpu_percent=row[3],
                        created_at=row[4],
                        sample_count=row[5]
                    )
                    
        except Exception as e:
            logger.error(f"Error getting baseline: {str(e)}")
        
        return None
    
    def get_optimization_report(self) -> Dict[str, Any]:
        """Get comprehensive optimization report."""
        with self._lock:
            if not self.optimization_history:
                return {"message": "No optimization data available"}
            
            # Aggregate recommendations by category
            recommendations_by_category = defaultdict(list)
            for entry in self.optimization_history:
                for rec in entry['recommendations']:
                    recommendations_by_category[rec.category].append(rec)
            
            # Calculate performance trends
            recent_profiles = [entry['profile'] for entry in self.optimization_history[-10:]]
            
            return {
                'total_operations_analyzed': len(self.optimization_history),
                'recent_performance_trends': {
                    'avg_execution_time_ms': np.mean([p.execution_time_ms for p in recent_profiles]),
                    'avg_memory_usage_mb': np.mean([p.memory_peak_mb for p in recent_profiles]),
                    'common_bottlenecks': [p.bottleneck_type.value for p in recent_profiles if p.bottleneck_type]
                },
                'recommendations_by_category': {
                    category: {
                        'count': len(recs),
                        'avg_priority': np.mean([r.priority for r in recs]),
                        'sample_descriptions': [r.description for r in recs[:3]]
                    }
                    for category, recs in recommendations_by_category.items()
                },
                'system_health': self.monitor.get_metrics_summary() if self.monitor.metrics_history else {},
                'timestamp': time.time()
            }
    
    def start_continuous_monitoring(self):
        """Start continuous performance monitoring."""
        self.monitor.start_monitoring()
        logger.info("Continuous performance monitoring started")
    
    def stop_continuous_monitoring(self):
        """Stop continuous performance monitoring."""
        self.monitor.stop_monitoring()
        logger.info("Continuous performance monitoring stopped")


def benchmark_performance_optimizer():
    """Benchmark the performance optimization system."""
    print("Benchmarking Performance Optimization System...")
    
    # Initialize optimizer
    optimizer = PerformanceOptimizer()
    optimizer.start_continuous_monitoring()
    
    try:
        # Simulate different types of operations
        
        # CPU-intensive operation
        print("\nTesting CPU-intensive operation...")
        with optimizer.optimize_operation("cpu_intensive_test"):
            # Simulate CPU work
            result = 0
            for i in range(1000000):
                result += i * i
        
        # Memory-intensive operation  
        print("Testing memory-intensive operation...")
        with optimizer.optimize_operation("memory_intensive_test"):
            # Simulate memory allocation
            large_data = []
            for i in range(100000):
                large_data.append([i] * 100)
            del large_data
        
        # I/O-intensive operation simulation
        print("Testing I/O simulation...")
        with optimizer.optimize_operation("io_intensive_test"):
            # Simulate I/O with sleep
            time.sleep(0.1)
            # Some file operations
            temp_file = "/tmp/perf_test.tmp"
            with open(temp_file, 'w') as f:
                for i in range(10000):
                    f.write(f"Line {i}\n")
            
            if os.path.exists(temp_file):
                os.remove(temp_file)
        
        # Wait a moment for analysis
        time.sleep(1.0)
        
        # Get optimization report
        report = optimizer.get_optimization_report()
        
        print("\nOptimization Report:")
        print(f"Operations analyzed: {report.get('total_operations_analyzed', 0)}")
        
        trends = report.get('recent_performance_trends', {})
        if trends:
            print(f"Average execution time: {trends.get('avg_execution_time_ms', 0):.2f}ms")
            print(f"Average memory usage: {trends.get('avg_memory_usage_mb', 0):.2f}MB")
            
            bottlenecks = trends.get('common_bottlenecks', [])
            if bottlenecks:
                print(f"Common bottlenecks: {', '.join(set(bottlenecks))}")
        
        recommendations = report.get('recommendations_by_category', {})
        if recommendations:
            print("\nOptimization Recommendations:")
            for category, data in recommendations.items():
                print(f"  {category}: {data['count']} recommendations, avg priority {data['avg_priority']:.1f}")
                for desc in data['sample_descriptions']:
                    print(f"    - {desc}")
        
        # Show system health
        system_health = report.get('system_health', {})
        if system_health:
            print(f"\nSystem Health (last 5 minutes):")
            print(f"  Average CPU: {system_health.get('avg_cpu_percent', 0):.1f}%")
            print(f"  Peak CPU: {system_health.get('max_cpu_percent', 0):.1f}%")
            print(f"  Average Memory: {system_health.get('avg_memory_used_mb', 0):.1f}MB")
            print(f"  Peak Memory: {system_health.get('peak_memory_used_mb', 0):.1f}MB")
        
        # Set baselines for future comparison
        profiles = optimizer.profiler.get_all_profiles()
        for name, profile in profiles.items():
            optimizer.set_baseline(name, profile)
            print(f"Baseline set for {name}: {profile.execution_time_ms:.2f}ms")
        
    finally:
        optimizer.stop_continuous_monitoring()


if __name__ == "__main__":
    benchmark_performance_optimizer()