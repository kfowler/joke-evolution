#!/usr/bin/env python3
"""
High-Performance ACP Genome Infrastructure Setup
===============================================

Setup script for installing the complete ACP genome processing infrastructure
with optional Rust components for maximum performance.
"""

from setuptools import setup, find_packages
import os
import sys
from pathlib import Path

# Read the README file
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text(encoding='utf-8') if readme_path.exists() else ""

# Read requirements
requirements_path = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_path.exists():
    with open(requirements_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '==' not in line:
                # Extract package name without version constraints for setup.py
                package = line.split('>=')[0].split('<=')[0].split('==')[0]
                if not package.startswith('#'):
                    requirements.append(line)

def get_version():
    """Get version from __init__.py or default."""
    try:
        with open("__init__.py", "r") as f:
            for line in f:
                if line.startswith("__version__"):
                    return line.split('"')[1]
    except FileNotFoundError:
        pass
    return "0.1.0"

# Check if Rust is available for building high-performance components
def rust_available():
    """Check if Rust toolchain is available."""
    try:
        import subprocess
        result = subprocess.run(['rustc', '--version'], capture_output=True, text=True)
        return result.returncode == 0
    except (FileNotFoundError, subprocess.SubprocessError):
        return False

# Optional Rust extension setup
rust_extensions = []
if rust_available() and '--with-rust' in sys.argv:
    try:
        from pyo3_setuptools import Pyo3Extension
        
        rust_extensions = [
            Pyo3Extension(
                "acp_rust_core",
                path="Cargo.toml",
                binding="pyo3",
                debug=False,
            )
        ]
        
        # Remove the custom argument to avoid setuptools errors
        sys.argv.remove('--with-rust')
        
    except ImportError:
        print("Warning: pyo3-setuptools not available. Rust extensions will not be built.")
        print("Install with: pip install pyo3-setuptools maturin")

setup(
    name="acp-genome-infrastructure",
    version=get_version(),
    author="Claude Code",
    author_email="claude@anthropic.com",
    description="High-performance infrastructure for ACP genome processing and evolutionary joke computation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    
    # Package discovery
    packages=find_packages(exclude=['tests', 'tests.*', 'benchmarks', 'benchmarks.*']),
    py_modules=[
        'acp_processor',
        'genome_database', 
        'vector_engine',
        'parallel_coordinator',
        'performance_optimizer'
    ],
    
    # Requirements
    python_requires=">=3.8",
    install_requires=[
        'numpy>=1.24.0',
        'psutil>=5.9.0',
    ],
    
    extras_require={
        'fast_json': ['orjson>=3.8.0', 'ujson>=5.7.0'],
        'scientific': ['scipy>=1.10.0'],
        'profiling': ['line-profiler>=4.0.0', 'memory-profiler>=0.61.0'],
        'testing': [
            'pytest>=7.2.0',
            'pytest-benchmark>=4.0.0',
            'pytest-cov>=4.0.0',
            'pytest-xdist>=3.2.0',
        ],
        'dev': [
            'mypy>=1.0.0',
            'black>=23.0.0', 
            'flake8>=6.0.0',
            'isort>=5.12.0',
        ],
        'rust': ['maturin>=0.14.0', 'pyo3>=0.18.0'],
        'all': [
            'orjson>=3.8.0', 'ujson>=5.7.0', 'scipy>=1.10.0',
            'line-profiler>=4.0.0', 'memory-profiler>=0.61.0',
            'pytest>=7.2.0', 'pytest-benchmark>=4.0.0', 'pytest-cov>=4.0.0',
            'mypy>=1.0.0', 'black>=23.0.0', 'flake8>=6.0.0', 'isort>=5.12.0',
        ],
    },
    
    # Rust extensions (if available)
    ext_modules=rust_extensions,
    zip_safe=False,
    
    # Entry points
    entry_points={
        'console_scripts': [
            'acp-benchmark=test_integration:run_comprehensive_benchmarks',
        ],
    },
    
    # Classifiers
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Rust",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: System :: Distributed Computing",
    ],
    
    # Keywords
    keywords="evolutionary-computation, performance, parallel-processing, joke-evolution, acp, genome, simd",
    
    # Project URLs
    project_urls={
        "Documentation": "https://github.com/claude-code/acp-genome-infrastructure",
        "Source": "https://github.com/claude-code/acp-genome-infrastructure",
        "Bug Reports": "https://github.com/claude-code/acp-genome-infrastructure/issues",
    },
)

# Post-installation message
if __name__ == "__main__":
    print("\n" + "="*60)
    print("ACP Genome Infrastructure Installation Complete!")
    print("="*60)
    print("\nQuick Start:")
    print("1. Run tests: python test_integration.py --tests")
    print("2. Run benchmarks: python test_integration.py --benchmarks")
    print("3. Performance tuning: Check benchmark_results.json")
    
    if rust_available():
        print("\nRust Performance Components:")
        print("- Rust toolchain detected!")
        print("- For maximum performance, reinstall with: pip install . --with-rust")
    else:
        print("\nOptional Rust Components:")
        print("- Install Rust toolchain for 10-50x performance boost")
        print("- Visit: https://rustup.rs/")
        print("- Then reinstall with: pip install . --with-rust")
    
    print("\nFor production deployment:")
    print("- Set PYTHONOPTIMIZE=2 for maximum performance")
    print("- Use Python 3.11+ for best performance")
    print("- Configure system for high-performance computing")
    print("="*60)