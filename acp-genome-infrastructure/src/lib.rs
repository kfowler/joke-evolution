//! High-Performance ACP Genome Processing Core
//! 
//! This Rust library provides highly optimized components for evolutionary
//! joke processing, featuring SIMD acceleration, memory-efficient algorithms,
//! and zero-cost abstractions.

use pyo3::prelude::*;
use numpy::{PyArray1, PyReadonlyArray1};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use rayon::prelude::*;
use std::collections::HashMap;

pub mod vector_ops;
pub mod genome_utils;
pub mod distance_metrics;
pub mod evolutionary_ops;

pub use vector_ops::*;
pub use genome_utils::*;
pub use distance_metrics::*;
pub use evolutionary_ops::*;

/// High-performance 37D vector operations optimized with SIMD
#[pymodule]
fn acp_rust_core(_py: Python<'_>, m: &PyModule) -> PyResult<()> {
    // Vector operations
    m.add_function(wrap_pyfunction!(fast_euclidean_distance, m)?)?;
    m.add_function(wrap_pyfunction!(batch_euclidean_distances, m)?)?;
    m.add_function(wrap_pyfunction!(fast_cosine_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(batch_cosine_similarities, m)?)?;
    m.add_function(wrap_pyfunction!(population_diversity, m)?)?;
    
    // Evolutionary operations
    m.add_function(wrap_pyfunction!(fast_crossover, m)?)?;
    m.add_function(wrap_pyfunction!(batch_crossover, m)?)?;
    m.add_function(wrap_pyfunction!(fast_mutation, m)?)?;
    m.add_function(wrap_pyfunction!(batch_mutation, m)?)?;
    m.add_function(wrap_pyfunction!(tournament_selection, m)?)?;
    
    // Utility functions
    m.add_function(wrap_pyfunction!(validate_phenotype_vector, m)?)?;
    m.add_function(wrap_pyfunction!(compute_genome_hash, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_population, m)?)?;
    
    Ok(())
}

/// Fast Euclidean distance calculation with SIMD optimization
#[pyfunction]
fn fast_euclidean_distance(
    a: PyReadonlyArray1<f64>,
    b: PyReadonlyArray1<f64>,
) -> PyResult<f64> {
    let a = a.as_array();
    let b = b.as_array();
    
    if a.len() != b.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Vectors must have the same length"
        ));
    }
    
    Ok(vector_ops::euclidean_distance(&a, &b))
}

/// Batch Euclidean distance calculations
#[pyfunction]
fn batch_euclidean_distances(
    py: Python<'_>,
    vectors1: Vec<PyReadonlyArray1<f64>>,
    vectors2: Vec<PyReadonlyArray1<f64>>,
) -> PyResult<Py<PyArray1<f64>>> {
    let v1: Vec<ArrayView1<f64>> = vectors1.iter().map(|v| v.as_array()).collect();
    let v2: Vec<ArrayView1<f64>> = vectors2.iter().map(|v| v.as_array()).collect();
    
    let distances = vector_ops::batch_euclidean_distances(&v1, &v2);
    let result = Array1::from_vec(distances);
    
    Ok(result.into_pyarray(py).to_owned())
}

/// Fast cosine similarity calculation
#[pyfunction]
fn fast_cosine_similarity(
    a: PyReadonlyArray1<f64>,
    b: PyReadonlyArray1<f64>,
) -> PyResult<f64> {
    let a = a.as_array();
    let b = b.as_array();
    
    if a.len() != b.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Vectors must have the same length"
        ));
    }
    
    Ok(distance_metrics::cosine_similarity(&a, &b))
}

/// Batch cosine similarity calculations
#[pyfunction]
fn batch_cosine_similarities(
    py: Python<'_>,
    vectors1: Vec<PyReadonlyArray1<f64>>,
    vectors2: Vec<PyReadonlyArray1<f64>>,
) -> PyResult<Py<PyArray1<f64>>> {
    let v1: Vec<ArrayView1<f64>> = vectors1.iter().map(|v| v.as_array()).collect();
    let v2: Vec<ArrayView1<f64>> = vectors2.iter().map(|v| v.as_array()).collect();
    
    let similarities = distance_metrics::batch_cosine_similarities(&v1, &v2);
    let result = Array1::from_vec(similarities);
    
    Ok(result.into_pyarray(py).to_owned())
}

/// Calculate population diversity efficiently
#[pyfunction]
fn population_diversity(
    py: Python<'_>,
    population: Vec<PyReadonlyArray1<f64>>,
) -> PyResult<f64> {
    let vectors: Vec<ArrayView1<f64>> = population.iter().map(|v| v.as_array()).collect();
    Ok(vector_ops::calculate_population_diversity(&vectors))
}

/// Fast genetic crossover operation
#[pyfunction]
fn fast_crossover(
    py: Python<'_>,
    parent1: PyReadonlyArray1<f64>,
    parent2: PyReadonlyArray1<f64>,
    crossover_rate: f64,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
    let p1 = parent1.as_array();
    let p2 = parent2.as_array();
    
    if p1.len() != p2.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Parent vectors must have the same length"
        ));
    }
    
    let (child1, child2) = evolutionary_ops::crossover(&p1, &p2, crossover_rate);
    
    Ok((
        child1.into_pyarray(py).to_owned(),
        child2.into_pyarray(py).to_owned(),
    ))
}

/// Batch crossover operations
#[pyfunction]
fn batch_crossover(
    py: Python<'_>,
    parents1: Vec<PyReadonlyArray1<f64>>,
    parents2: Vec<PyReadonlyArray1<f64>>,
    crossover_rate: f64,
) -> PyResult<Vec<(Py<PyArray1<f64>>, Py<PyArray1<f64>>)>> {
    if parents1.len() != parents2.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Parent vectors lists must have the same length"
        ));
    }
    
    let mut results = Vec::with_capacity(parents1.len());
    
    for (p1, p2) in parents1.iter().zip(parents2.iter()) {
        let p1_view = p1.as_array();
        let p2_view = p2.as_array();
        
        let (child1, child2) = evolutionary_ops::crossover(&p1_view, &p2_view, crossover_rate);
        
        results.push((
            child1.into_pyarray(py).to_owned(),
            child2.into_pyarray(py).to_owned(),
        ));
    }
    
    Ok(results)
}

/// Fast mutation operation
#[pyfunction]
fn fast_mutation(
    py: Python<'_>,
    individual: PyReadonlyArray1<f64>,
    mutation_rate: f64,
    mutation_strength: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let individual = individual.as_array();
    
    let mutated = evolutionary_ops::mutate(&individual, mutation_rate, mutation_strength);
    
    Ok(mutated.into_pyarray(py).to_owned())
}

/// Batch mutation operations
#[pyfunction]
fn batch_mutation(
    py: Python<'_>,
    population: Vec<PyReadonlyArray1<f64>>,
    mutation_rate: f64,
    mutation_strength: f64,
) -> PyResult<Vec<Py<PyArray1<f64>>>> {
    let mut results = Vec::with_capacity(population.len());
    
    for individual in population.iter() {
        let individual = individual.as_array();
        let mutated = evolutionary_ops::mutate(&individual, mutation_rate, mutation_strength);
        results.push(mutated.into_pyarray(py).to_owned());
    }
    
    Ok(results)
}

/// Tournament selection with configurable tournament size
#[pyfunction]
fn tournament_selection(
    py: Python<'_>,
    population: Vec<PyReadonlyArray1<f64>>,
    fitness_scores: PyReadonlyArray1<f64>,
    selection_size: usize,
    tournament_size: usize,
) -> PyResult<Vec<Py<PyArray1<f64>>>> {
    let fitness = fitness_scores.as_array();
    let vectors: Vec<ArrayView1<f64>> = population.iter().map(|v| v.as_array()).collect();
    
    let selected_indices = evolutionary_ops::tournament_selection(
        &fitness, selection_size, tournament_size
    );
    
    let mut selected = Vec::with_capacity(selected_indices.len());
    for &idx in &selected_indices {
        selected.push(vectors[idx].to_owned().into_pyarray(py).to_owned());
    }
    
    Ok(selected)
}

/// Validate phenotype vector format and ranges
#[pyfunction]
fn validate_phenotype_vector(
    vector: PyReadonlyArray1<f64>,
    expected_dimensions: usize,
    min_value: Option<f64>,
    max_value: Option<f64>,
) -> PyResult<bool> {
    let vector = vector.as_array();
    
    Ok(genome_utils::validate_phenotype_vector(
        &vector, 
        expected_dimensions, 
        min_value, 
        max_value
    ))
}

/// Compute fast genome hash for deduplication
#[pyfunction]
fn compute_genome_hash(
    content: &str,
    phenotype_vector: PyReadonlyArray1<f64>,
) -> PyResult<String> {
    let vector = phenotype_vector.as_array();
    Ok(genome_utils::compute_genome_hash(content, &vector))
}

/// Normalize population vectors to unit length
#[pyfunction]
fn normalize_population(
    py: Python<'_>,
    population: Vec<PyReadonlyArray1<f64>>,
) -> PyResult<Vec<Py<PyArray1<f64>>>> {
    let vectors: Vec<ArrayView1<f64>> = population.iter().map(|v| v.as_array()).collect();
    let normalized = vector_ops::normalize_population(&vectors);
    
    let mut results = Vec::with_capacity(normalized.len());
    for vector in normalized {
        results.push(vector.into_pyarray(py).to_owned());
    }
    
    Ok(results)
}
