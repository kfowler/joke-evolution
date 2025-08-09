//! Genome utility functions for validation, hashing, and processing
//!
//! This module provides utility functions for genome validation, content hashing,
//! and other common operations in evolutionary joke processing.

use ndarray::ArrayView1;
use sha2::{Sha256, Digest};
use blake3;

/// Validate phenotype vector format and value ranges
pub fn validate_phenotype_vector(
    vector: &ArrayView1<f64>,
    expected_dimensions: usize,
    min_value: Option<f64>,
    max_value: Option<f64>,
) -> bool {
    // Check dimensions
    if vector.len() != expected_dimensions {
        return false;
    }
    
    // Check value ranges if specified
    if let (Some(min_val), Some(max_val)) = (min_value, max_value) {
        for &value in vector.iter() {
            if value < min_val || value > max_val {
                return false;
            }
        }
    } else if let Some(min_val) = min_value {
        for &value in vector.iter() {
            if value < min_val {
                return false;
            }
        }
    } else if let Some(max_val) = max_value {
        for &value in vector.iter() {
            if value > max_val {
                return false;
            }
        }
    }
    
    // Check for invalid values (NaN, infinity)
    for &value in vector.iter() {
        if !value.is_finite() {
            return false;
        }
    }
    
    true
}

/// Compute fast genome hash using BLAKE3 for deduplication
pub fn compute_genome_hash(content: &str, phenotype_vector: &ArrayView1<f64>) -> String {
    let mut hasher = blake3::Hasher::new();
    
    // Hash the content
    hasher.update(content.as_bytes());
    
    // Hash the phenotype vector
    for &value in phenotype_vector.iter() {
        hasher.update(&value.to_le_bytes());
    }
    
    // Return hex encoded hash (first 16 chars for shorter identifiers)
    format!("{:x}", hasher.finalize())[..16].to_string()
}

/// Compute SHA256 hash for cryptographic security (slower but more secure)
pub fn compute_secure_genome_hash(content: &str, phenotype_vector: &ArrayView1<f64>) -> String {
    let mut hasher = Sha256::new();
    
    // Hash the content
    hasher.update(content.as_bytes());
    
    // Hash the phenotype vector
    for &value in phenotype_vector.iter() {
        hasher.update(&value.to_le_bytes());
    }
    
    format!("{:x}", hasher.finalize())[..16].to_string()
}

/// Check if two phenotype vectors are approximately equal
pub fn vectors_approximately_equal(
    a: &ArrayView1<f64>, 
    b: &ArrayView1<f64>, 
    tolerance: f64
) -> bool {
    if a.len() != b.len() {
        return false;
    }
    
    for (x, y) in a.iter().zip(b.iter()) {
        if (x - y).abs() > tolerance {
            return false;
        }
    }
    
    true
}

/// Normalize vector to a specific range [min_val, max_val]
pub fn normalize_to_range(
    vector: &ArrayView1<f64>, 
    min_val: f64, 
    max_val: f64
) -> ndarray::Array1<f64> {
    let current_min = vector.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let current_max = vector.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    
    if (current_max - current_min).abs() < 1e-10 {
        // If all values are the same, return the middle of the target range
        let mid_val = (min_val + max_val) / 2.0;
        return ndarray::Array1::from_elem(vector.len(), mid_val);
    }
    
    let scale = (max_val - min_val) / (current_max - current_min);
    
    vector.mapv(|x| min_val + (x - current_min) * scale)
}

/// Standardize vector (zero mean, unit variance)
pub fn standardize_vector(vector: &ArrayView1<f64>) -> ndarray::Array1<f64> {
    let mean = vector.mean().unwrap_or(0.0);
    let variance = vector.var(0.0);
    let std_dev = variance.sqrt();
    
    if std_dev < 1e-10 {
        // If variance is zero, return zero vector
        return ndarray::Array1::zeros(vector.len());
    }
    
    vector.mapv(|x| (x - mean) / std_dev)
}

/// Clip vector values to specified range
pub fn clip_vector(
    vector: &ArrayView1<f64>, 
    min_val: f64, 
    max_val: f64
) -> ndarray::Array1<f64> {
    vector.mapv(|x| x.clamp(min_val, max_val))
}

/// Check if vector contains only finite values
pub fn is_vector_finite(vector: &ArrayView1<f64>) -> bool {
    vector.iter().all(|&x| x.is_finite())
}

/// Calculate basic statistics for a vector
pub fn vector_statistics(vector: &ArrayView1<f64>) -> VectorStats {
    if vector.is_empty() {
        return VectorStats::default();
    }
    
    let n = vector.len();
    let mut sum = 0.0;
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    
    for &x in vector.iter() {
        sum += x;
        min_val = min_val.min(x);
        max_val = max_val.max(x);
    }
    
    let mean = sum / n as f64;
    
    // Calculate variance
    let mut variance_sum = 0.0;
    for &x in vector.iter() {
        let diff = x - mean;
        variance_sum += diff * diff;
    }
    let variance = variance_sum / n as f64;
    let std_dev = variance.sqrt();
    
    VectorStats {
        count: n,
        mean,
        std_dev,
        min: min_val,
        max: max_val,
        range: max_val - min_val,
    }
}

/// Vector statistics structure
#[derive(Debug, Clone)]
pub struct VectorStats {
    pub count: usize,
    pub mean: f64,
    pub std_dev: f64,
    pub min: f64,
    pub max: f64,
    pub range: f64,
}

impl Default for VectorStats {
    fn default() -> Self {
        VectorStats {
            count: 0,
            mean: 0.0,
            std_dev: 0.0,
            min: 0.0,
            max: 0.0,
            range: 0.0,
        }
    }
}

/// Generate a random phenotype vector within specified bounds
pub fn generate_random_phenotype(
    dimensions: usize,
    min_val: f64,
    max_val: f64,
) -> ndarray::Array1<f64> {
    use rand::prelude::*;
    
    let mut rng = thread_rng();
    let mut vector = ndarray::Array1::zeros(dimensions);
    
    for i in 0..dimensions {
        vector[i] = rng.gen_range(min_val..=max_val);
    }
    
    vector
}

/// Generate a random phenotype vector with Gaussian distribution
pub fn generate_gaussian_phenotype(
    dimensions: usize,
    mean: f64,
    std_dev: f64,
    clip_range: Option<(f64, f64)>,
) -> ndarray::Array1<f64> {
    use rand::prelude::*;
    use rand_distr::Normal;
    
    let mut rng = thread_rng();
    let normal = Normal::new(mean, std_dev).unwrap();
    let mut vector = ndarray::Array1::zeros(dimensions);
    
    for i in 0..dimensions {
        let mut value = normal.sample(&mut rng);
        
        // Clip if range specified
        if let Some((min_val, max_val)) = clip_range {
            value = value.clamp(min_val, max_val);
        }
        
        vector[i] = value;
    }
    
    vector
}

/// Calculate Hamming distance between two binary vectors (threshold-based)
pub fn hamming_distance_binary(
    a: &ArrayView1<f64>,
    b: &ArrayView1<f64>,
    threshold: f64,
) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    
    let mismatches = a.iter()
        .zip(b.iter())
        .map(|(x, y)| ((x > &threshold) != (y > &threshold)) as u32)
        .sum::<u32>();
    
    mismatches as f64 / a.len() as f64
}

/// Check if a phenotype vector represents a valid joke genome
pub fn is_valid_joke_genome(
    vector: &ArrayView1<f64>,
    content: &str,
) -> ValidationResult {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    
    // Check vector dimensions
    if vector.len() != 37 {
        errors.push(format!("Expected 37 dimensions, got {}", vector.len()));
    }
    
    // Check for finite values
    if !is_vector_finite(vector) {
        errors.push("Vector contains non-finite values (NaN or infinity)".to_string());
    }
    
    // Check value ranges (typical range for phenotype vectors)
    for (i, &value) in vector.iter().enumerate() {
        if value < -10.0 || value > 10.0 {
            warnings.push(format!("Dimension {} value {} outside typical range [-10, 10]", i, value));
        }
    }
    
    // Check content
    if content.is_empty() {
        errors.push("Content cannot be empty".to_string());
    }
    
    if content.len() > 10000 {
        warnings.push(format!("Content length {} exceeds recommended maximum of 10000 characters", content.len()));
    }
    
    // Check for reasonable content characteristics
    if content.chars().filter(|c| c.is_alphabetic()).count() < 5 {
        warnings.push("Content has very few alphabetic characters".to_string());
    }
    
    ValidationResult {
        is_valid: errors.is_empty(),
        errors,
        warnings,
    }
}

/// Validation result structure
#[derive(Debug, Clone)]
pub struct ValidationResult {
    pub is_valid: bool,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

/// Calculate vector diversity within a population
pub fn calculate_vector_diversity(population: &[ArrayView1<f64>]) -> f64 {
    if population.len() < 2 {
        return 0.0;
    }
    
    let n = population.len();
    let mut total_distance = 0.0;
    let mut count = 0;
    
    for i in 0..n {
        for j in (i + 1)..n {
            total_distance += crate::vector_ops::euclidean_distance(&population[i], &population[j]);
            count += 1;
        }
    }
    
    total_distance / count as f64
}

/// Find duplicate or near-duplicate genomes in a population
pub fn find_duplicate_genomes(
    population_vectors: &[ArrayView1<f64>],
    population_content: &[&str],
    similarity_threshold: f64,
) -> Vec<(usize, usize, f64)> {
    let n = population_vectors.len();
    let mut duplicates = Vec::new();
    
    for i in 0..n {
        for j in (i + 1)..n {
            // Check content similarity first (faster)
            if population_content[i] == population_content[j] {
                duplicates.push((i, j, 0.0));
                continue;
            }
            
            // Check vector similarity
            let distance = crate::vector_ops::euclidean_distance(
                &population_vectors[i], 
                &population_vectors[j]
            );
            
            if distance < similarity_threshold {
                duplicates.push((i, j, distance));
            }
        }
    }
    
    duplicates
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;
    
    #[test]
    fn test_validate_phenotype_vector() {
        let vector = Array1::from_vec(vec![0.5; 37]);
        assert!(validate_phenotype_vector(&vector.view(), 37, Some(-1.0), Some(1.0)));
        
        let vector = Array1::from_vec(vec![2.0; 37]);
        assert!(!validate_phenotype_vector(&vector.view(), 37, Some(-1.0), Some(1.0)));
        
        let vector = Array1::from_vec(vec![0.5; 36]);
        assert!(!validate_phenotype_vector(&vector.view(), 37, None, None));
    }
    
    #[test]
    fn test_compute_genome_hash() {
        let vector = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let hash1 = compute_genome_hash("test content", &vector.view());
        let hash2 = compute_genome_hash("test content", &vector.view());
        let hash3 = compute_genome_hash("different content", &vector.view());
        
        assert_eq!(hash1, hash2);
        assert_ne!(hash1, hash3);
        assert_eq!(hash1.len(), 16);
    }
    
    #[test]
    fn test_vectors_approximately_equal() {
        let a = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let b = Array1::from_vec(vec![1.01, 1.99, 3.02]);
        
        assert!(vectors_approximately_equal(&a.view(), &b.view(), 0.03));
        assert!(!vectors_approximately_equal(&a.view(), &b.view(), 0.005));
    }
    
    #[test]
    fn test_normalize_to_range() {
        let vector = Array1::from_vec(vec![0.0, 5.0, 10.0]);
        let normalized = normalize_to_range(&vector.view(), -1.0, 1.0);
        
        assert!((normalized[0] - (-1.0)).abs() < 1e-10);
        assert!((normalized[1] - 0.0).abs() < 1e-10);
        assert!((normalized[2] - 1.0).abs() < 1e-10);
    }
    
    #[test]
    fn test_standardize_vector() {
        let vector = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let standardized = standardize_vector(&vector.view());
        
        // Mean should be approximately 0
        assert!(standardized.mean().unwrap().abs() < 1e-10);
        
        // Standard deviation should be approximately 1
        let variance = standardized.var(0.0);
        assert!((variance.sqrt() - 1.0).abs() < 1e-10);
    }
    
    #[test]
    fn test_vector_statistics() {
        let vector = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let stats = vector_statistics(&vector.view());
        
        assert_eq!(stats.count, 5);
        assert!((stats.mean - 3.0).abs() < 1e-10);
        assert!((stats.min - 1.0).abs() < 1e-10);
        assert!((stats.max - 5.0).abs() < 1e-10);
        assert!((stats.range - 4.0).abs() < 1e-10);
    }
    
    #[test]
    fn test_is_valid_joke_genome() {
        let vector = Array1::from_vec(vec![0.5; 37]);
        let result = is_valid_joke_genome(&vector.view(), "This is a test joke!");
        
        assert!(result.is_valid);
        assert!(result.errors.is_empty());
    }
    
    #[test]
    fn test_generate_random_phenotype() {
        let vector = generate_random_phenotype(37, -1.0, 1.0);
        
        assert_eq!(vector.len(), 37);
        for &value in vector.iter() {
            assert!(value >= -1.0 && value <= 1.0);
        }
    }
}