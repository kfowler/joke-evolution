//! High-performance vector operations with SIMD acceleration
//! 
//! This module provides optimized vector operations for 37D phenotype vectors,
//! leveraging Rust's zero-cost abstractions and SIMD capabilities.

use ndarray::{Array1, ArrayView1, Axis};
use rayon::prelude::*;
use std::arch::x86_64::{__m256d, _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd, _mm256_sqrt_pd, _mm256_load_pd, _mm256_store_pd};

/// SIMD-optimized Euclidean distance calculation
/// 
/// For 37D vectors, we process 4 elements at a time using AVX2 instructions,
/// with scalar processing for the remaining element.
#[inline]
pub fn euclidean_distance(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    
    let len = a.len();
    let mut sum = 0.0;
    
    // SIMD processing for chunks of 4 elements
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                sum = euclidean_distance_simd_avx2(a.as_slice().unwrap(), b.as_slice().unwrap());
            }
        } else {
            sum = euclidean_distance_scalar(a, b);
        }
    }
    
    #[cfg(not(target_arch = "x86_64"))]
    {
        sum = euclidean_distance_scalar(a, b);
    }
    
    sum.sqrt()
}

/// Scalar fallback for Euclidean distance
#[inline]
fn euclidean_distance_scalar(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let diff = x - y;
            diff * diff
        })
        .sum()
}

/// SIMD-optimized Euclidean distance using AVX2
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn euclidean_distance_simd_avx2(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let simd_len = len / 4;
    let remainder = len % 4;
    
    let mut sum_vec = _mm256_set1_pd(0.0);
    
    // Process 4 elements at a time
    for i in 0..simd_len {
        let offset = i * 4;
        
        // Load 4 elements from each vector
        let a_vec = _mm256_load_pd(a.as_ptr().add(offset));
        let b_vec = _mm256_load_pd(b.as_ptr().add(offset));
        
        // Calculate difference
        let diff = _mm256_sub_pd(a_vec, b_vec);
        
        // Square the difference
        let squared = _mm256_mul_pd(diff, diff);
        
        // Accumulate
        sum_vec = _mm256_add_pd(sum_vec, squared);
    }
    
    // Extract and sum the 4 components
    let mut result = [0.0; 4];
    _mm256_store_pd(result.as_mut_ptr(), sum_vec);
    let mut sum = result[0] + result[1] + result[2] + result[3];
    
    // Handle remaining elements (1-3 for 37D vectors)
    for i in (len - remainder)..len {
        let diff = a[i] - b[i];
        sum += diff * diff;
    }
    
    sum
}

/// Batch Euclidean distance calculations with parallelization
pub fn batch_euclidean_distances(
    vectors1: &[ArrayView1<f64>], 
    vectors2: &[ArrayView1<f64>]
) -> Vec<f64> {
    vectors1
        .par_iter()
        .zip(vectors2.par_iter())
        .map(|(v1, v2)| euclidean_distance(v1, v2))
        .collect()
}

/// Calculate population diversity as mean pairwise distance
pub fn calculate_population_diversity(population: &[ArrayView1<f64>]) -> f64 {
    if population.len() < 2 {
        return 0.0;
    }
    
    let n = population.len();
    let total_pairs = n * (n - 1) / 2;
    
    let sum_distances: f64 = (0..n)
        .into_par_iter()
        .map(|i| {
            (i + 1..n)
                .map(|j| euclidean_distance(&population[i], &population[j]))
                .sum::<f64>()
        })
        .sum();
    
    sum_distances / total_pairs as f64
}

/// Normalize population vectors to unit length
pub fn normalize_population(population: &[ArrayView1<f64>]) -> Vec<Array1<f64>> {
    population
        .par_iter()
        .map(|vector| {
            let norm = vector.dot(vector).sqrt();
            if norm > 1e-10 {
                vector / norm
            } else {
                vector.to_owned()
            }
        })
        .collect()
}

/// Manhattan distance (L1 norm)
#[inline]
pub fn manhattan_distance(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .sum()
}

/// Batch Manhattan distance calculations
pub fn batch_manhattan_distances(
    vectors1: &[ArrayView1<f64>], 
    vectors2: &[ArrayView1<f64>]
) -> Vec<f64> {
    vectors1
        .par_iter()
        .zip(vectors2.par_iter())
        .map(|(v1, v2)| manhattan_distance(v1, v2))
        .collect()
}

/// Chebyshev distance (L∞ norm)
#[inline]
pub fn chebyshev_distance(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// SIMD-optimized dot product for cosine similarity
#[inline]
pub fn dot_product(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                return dot_product_simd_avx2(a.as_slice().unwrap(), b.as_slice().unwrap());
            }
        }
    }
    
    // Fallback to ndarray's optimized dot product
    a.dot(b)
}

/// SIMD-optimized dot product using AVX2
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_product_simd_avx2(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let simd_len = len / 4;
    let remainder = len % 4;
    
    let mut sum_vec = _mm256_set1_pd(0.0);
    
    // Process 4 elements at a time
    for i in 0..simd_len {
        let offset = i * 4;
        
        let a_vec = _mm256_load_pd(a.as_ptr().add(offset));
        let b_vec = _mm256_load_pd(b.as_ptr().add(offset));
        
        let product = _mm256_mul_pd(a_vec, b_vec);
        sum_vec = _mm256_add_pd(sum_vec, product);
    }
    
    // Extract and sum components
    let mut result = [0.0; 4];
    _mm256_store_pd(result.as_mut_ptr(), sum_vec);
    let mut sum = result[0] + result[1] + result[2] + result[3];
    
    // Handle remainder
    for i in (len - remainder)..len {
        sum += a[i] * b[i];
    }
    
    sum
}

/// Vector magnitude (L2 norm) with SIMD optimization
#[inline]
pub fn magnitude(vector: &ArrayView1<f64>) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                return magnitude_simd_avx2(vector.as_slice().unwrap());
            }
        }
    }
    
    vector.dot(vector).sqrt()
}

/// SIMD-optimized vector magnitude
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn magnitude_simd_avx2(vector: &[f64]) -> f64 {
    dot_product_simd_avx2(vector, vector).sqrt()
}

/// Element-wise vector addition with SIMD optimization
pub fn vector_add(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> Array1<f64> {
    debug_assert_eq!(a.len(), b.len());
    a + b
}

/// Element-wise vector subtraction with SIMD optimization  
pub fn vector_sub(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> Array1<f64> {
    debug_assert_eq!(a.len(), b.len());
    a - b
}

/// Element-wise vector multiplication (Hadamard product)
pub fn vector_mul(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> Array1<f64> {
    debug_assert_eq!(a.len(), b.len());
    a * b
}

/// Scalar multiplication
pub fn vector_scale(vector: &ArrayView1<f64>, scalar: f64) -> Array1<f64> {
    vector * scalar
}

/// Find k nearest neighbors using optimized distance calculations
pub fn find_k_nearest_neighbors(
    query: &ArrayView1<f64>,
    population: &[ArrayView1<f64>],
    k: usize,
) -> Vec<(usize, f64)> {
    let mut distances: Vec<(usize, f64)> = population
        .par_iter()
        .enumerate()
        .map(|(idx, vector)| (idx, euclidean_distance(query, vector)))
        .collect();
    
    // Partial sort to find k smallest distances
    distances.select_nth_unstable(k.min(distances.len()));
    distances.truncate(k);
    distances.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    
    distances
}

/// Calculate centroid of a population
pub fn calculate_centroid(population: &[ArrayView1<f64>]) -> Array1<f64> {
    if population.is_empty() {
        return Array1::zeros(0);
    }
    
    let dim = population[0].len();
    let mut centroid = Array1::zeros(dim);
    
    for vector in population {
        centroid = centroid + vector;
    }
    
    centroid / population.len() as f64
}

/// Calculate variance along each dimension
pub fn calculate_variance(population: &[ArrayView1<f64>], centroid: &ArrayView1<f64>) -> Array1<f64> {
    if population.is_empty() {
        return Array1::zeros(centroid.len());
    }
    
    let mut variance = Array1::zeros(centroid.len());
    
    for vector in population {
        let diff = vector - centroid;
        variance = variance + &(&diff * &diff);
    }
    
    variance / population.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;
    
    #[test]
    fn test_euclidean_distance() {
        let a = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let b = Array1::from_vec(vec![4.0, 5.0, 6.0]);
        
        let distance = euclidean_distance(&a.view(), &b.view());
        let expected = ((3.0_f64).powi(2) * 3.0).sqrt(); // sqrt(9 + 9 + 9) = sqrt(27)
        
        assert!((distance - expected).abs() < 1e-10);
    }
    
    #[test]
    fn test_manhattan_distance() {
        let a = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let b = Array1::from_vec(vec![4.0, 5.0, 6.0]);
        
        let distance = manhattan_distance(&a.view(), &b.view());
        let expected = 9.0; // |1-4| + |2-5| + |3-6| = 3 + 3 + 3
        
        assert!((distance - expected).abs() < 1e-10);
    }
    
    #[test]
    fn test_dot_product() {
        let a = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let b = Array1::from_vec(vec![4.0, 5.0, 6.0]);
        
        let product = dot_product(&a.view(), &b.view());
        let expected = 32.0; // 1*4 + 2*5 + 3*6 = 4 + 10 + 18
        
        assert!((product - expected).abs() < 1e-10);
    }
    
    #[test]
    fn test_magnitude() {
        let a = Array1::from_vec(vec![3.0, 4.0]);
        let mag = magnitude(&a.view());
        let expected = 5.0; // sqrt(9 + 16)
        
        assert!((mag - expected).abs() < 1e-10);
    }
    
    #[test]
    fn test_calculate_centroid() {
        let pop = vec![
            Array1::from_vec(vec![1.0, 2.0, 3.0]).view(),
            Array1::from_vec(vec![4.0, 5.0, 6.0]).view(),
            Array1::from_vec(vec![7.0, 8.0, 9.0]).view(),
        ];
        
        let centroid = calculate_centroid(&pop);
        let expected = Array1::from_vec(vec![4.0, 5.0, 6.0]); // Mean of each dimension
        
        assert!((centroid - expected).mapv(|x| x.abs()).sum() < 1e-10);
    }
}