//! Distance metrics and similarity functions optimized for evolutionary computation
//!
//! This module provides various distance metrics and similarity functions
//! optimized for 37D phenotype vectors in evolutionary joke processing.

use ndarray::{ArrayView1, Array1};
use rayon::prelude::*;
use crate::vector_ops::{dot_product, magnitude};

/// Cosine similarity calculation (range: [-1, 1])
#[inline]
pub fn cosine_similarity(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
    let dot_ab = dot_product(a, b);
    let mag_a = magnitude(a);
    let mag_b = magnitude(b);
    
    if mag_a == 0.0 || mag_b == 0.0 {
        return 0.0;
    }
    
    dot_ab / (mag_a * mag_b)
}

/// Cosine distance (range: [0, 2])
#[inline]
pub fn cosine_distance(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
    1.0 - cosine_similarity(a, b)
}

/// Batch cosine similarity calculations
pub fn batch_cosine_similarities(
    vectors1: &[ArrayView1<f64>], 
    vectors2: &[ArrayView1<f64>]
) -> Vec<f64> {
    vectors1
        .par_iter()
        .zip(vectors2.par_iter())
        .map(|(v1, v2)| cosine_similarity(v1, v2))
        .collect()
}

/// Batch cosine distance calculations
pub fn batch_cosine_distances(
    vectors1: &[ArrayView1<f64>], 
    vectors2: &[ArrayView1<f64>]
) -> Vec<f64> {
    vectors1
        .par_iter()
        .zip(vectors2.par_iter())
        .map(|(v1, v2)| cosine_distance(v1, v2))
        .collect()
}

/// Pearson correlation coefficient
pub fn pearson_correlation(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
    let n = a.len() as f64;
    
    if n <= 1.0 {
        return 0.0;
    }
    
    let mean_a = a.mean().unwrap();
    let mean_b = b.mean().unwrap();
    
    let mut numerator = 0.0;
    let mut sum_sq_a = 0.0;
    let mut sum_sq_b = 0.0;
    
    for (x, y) in a.iter().zip(b.iter()) {
        let diff_a = x - mean_a;
        let diff_b = y - mean_b;
        
        numerator += diff_a * diff_b;
        sum_sq_a += diff_a * diff_a;
        sum_sq_b += diff_b * diff_b;
    }
    
    let denominator = (sum_sq_a * sum_sq_b).sqrt();
    
    if denominator == 0.0 {
        0.0
    } else {
        numerator / denominator
    }
}

/// Jaccard similarity for binary vectors (threshold-based)
pub fn jaccard_similarity(a: &ArrayView1<f64>, b: &ArrayView1<f64>, threshold: f64) -> f64 {
    let a_binary: Vec<bool> = a.iter().map(|&x| x > threshold).collect();
    let b_binary: Vec<bool> = b.iter().map(|&x| x > threshold).collect();
    
    let mut intersection = 0;
    let mut union = 0;
    
    for (x, y) in a_binary.iter().zip(b_binary.iter()) {
        if *x || *y {
            union += 1;
            if *x && *y {
                intersection += 1;
            }
        }
    }
    
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

/// Hamming distance for binary vectors (threshold-based)
pub fn hamming_distance(a: &ArrayView1<f64>, b: &ArrayView1<f64>, threshold: f64) -> f64 {
    let mismatches = a.iter()
        .zip(b.iter())
        .map(|(x, y)| ((x > &threshold) != (y > &threshold)) as u32)
        .sum::<u32>();
    
    mismatches as f64 / a.len() as f64
}

/// Minkowski distance (generalization of Euclidean and Manhattan)
pub fn minkowski_distance(a: &ArrayView1<f64>, b: &ArrayView1<f64>, p: f64) -> f64 {
    if p == 1.0 {
        // Manhattan distance
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .sum()
    } else if p == 2.0 {
        // Euclidean distance
        crate::vector_ops::euclidean_distance(a, b)
    } else if p.is_infinite() {
        // Chebyshev distance
        crate::vector_ops::chebyshev_distance(a, b)
    } else {
        // General Minkowski distance
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs().powf(p))
            .sum::<f64>()
            .powf(1.0 / p)
    }
}

/// Canberra distance (weighted version of Manhattan distance)
pub fn canberra_distance(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let numerator = (x - y).abs();
            let denominator = x.abs() + y.abs();
            if denominator == 0.0 {
                0.0
            } else {
                numerator / denominator
            }
        })
        .sum()
}

/// Bray-Curtis distance (ecological dissimilarity measure)
pub fn bray_curtis_distance(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
    let numerator: f64 = a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .sum();
    
    let denominator: f64 = a.iter()
        .zip(b.iter())
        .map(|(x, y)| x + y)
        .sum();
    
    if denominator == 0.0 {
        0.0
    } else {
        numerator / denominator
    }
}

/// Squared Euclidean distance (faster than Euclidean when square root not needed)
#[inline]
pub fn squared_euclidean_distance(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let diff = x - y;
            diff * diff
        })
        .sum()
}

/// Batch squared Euclidean distance calculations
pub fn batch_squared_euclidean_distances(
    vectors1: &[ArrayView1<f64>], 
    vectors2: &[ArrayView1<f64>]
) -> Vec<f64> {
    vectors1
        .par_iter()
        .zip(vectors2.par_iter())
        .map(|(v1, v2)| squared_euclidean_distance(v1, v2))
        .collect()
}

/// Calculate distance matrix for a population (upper triangular)
pub fn population_distance_matrix(
    population: &[ArrayView1<f64>],
    distance_fn: fn(&ArrayView1<f64>, &ArrayView1<f64>) -> f64,
) -> Vec<Vec<f64>> {
    let n = population.len();
    let mut matrix = vec![vec![0.0; n]; n];
    
    // Calculate upper triangular matrix in parallel
    (0..n).into_par_iter().for_each(|i| {
        for j in (i + 1)..n {
            let distance = distance_fn(&population[i], &population[j]);
            // Note: We can't directly assign to matrix[i][j] in parallel
            // This is a simplified version - in practice, we'd use a different approach
        }
    });
    
    // For now, calculate sequentially to avoid borrowing issues
    for i in 0..n {
        for j in (i + 1)..n {
            let distance = distance_fn(&population[i], &population[j]);
            matrix[i][j] = distance;
            matrix[j][i] = distance; // Symmetric
        }
    }
    
    matrix
}

/// Find the most similar vector in a population
pub fn find_most_similar(
    query: &ArrayView1<f64>,
    population: &[ArrayView1<f64>],
    similarity_fn: fn(&ArrayView1<f64>, &ArrayView1<f64>) -> f64,
) -> Option<(usize, f64)> {
    if population.is_empty() {
        return None;
    }
    
    population
        .par_iter()
        .enumerate()
        .map(|(idx, vector)| (idx, similarity_fn(query, vector)))
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
}

/// Find the most dissimilar vector in a population
pub fn find_most_dissimilar(
    query: &ArrayView1<f64>,
    population: &[ArrayView1<f64>],
    distance_fn: fn(&ArrayView1<f64>, &ArrayView1<f64>) -> f64,
) -> Option<(usize, f64)> {
    if population.is_empty() {
        return None;
    }
    
    population
        .par_iter()
        .enumerate()
        .map(|(idx, vector)| (idx, distance_fn(query, vector)))
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
}

/// Calculate silhouette coefficient for clustering analysis
pub fn silhouette_coefficient(
    point_idx: usize,
    population: &[ArrayView1<f64>],
    cluster_assignments: &[usize],
    distance_fn: fn(&ArrayView1<f64>, &ArrayView1<f64>) -> f64,
) -> f64 {
    let n = population.len();
    if n <= 1 {
        return 0.0;
    }
    
    let point_cluster = cluster_assignments[point_idx];
    let point = &population[point_idx];
    
    // Calculate average intra-cluster distance (a)
    let mut intra_sum = 0.0;
    let mut intra_count = 0;
    
    for (i, &cluster) in cluster_assignments.iter().enumerate() {
        if i != point_idx && cluster == point_cluster {
            intra_sum += distance_fn(point, &population[i]);
            intra_count += 1;
        }
    }
    
    let a = if intra_count > 0 {
        intra_sum / intra_count as f64
    } else {
        0.0
    };
    
    // Calculate minimum average inter-cluster distance (b)
    let mut min_inter = f64::INFINITY;
    
    // Get unique clusters other than the point's cluster
    let mut other_clusters: Vec<usize> = cluster_assignments.iter()
        .cloned()
        .filter(|&c| c != point_cluster)
        .collect();
    other_clusters.sort_unstable();
    other_clusters.dedup();
    
    for other_cluster in other_clusters {
        let mut inter_sum = 0.0;
        let mut inter_count = 0;
        
        for (i, &cluster) in cluster_assignments.iter().enumerate() {
            if cluster == other_cluster {
                inter_sum += distance_fn(point, &population[i]);
                inter_count += 1;
            }
        }
        
        if inter_count > 0 {
            let avg_inter = inter_sum / inter_count as f64;
            min_inter = min_inter.min(avg_inter);
        }
    }
    
    let b = if min_inter.is_infinite() { 0.0 } else { min_inter };
    
    // Calculate silhouette coefficient
    let max_ab = a.max(b);
    if max_ab == 0.0 {
        0.0
    } else {
        (b - a) / max_ab
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;
    
    #[test]
    fn test_cosine_similarity() {
        let a = Array1::from_vec(vec![1.0, 0.0, 0.0]);
        let b = Array1::from_vec(vec![1.0, 0.0, 0.0]);
        
        let similarity = cosine_similarity(&a.view(), &b.view());
        assert!((similarity - 1.0).abs() < 1e-10);
    }
    
    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = Array1::from_vec(vec![1.0, 0.0]);
        let b = Array1::from_vec(vec![0.0, 1.0]);
        
        let similarity = cosine_similarity(&a.view(), &b.view());
        assert!(similarity.abs() < 1e-10);
    }
    
    #[test]
    fn test_pearson_correlation() {
        let a = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let b = Array1::from_vec(vec![2.0, 4.0, 6.0, 8.0, 10.0]);
        
        let correlation = pearson_correlation(&a.view(), &b.view());
        assert!((correlation - 1.0).abs() < 1e-10);
    }
    
    #[test]
    fn test_jaccard_similarity() {
        let a = Array1::from_vec(vec![1.0, 1.0, 0.0, 0.0]);
        let b = Array1::from_vec(vec![1.0, 0.0, 1.0, 0.0]);
        
        let similarity = jaccard_similarity(&a.view(), &b.view(), 0.5);
        assert!((similarity - 1.0/3.0).abs() < 1e-10); // 1 intersection, 3 union
    }
    
    #[test]
    fn test_minkowski_distances() {
        let a = Array1::from_vec(vec![0.0, 0.0]);
        let b = Array1::from_vec(vec![3.0, 4.0]);
        
        // Manhattan (p=1)
        let manhattan = minkowski_distance(&a.view(), &b.view(), 1.0);
        assert!((manhattan - 7.0).abs() < 1e-10);
        
        // Euclidean (p=2)
        let euclidean = minkowski_distance(&a.view(), &b.view(), 2.0);
        assert!((euclidean - 5.0).abs() < 1e-10);
    }
}