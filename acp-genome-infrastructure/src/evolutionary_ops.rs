//! High-performance evolutionary operations
//!
//! This module provides optimized genetic algorithm operations including
//! crossover, mutation, and selection functions for evolutionary computation.

use ndarray::{Array1, ArrayView1};
use rand::prelude::*;
use rand_distr::Normal;
use rayon::prelude::*;

/// Single-point crossover operation
pub fn single_point_crossover(
    parent1: &ArrayView1<f64>,
    parent2: &ArrayView1<f64>,
    crossover_point: usize,
) -> (Array1<f64>, Array1<f64>) {
    let len = parent1.len();
    debug_assert_eq!(len, parent2.len());
    debug_assert!(crossover_point <= len);
    
    let mut child1 = Array1::zeros(len);
    let mut child2 = Array1::zeros(len);
    
    // Copy first part
    for i in 0..crossover_point {
        child1[i] = parent1[i];
        child2[i] = parent2[i];
    }
    
    // Copy second part (swapped)
    for i in crossover_point..len {
        child1[i] = parent2[i];
        child2[i] = parent1[i];
    }
    
    (child1, child2)
}

/// Two-point crossover operation
pub fn two_point_crossover(
    parent1: &ArrayView1<f64>,
    parent2: &ArrayView1<f64>,
    point1: usize,
    point2: usize,
) -> (Array1<f64>, Array1<f64>) {
    let len = parent1.len();
    debug_assert_eq!(len, parent2.len());
    
    let (start, end) = if point1 <= point2 { (point1, point2) } else { (point2, point1) };
    debug_assert!(end <= len);
    
    let mut child1 = Array1::zeros(len);
    let mut child2 = Array1::zeros(len);
    
    // Copy first segment
    for i in 0..start {
        child1[i] = parent1[i];
        child2[i] = parent2[i];
    }
    
    // Copy middle segment (swapped)
    for i in start..end {
        child1[i] = parent2[i];
        child2[i] = parent1[i];
    }
    
    // Copy final segment
    for i in end..len {
        child1[i] = parent1[i];
        child2[i] = parent2[i];
    }
    
    (child1, child2)
}

/// Uniform crossover operation
pub fn uniform_crossover(
    parent1: &ArrayView1<f64>,
    parent2: &ArrayView1<f64>,
    crossover_rate: f64,
) -> (Array1<f64>, Array1<f64>) {
    let len = parent1.len();
    debug_assert_eq!(len, parent2.len());
    
    let mut rng = thread_rng();
    let mut child1 = Array1::zeros(len);
    let mut child2 = Array1::zeros(len);
    
    for i in 0..len {
        if rng.gen::<f64>() < crossover_rate {
            // Swap genes
            child1[i] = parent2[i];
            child2[i] = parent1[i];
        } else {
            // Keep original genes
            child1[i] = parent1[i];
            child2[i] = parent2[i];
        }
    }
    
    (child1, child2)
}

/// Arithmetic crossover (blend the parents)
pub fn arithmetic_crossover(
    parent1: &ArrayView1<f64>,
    parent2: &ArrayView1<f64>,
    alpha: f64,
) -> (Array1<f64>, Array1<f64>) {
    let len = parent1.len();
    debug_assert_eq!(len, parent2.len());
    
    let mut child1 = Array1::zeros(len);
    let mut child2 = Array1::zeros(len);
    
    for i in 0..len {
        child1[i] = alpha * parent1[i] + (1.0 - alpha) * parent2[i];
        child2[i] = alpha * parent2[i] + (1.0 - alpha) * parent1[i];
    }
    
    (child1, child2)
}

/// Default crossover function (uniform crossover)
pub fn crossover(
    parent1: &ArrayView1<f64>,
    parent2: &ArrayView1<f64>,
    crossover_rate: f64,
) -> (Array1<f64>, Array1<f64>) {
    uniform_crossover(parent1, parent2, crossover_rate)
}

/// Gaussian mutation
pub fn gaussian_mutation(
    individual: &ArrayView1<f64>,
    mutation_rate: f64,
    mutation_strength: f64,
) -> Array1<f64> {
    let len = individual.len();
    let mut mutated = individual.to_owned();
    let mut rng = thread_rng();
    
    let normal = Normal::new(0.0, mutation_strength).unwrap();
    
    for i in 0..len {
        if rng.gen::<f64>() < mutation_rate {
            let noise = normal.sample(&mut rng);
            mutated[i] += noise;
            
            // Clamp to reasonable range for phenotype vectors
            mutated[i] = mutated[i].clamp(-5.0, 5.0);
        }
    }
    
    mutated
}

/// Uniform mutation
pub fn uniform_mutation(
    individual: &ArrayView1<f64>,
    mutation_rate: f64,
    mutation_range: f64,
) -> Array1<f64> {
    let len = individual.len();
    let mut mutated = individual.to_owned();
    let mut rng = thread_rng();
    
    for i in 0..len {
        if rng.gen::<f64>() < mutation_rate {
            let noise = rng.gen_range(-mutation_range..=mutation_range);
            mutated[i] += noise;
            
            // Clamp to reasonable range
            mutated[i] = mutated[i].clamp(-5.0, 5.0);
        }
    }
    
    mutated
}

/// Polynomial mutation (from NSGA-II)
pub fn polynomial_mutation(
    individual: &ArrayView1<f64>,
    mutation_rate: f64,
    eta_m: f64,
    lower_bound: f64,
    upper_bound: f64,
) -> Array1<f64> {
    let len = individual.len();
    let mut mutated = individual.to_owned();
    let mut rng = thread_rng();
    
    for i in 0..len {
        if rng.gen::<f64>() < mutation_rate {
            let y = mutated[i];
            let yl = lower_bound;
            let yu = upper_bound;
            
            let delta1 = (y - yl) / (yu - yl);
            let delta2 = (yu - y) / (yu - yl);
            
            let rand = rng.gen::<f64>();
            let mut mutpow = 1.0 / (eta_m + 1.0);
            
            let (deltaq, val) = if rand <= 0.5 {
                let xy = 1.0 - delta1;
                let val = 2.0 * rand + (1.0 - 2.0 * rand) * xy.powf(eta_m + 1.0);
                let deltaq = val.powf(mutpow) - 1.0;
                (deltaq, y + deltaq * (yu - yl))
            } else {
                let xy = 1.0 - delta2;
                let val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * xy.powf(eta_m + 1.0);
                let deltaq = 1.0 - val.powf(mutpow);
                (deltaq, y + deltaq * (yu - yl))
            };
            
            mutated[i] = val.clamp(lower_bound, upper_bound);
        }
    }
    
    mutated
}

/// Default mutation function (Gaussian)
pub fn mutate(
    individual: &ArrayView1<f64>,
    mutation_rate: f64,
    mutation_strength: f64,
) -> Array1<f64> {
    gaussian_mutation(individual, mutation_rate, mutation_strength)
}

/// Tournament selection
pub fn tournament_selection(
    fitness_scores: &ArrayView1<f64>,
    selection_size: usize,
    tournament_size: usize,
) -> Vec<usize> {
    let population_size = fitness_scores.len();
    let mut selected = Vec::with_capacity(selection_size);
    let mut rng = thread_rng();
    
    for _ in 0..selection_size {
        let mut tournament_indices = Vec::with_capacity(tournament_size);
        
        // Select random individuals for tournament
        for _ in 0..tournament_size {
            tournament_indices.push(rng.gen_range(0..population_size));
        }
        
        // Find the best in tournament
        let best_idx = tournament_indices
            .iter()
            .max_by(|&&a, &&b| {
                fitness_scores[a].partial_cmp(&fitness_scores[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .copied()
            .unwrap();
        
        selected.push(best_idx);
    }
    
    selected
}

/// Roulette wheel selection (fitness proportionate)
pub fn roulette_wheel_selection(
    fitness_scores: &ArrayView1<f64>,
    selection_size: usize,
) -> Vec<usize> {
    let population_size = fitness_scores.len();
    let mut selected = Vec::with_capacity(selection_size);
    let mut rng = thread_rng();
    
    // Calculate total fitness and cumulative probabilities
    let min_fitness = fitness_scores.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let adjusted_fitness: Vec<f64> = fitness_scores
        .iter()
        .map(|&f| f - min_fitness + 1e-8) // Ensure positive fitness
        .collect();
    
    let total_fitness: f64 = adjusted_fitness.iter().sum();
    let mut cumulative_prob = 0.0;
    let probabilities: Vec<f64> = adjusted_fitness
        .iter()
        .map(|&f| {
            cumulative_prob += f / total_fitness;
            cumulative_prob
        })
        .collect();
    
    // Perform selection
    for _ in 0..selection_size {
        let r = rng.gen::<f64>();
        let selected_idx = probabilities
            .iter()
            .position(|&p| p >= r)
            .unwrap_or(population_size - 1);
        
        selected.push(selected_idx);
    }
    
    selected
}

/// Rank-based selection
pub fn rank_selection(
    fitness_scores: &ArrayView1<f64>,
    selection_size: usize,
) -> Vec<usize> {
    let population_size = fitness_scores.len();
    let mut selected = Vec::with_capacity(selection_size);
    let mut rng = thread_rng();
    
    // Create indices and sort by fitness
    let mut indexed_fitness: Vec<(usize, f64)> = fitness_scores
        .iter()
        .enumerate()
        .map(|(i, &f)| (i, f))
        .collect();
    
    indexed_fitness.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    
    // Calculate rank-based probabilities
    let total_rank_sum: f64 = (1..=population_size).map(|i| i as f64).sum();
    let mut cumulative_prob = 0.0;
    let probabilities: Vec<f64> = indexed_fitness
        .iter()
        .enumerate()
        .map(|(rank, _)| {
            let rank_fitness = (rank + 1) as f64;
            cumulative_prob += rank_fitness / total_rank_sum;
            cumulative_prob
        })
        .collect();
    
    // Perform selection
    for _ in 0..selection_size {
        let r = rng.gen::<f64>();
        let selected_rank = probabilities
            .iter()
            .position(|&p| p >= r)
            .unwrap_or(population_size - 1);
        
        selected.push(indexed_fitness[selected_rank].0);
    }
    
    selected
}

/// Stochastic universal sampling (SUS)
pub fn stochastic_universal_sampling(
    fitness_scores: &ArrayView1<f64>,
    selection_size: usize,
) -> Vec<usize> {
    let population_size = fitness_scores.len();
    let mut selected = Vec::with_capacity(selection_size);
    let mut rng = thread_rng();
    
    // Calculate total fitness and cumulative fitness
    let min_fitness = fitness_scores.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let adjusted_fitness: Vec<f64> = fitness_scores
        .iter()
        .map(|&f| f - min_fitness + 1e-8)
        .collect();
    
    let total_fitness: f64 = adjusted_fitness.iter().sum();
    let step_size = total_fitness / selection_size as f64;
    let start = rng.gen::<f64>() * step_size;
    
    let mut cumulative_fitness = 0.0;
    let mut current_member = 0;
    
    for i in 0..selection_size {
        let pointer = start + i as f64 * step_size;
        
        while cumulative_fitness < pointer {
            cumulative_fitness += adjusted_fitness[current_member];
            current_member += 1;
        }
        
        selected.push((current_member - 1).min(population_size - 1));
    }
    
    selected
}

/// Elite selection (select top N individuals)
pub fn elite_selection(
    fitness_scores: &ArrayView1<f64>,
    selection_size: usize,
) -> Vec<usize> {
    let mut indexed_fitness: Vec<(usize, f64)> = fitness_scores
        .iter()
        .enumerate()
        .map(|(i, &f)| (i, f))
        .collect();
    
    // Sort by fitness (descending)
    indexed_fitness.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    
    // Take top N
    indexed_fitness
        .into_iter()
        .take(selection_size)
        .map(|(idx, _)| idx)
        .collect()
}

/// Batch evolutionary operations for population processing
pub fn batch_evolutionary_step(
    population: &[ArrayView1<f64>],
    fitness_scores: &ArrayView1<f64>,
    selection_size: usize,
    crossover_rate: f64,
    mutation_rate: f64,
    mutation_strength: f64,
    tournament_size: usize,
) -> Vec<Array1<f64>> {
    // Selection
    let selected_indices = tournament_selection(fitness_scores, selection_size, tournament_size);
    
    // Create new population through crossover and mutation
    let mut new_population = Vec::with_capacity(population.len());
    let mut rng = thread_rng();
    
    // Generate offspring through crossover
    for i in (0..selected_indices.len()).step_by(2) {
        let parent1_idx = selected_indices[i];
        let parent2_idx = if i + 1 < selected_indices.len() {
            selected_indices[i + 1]
        } else {
            selected_indices[rng.gen_range(0..selected_indices.len())]
        };
        
        let (child1, child2) = crossover(
            &population[parent1_idx],
            &population[parent2_idx],
            crossover_rate,
        );
        
        new_population.push(child1);
        if new_population.len() < population.len() {
            new_population.push(child2);
        }
    }
    
    // Apply mutation to offspring
    new_population = new_population
        .into_par_iter()
        .map(|individual| mutate(&individual.view(), mutation_rate, mutation_strength))
        .collect();
    
    // Ensure we have the right population size
    new_population.truncate(population.len());
    
    // Fill remaining slots with elite individuals if needed
    while new_population.len() < population.len() {
        let elite_indices = elite_selection(fitness_scores, population.len() - new_population.len());
        for &idx in &elite_indices {
            new_population.push(population[idx].to_owned());
        }
    }
    
    new_population
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;
    
    #[test]
    fn test_single_point_crossover() {
        let parent1 = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        let parent2 = Array1::from_vec(vec![5.0, 6.0, 7.0, 8.0]);
        
        let (child1, child2) = single_point_crossover(&parent1.view(), &parent2.view(), 2);
        
        assert_eq!(child1, Array1::from_vec(vec![1.0, 2.0, 7.0, 8.0]));
        assert_eq!(child2, Array1::from_vec(vec![5.0, 6.0, 3.0, 4.0]));
    }
    
    #[test]
    fn test_arithmetic_crossover() {
        let parent1 = Array1::from_vec(vec![2.0, 4.0]);
        let parent2 = Array1::from_vec(vec![6.0, 8.0]);
        
        let (child1, child2) = arithmetic_crossover(&parent1.view(), &parent2.view(), 0.5);
        
        assert_eq!(child1, Array1::from_vec(vec![4.0, 6.0])); // 0.5*2 + 0.5*6, 0.5*4 + 0.5*8
        assert_eq!(child2, Array1::from_vec(vec![4.0, 6.0])); // Same with alpha=0.5
    }
    
    #[test]
    fn test_tournament_selection() {
        let fitness = Array1::from_vec(vec![1.0, 3.0, 2.0, 4.0, 0.5]);
        let selected = tournament_selection(&fitness.view(), 3, 2);
        
        assert_eq!(selected.len(), 3);
        // All selected indices should be valid
        for &idx in &selected {
            assert!(idx < fitness.len());
        }
    }
    
    #[test]
    fn test_elite_selection() {
        let fitness = Array1::from_vec(vec![1.0, 3.0, 2.0, 4.0, 0.5]);
        let selected = elite_selection(&fitness.view(), 2);
        
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0], 3); // Index of highest fitness (4.0)
        assert_eq!(selected[1], 1); // Index of second highest fitness (3.0)
    }
    
    #[test]
    fn test_gaussian_mutation() {
        let individual = Array1::from_vec(vec![0.0, 0.0, 0.0]);
        let mutated = gaussian_mutation(&individual.view(), 1.0, 0.1);
        
        // With mutation rate 1.0, all elements should be modified
        assert_ne!(mutated, individual);
        assert_eq!(mutated.len(), individual.len());
        
        // Values should be within reasonable bounds
        for &val in mutated.iter() {
            assert!(val >= -5.0 && val <= 5.0);
        }
    }
}