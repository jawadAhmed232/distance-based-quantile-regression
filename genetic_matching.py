"""
Genetic matching implementation inspired by Niels' code
"""
import numpy as np
import pandas as pd
from deap import base, creator, tools, algorithms
from functools import partial
from sklearn.covariance import LedoitWolf

def get_covariance_matrix(X_train):
    """
    Compute regularized covariance matrix for Mahalanobis distance
    Using Ledoit-Wolf shrinkage for numerical stability
    """
    # Use Ledoit-Wolf covariance estimation for better numerical stability
    lw = LedoitWolf()
    cov_matrix = lw.fit(X_train).covariance_
    
    # Compute inverse square root for Mahalanobis distance
    try:
        # Eigendecomposition for stable inverse square root
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        # Regularize small eigenvalues
        eigenvalues = np.maximum(eigenvalues, 1e-6)
        # Compute inverse square root
        S_inv_half = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    except np.linalg.LinAlgError:
        # Fallback to identity matrix if computation fails
        print("Warning: Covariance matrix computation failed, using identity matrix")
        S_inv_half = np.eye(X_train.shape[1])
    
    return S_inv_half

def genetic_matching_fitness(individual, X_train, X_test_sample, S_inv_half, n_matches=5):
    """
    Fitness function for genetic algorithm - adapted from Niels' code
    """
    weights = np.array(individual)
    W = np.diag(weights**2)
    
    # Compute weighted Mahalanobis distances
    distances = np.zeros(len(X_train))
    X_test_values = X_test_sample.values[0] if hasattr(X_test_sample, 'values') else X_test_sample
    X_train_values = X_train.values if hasattr(X_train, 'values') else X_train
    
    for i in range(len(X_train)):
        diff = X_train_values[i] - X_test_values
        # Handle NaN values
        if np.any(np.isnan(diff)):
            distances[i] = np.inf
            continue
            
        # Mahalanobis distance with feature weights
        transformed_diff = S_inv_half.T @ diff
        weighted_diff = W @ transformed_diff
        final_diff = S_inv_half @ weighted_diff
        distances[i] = np.sqrt(np.dot(diff, final_diff))
    
    # Get closest matches
    valid_distances = distances[~np.isinf(distances)]
    if len(valid_distances) >= n_matches:
        closest_distances = np.sort(valid_distances)[:n_matches]
    else:
        closest_distances = valid_distances
    
    # Fitness is negative mean of closest distances (minimize)
    return (-np.mean(closest_distances),) if len(closest_distances) > 0 else (float('inf'),)

def perform_genetic_matching(X_train, X_test_sample, S_inv_half, n_matches=5, 
                           population_size=50, n_generations=30):
    """
    Perform genetic matching to find optimal feature weights
    Adapted from Niels' implementation
    """
    n_features = X_train.shape[1]
    
    # DEAP setup - ensure clean slate
    if hasattr(creator, "FitnessMin"):
        del creator.FitnessMin
    if hasattr(creator, "Individual"):
        del creator.Individual
        
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)
    
    toolbox = base.Toolbox()
    toolbox.register("attr_float", np.random.uniform, 0, 1)
    toolbox.register("individual", tools.initRepeat, creator.Individual, 
                    toolbox.attr_float, n=n_features)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    
    # Genetic operators
    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, indpb=0.2)
    toolbox.register("select", tools.selTournament, tournsize=3)
    
    # Register fitness function
    toolbox.register("evaluate", partial(genetic_matching_fitness,
                                        X_train=X_train,
                                        X_test_sample=X_test_sample,
                                        S_inv_half=S_inv_half,
                                        n_matches=n_matches))
    
    # Run genetic algorithm
    population = toolbox.population(n=population_size)
    
    # Evolution
    for gen in range(n_generations):
        offspring = algorithms.varAnd(population, toolbox, cxpb=0.7, mutpb=0.2)
        fits = toolbox.map(toolbox.evaluate, offspring)
        
        for fit, ind in zip(fits, offspring):
            ind.fitness.values = fit
        
        population[:] = toolbox.select(offspring, len(population))
    
    # Get best individual
    best_individual = tools.selBest(population, k=1)[0]
    best_weights = np.array(best_individual)
    
    # Calculate final distances with best weights
    X_train_values = X_train.values if hasattr(X_train, 'values') else X_train
    X_test_values = X_test_sample.values[0] if hasattr(X_test_sample, 'values') else X_test_sample
    
    weighted_distances = np.zeros(len(X_train))
    for i in range(len(X_train)):
        diff = X_train_values[i] - X_test_values
        weighted_diff = diff * best_weights
        weighted_distances[i] = np.sqrt(np.sum(weighted_diff**2))
    
    # Get matched indices
    matched_indices = np.argsort(weighted_distances)[:n_matches]
    distances = weighted_distances[matched_indices]
    
    # Calculate weights (inverse distance)
    weights = 1 / (distances + 1e-6)
    weights = weights / weights.sum()
    
    return matched_indices, weights, best_weights

def compute_gm_distance_features(X_train, X_test, y_train, config):
    """
    Compute distance features using genetic matching approach
    """
    print("Computing genetic matching distances...")
    
    # Get covariance matrix
    S_inv_half = get_covariance_matrix(X_train)
    
    distance_features = {
        'gm_mean_distance': [],
        'gm_min_distance': [],
        'gm_max_distance': [],
        'gm_std_distance': [],
        'gm_weighted_distance': []
    }
    
    neighbor_stats = {
        'gm_neighbor_mean': [],
        'gm_neighbor_std': [],
        'gm_neighbor_min': [],
        'gm_neighbor_max': [],
        'gm_neighbor_range': []
    }
    
    # Process each test sample
    for idx in range(len(X_test)):
        if idx % 100 == 0:
            print(f"  Processing test sample {idx}/{len(X_test)}")
        
        X_test_sample = X_test.iloc[idx:idx+1]
        
        # Perform genetic matching
        matched_indices, weights, feature_weights = perform_genetic_matching(
            X_train, X_test_sample, S_inv_half, 
            n_matches=config['N_OF_MATCHES'],
            population_size=30,  # Reduced for speed
            n_generations=20     # Reduced for speed
        )
        
        # Get distances to matched samples
        X_train_values = X_train.values if hasattr(X_train, 'values') else X_train
        X_test_values = X_test_sample.values[0] if hasattr(X_test_sample, 'values') else X_test_sample
        
        distances = []
        for idx_train in matched_indices:
            diff = X_train_values[idx_train] - X_test_values
            weighted_diff = diff * feature_weights
            dist = np.sqrt(np.sum(weighted_diff**2))
            distances.append(dist)
        
        distances = np.array(distances)
        
        # Store distance statistics
        distance_features['gm_mean_distance'].append(np.mean(distances))
        distance_features['gm_min_distance'].append(np.min(distances))
        distance_features['gm_max_distance'].append(np.max(distances))
        distance_features['gm_std_distance'].append(np.std(distances))
        distance_features['gm_weighted_distance'].append(np.average(distances, weights=weights))
        
        # Get neighbor target statistics
        neighbor_targets = y_train.iloc[matched_indices].values
        neighbor_stats['gm_neighbor_mean'].append(np.mean(neighbor_targets))
        neighbor_stats['gm_neighbor_std'].append(np.std(neighbor_targets))
        neighbor_stats['gm_neighbor_min'].append(np.min(neighbor_targets))
        neighbor_stats['gm_neighbor_max'].append(np.max(neighbor_targets))
        neighbor_stats['gm_neighbor_range'].append(np.max(neighbor_targets) - np.min(neighbor_targets))
    
    # Convert to arrays
    for key in distance_features:
        distance_features[key] = np.array(distance_features[key])
    for key in neighbor_stats:
        neighbor_stats[key] = np.array(neighbor_stats[key])
    
    return distance_features, neighbor_stats