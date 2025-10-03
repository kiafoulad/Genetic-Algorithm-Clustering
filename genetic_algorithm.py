import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import pairwise_distances_argmin_min
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load data
file_path = 'C:/Dry_Bean_Dataset.xlsx'
data = pd.read_excel(file_path)

# Display initial info about the data
data.info()
data.head()

# Check for null values
null_values = data.isnull().sum()
print(null_values)

# Drop rows with null values
data = data.dropna()

# Label encode the class column
label_encoder = LabelEncoder()
data['Class'] = label_encoder.fit_transform(data['Class'])

# Identify and remove outliers using z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=np.number)))
data = data[(z_scores < 3).all(axis=1)]

# Display info about the cleaned data
data.info()
data.head()

# Define fitness function to minimize Euclidean distance within clusters
def fitness(centroids, data_points):
    closest, _ = pairwise_distances_argmin_min(data_points, centroids)
    distances = np.linalg.norm(data_points - centroids[closest], axis=1)
    return np.sum(distances)

# Initialize population with random centroids
def initialize_population(data, num_clusters, population_size):
    population = []
    for _ in range(population_size):
        centroids = data.sample(n=num_clusters).to_numpy()
        population.append(centroids)
    return population

# Evaluate the fitness of each individual in the population
def evaluate_population(population, data):
    fitness_values = []
    for centroids in population:
        fitness_value = fitness(centroids, data)
        fitness_values.append(fitness_value)
    return fitness_values

# Select the best parents based on their fitness values
def selection(population, fitness_values, num_parents):
    selected_indices = np.argsort(fitness_values)[:num_parents]
    return [population[i] for i in selected_indices]

# Perform crossover to create new offspring
def crossover(parents, offspring_size):
    offspring = []
    for k in range(offspring_size):
        parent1_idx = k % len(parents)
        parent2_idx = (k + 1) % len(parents)
        crossover_point = np.random.randint(low=0, high=parents[0].shape[0])
        offspring.append(np.vstack((parents[parent1_idx][:crossover_point, :], parents[parent2_idx][crossover_point:, :])))
    return offspring

# Apply mutation to maintain diversity
def mutation(offspring):
    for idx in range(len(offspring)):
        if np.random.rand() < 0.1:  # 10% mutation rate
            i = np.random.randint(low=0, high=offspring[idx].shape[0])
            j = np.random.randint(low=0, high=offspring[idx].shape[1])
            offspring[idx][i, j] += np.random.normal()
    return offspring

# Replace old population with new population
def replace_population(population, offspring, fitness_values, new_fitness_values):
    combined = population + offspring
    combined_fitness = fitness_values + new_fitness_values
    selected_indices = np.argsort(combined_fitness)[:len(population)]
    return [combined[i] for i in selected_indices]

# Genetic algorithm for clustering
def genetic_algorithm(data, num_clusters, population_size, num_generations, num_parents):
    population = initialize_population(data, num_clusters, population_size)
    for generation in range(num_generations):
        fitness_values = evaluate_population(population, data)
        parents = selection(population, fitness_values, num_parents)
        offspring_size = population_size - len(parents)
        offspring = crossover(parents, offspring_size)
        offspring = mutation(offspring)
        new_fitness_values = evaluate_population(offspring, data)
        population = replace_population(population, offspring, fitness_values, new_fitness_values)
    return population

# Extract data points for clustering
data_points = data.drop(columns=['Class']).to_numpy()

# Run genetic algorithm
num_clusters = 7  # Number of clusters
population_size = 50  # Size of the population
num_generations = 100  # Number of generations
num_parents = 20  # Number of parents

# Initialize population with the correct DataFrame input
final_population = genetic_algorithm(data.drop(columns=['Class']), num_clusters, population_size, num_generations, num_parents)

# Select the best solution
fitness_values = evaluate_population(final_population, data_points)
best_solution_idx = np.argmin(fitness_values)
best_solution = final_population[best_solution_idx]

# Display the best centroids found
print("Best centroids:\n", best_solution)

# Compare with k-means
kmeans = KMeans(n_clusters=num_clusters, random_state=0).fit(data_points)
kmeans_centroids = kmeans.cluster_centers_

# Plot results
plt.scatter(data_points[:, 0], data_points[:, 1], c='gray', s=10, label='Data Points')
plt.scatter(best_solution[:, 0], best_solution[:, 1], c='red', s=100, label='GA Centroids')
plt.scatter(kmeans_centroids[:, 0], kmeans_centroids[:, 1], c='blue', s=100, label='K-Means Centroids')
plt.legend()
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('Genetic Algorithm vs K-Means Clustering')
plt.show()
