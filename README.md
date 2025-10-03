# Genetic Algorithm for Clustering Optimization

This project features a complete implementation of a Genetic Algorithm (GA) from scratch in Python to solve a data clustering problem. The algorithm is designed to find optimal cluster centroids for the Dry Bean Dataset and its performance is benchmarked against the traditional K-Means algorithm from Scikit-learn.

## Key Features

- **Implemented from Scratch:** The core components of the Genetic Algorithm, including selection, crossover, and mutation, were developed without relying on high-level optimization libraries.
- **Custom Fitness Function:** A fitness function was engineered to minimize the total intra-cluster Euclidean distance, directly addressing the objective of clustering.
- **Performance Benchmark:** The final centroids discovered by the GA are visually and analytically compared against those found by the standard K-Means algorithm.
- **Data Preprocessing:** The pipeline includes robust data cleaning, outlier removal using Z-scores, and label encoding.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- SciPy

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/genetic-algorithm-clustering.git](https://github.com/your-username/genetic-algorithm-clustering.git)
    ```
2.  **Navigate to the project directory:**
    ```bash
    cd genetic-algorithm-clustering
    ```
3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

To run the project and see the final visualization, execute the main script from your terminal:
```bash
python your_script_name.py
```
*(Note: Replace `your_script_name.py` with the actual name of your Python file.)*

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.