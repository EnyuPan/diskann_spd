
import numpy as np
import pandas as pd
import argparse

parser = argparse.ArgumentParser(description="Find the medoid of a csv dataset.")
parser.add_argument("csv_file", help="Path to input CSV file")
args = parser.parse_args()

def find_medoid(csv_file):
    df = pd.read_csv(csv_file, header=None)
    X = df.to_numpy(dtype=float)
    n = X.shape[0]
    if n == 0:
        raise ValueError("Dataset is empty.")
    # distances[i, j] = Euclidean distance between rows i and j
    distances = np.linalg.norm(
        X[:, np.newaxis, :] - X[np.newaxis, :, :],
        axis=2
    )
    total_distances = distances.sum(axis=1)
    medoid_idx = np.argmin(total_distances)
    return medoid_idx, X[medoid_idx], total_distances[medoid_idx]


idx, medoid, total_distance = find_medoid(args.csv_file)
print(idx) # print index of the medoid
