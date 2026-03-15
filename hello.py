from sklearn.cluster import KMeans
import numpy as np

# Sample data
X = np.array([[1, 2], [1, 4], [1, 0], [10, 2], [10, 4], [10, 0]])

# Create and fit the model (Asking for 2 clusters)
kmeans = KMeans(n_clusters=2, random_state=0).fit(X)

print(kmeans.labels_) # Output: [1 1 1 0 0 0]