from sklearn.decomposition import PCA
import numpy as np
from typing import List, Tuple


class PCAService:
    def reduce(self, embeddings: List[List[float]]) -> List[Tuple[float, float]]:
        arr = np.array(embeddings)
        n_components = min(2, arr.shape[0], arr.shape[1])
        pca = PCA(n_components=n_components)
        reduced = pca.fit_transform(arr)
        if reduced.shape[1] == 1:
            reduced = np.column_stack([reduced, np.zeros(len(reduced))])
        return reduced.tolist()
