import numpy as np
import scipy.spatial
from numba import jit

@jit(nopython=True)
def compute_cost_matrix(X, Y, metric='euclidean'):
    """
    Compute the cost matrix of two feature sequences
    """
    X, Y = np.atleast_2d(X, Y)
    C = scipy.spatial.distance.cdist(X.T, Y.T, metric=metric)

    return C

@jit(nopython=True)
def compute_accumulated_cost_matrix(C, window_size=10):
    """
    Compute the accumulated cost matrix given the cost matrix
    """
    N = C.shape[0]
    M = C.shape[1]
    D = np.full((N, M), np.inf, dtype=np.float64) # Initialize with infinity

    # Assume square-ish matrix for simplicity
    assert abs(N - M) <= window_size, "window_size is too small for sequences of this size difference."

    D[0, 0] = C[0, 0]

    for n in range(N):
        # Only compute cells from m_start to m_end
        m_start = max(0, n - window_size)
        m_end = min(M, n + window_size)

        # Adjust start and end for the first row and column
        if n == 0:
            m_start = 1

        for m in range(m_start, m_end):
            # The classic DTW recurrence relation, but only for valid cells
            D[n, m] = C[n, m] + min(D[n - 1, m], D[n, m - 1], D[n - 1, m - 1])

    for m in range(1, min(M, window_size + 1)):
        D[0, m] = D[0, m - 1] + C[0, m]

    return D

@jit(nopython=True)
def compute_optimal_warping_path(D):
    """
    Compute the warping path given an accumulated cost matrix
    """
    N = D.shape[0]
    M = D.shape[1]
    n = N - 1
    m = M - 1
    P = [(n , m)]

    while n > 0 or m > 0:
        if n == 0:
            cell = (0, m - 1)
        elif m == 0:
            cell = (n - 1, 0)
        else:
            val = min(D[n - 1, m - 1], D[n - 1, m], D[n, m - 1])
            if val == D[n - 1, m - 1]:
                cell = (n - 1, m - 1)
            elif val == D[n - 1, m]:
                cell = (n - 1, m)
            else:
                cell = (n , m - 1)

        P.append(cell)
        (n, m) = cell
    P.reverse()

    return np.array(P)

def dtw(X, Y, metric='euclidean', window_size=10):
    """
    Full implementation of DTW
    """
    C = compute_cost_matrix(X=X, Y=Y, metric=metric)
    D = compute_accumulated_cost_matrix(C=C, window_size=window_size)
    P = compute_optimal_warping_path(D=D)

    return D, P