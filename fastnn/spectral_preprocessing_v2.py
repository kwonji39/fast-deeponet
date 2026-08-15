"""Rank-safe spectral preprocessing (v2): float64 thin SVD with a train-only
numerical-rank cap and an exact orthogonal residual.

Fixes the NSE failure mode of calculate_predefined_matrix: when the requested
factor dimension exceeds the numerical rank of the training branch matrix, the
Gram-trick construction divides by near-zero eigenvalues and returns a
non-orthonormal Q, making the residual numerical noise. Here

    X = U diag(sigma) V^T   (float64, thin),
    r_num = #{i : sigma_i > SIGMA_RTOL * sigma_1},
    r_eff = min(r_requested, r_num),   Q = V[:, :r_eff],
    W = Q / sqrt(p),   A_hat = sqrt(p) Q^T  (exact => e_hat = (I - QQ^T) x).

SIGMA_RTOL is fixed a priori at 1e-6: branch data are stored in float32
(machine epsilon ~1.2e-7), so singular directions below 1e-6 relative
amplitude are not resolvable in the inputs. The rule uses the training split
only. The stock function is untouched; callers opt in explicitly.
"""

import numpy as np

SIGMA_RTOL = 1e-6


def calculate_predefined_matrix_svd(unlabelled_x, r_bar, sigma_rtol=SIGMA_RTOL,
                                    return_info=False):
    X = np.asarray(unlabelled_x, dtype=np.float64)
    n, p = X.shape
    _, sigma, vt = np.linalg.svd(X, full_matrices=False)
    r_num = int(np.sum(sigma > sigma_rtol * sigma[0]))
    r_eff = max(1, min(int(r_bar), r_num))
    q = vt[:r_eff].T                                  # p x r_eff, orthonormal
    dp_matrix = (q / np.sqrt(p)).astype(np.float32)
    rs_matrix = (np.sqrt(p) * q.T).astype(np.float32)
    if not return_info:
        return dp_matrix, rs_matrix
    info = {
        "n": int(n), "p": int(p), "r_requested": int(r_bar),
        "r_num": r_num, "r_eff": r_eff, "sigma_rtol": float(sigma_rtol),
        "sigma_ratio_at_r_eff": float(sigma[r_eff - 1] / sigma[0]),
        "sigma_head": [float(s) for s in sigma[:min(20, sigma.size)]],
    }
    return dp_matrix, rs_matrix, info
