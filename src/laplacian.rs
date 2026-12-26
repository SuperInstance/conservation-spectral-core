use crate::{Laplacian, LaplacianType, SpectralError, MAX_VERTICES};

/// Build a Laplacian from a flat row-major transition matrix and a similarity kernel.
///
/// `transitions` is n*n row-major. `similarity` is Fn(usize, usize) -> f64.
/// Every product must be finite and not negative. The result is for the
/// undirected graph with weights `(W + W^T) / 2`. A vertex with no weight has
/// a zero row, so each one counts as its own component.
pub fn build_laplacian<F>(
    transitions: &[f64],
    n: usize,
    similarity: F,
    laplacian_type: LaplacianType,
) -> Result<Laplacian, SpectralError>
where
    F: Fn(usize, usize) -> f64,
{
    if n > MAX_VERTICES || transitions.len() != n * n {
        return Err(SpectralError::InvalidInput(
            "transitions must be n x n, n <= MAX_VERTICES",
        ));
    }
    // W[i,j] = transitions[i,j] * similarity(i,j)
    let mut w = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            w[i * n + j] = transitions[i * n + j] * similarity(i, j);
        }
    }

    if w.iter().any(|x| !(x.is_finite() && *x >= 0.0)) {
        return Err(SpectralError::InvalidInput(
            "weight is negative or not finite",
        ));
    }

    // Symmetrize W: W_sym = (W + W^T) / 2
    // This ensures the Laplacian is symmetric, required for spectral analysis.
    let mut w_sym = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            w_sym[i * n + j] = w[i * n + j] / 2.0 + w[j * n + i] / 2.0;
        }
    }

    // Degree from symmetrized W
    let mut degree_sym = vec![0.0; n];
    for i in 0..n {
        degree_sym[i] = (0..n).map(|j| w_sym[i * n + j]).sum();
    }

    if degree_sym.iter().any(|d| !d.is_finite()) {
        return Err(SpectralError::InvalidInput("degree overflows"));
    }

    let normalized = laplacian_type != LaplacianType::Unnormalized;

    let matrix = match laplacian_type {
        LaplacianType::Unnormalized => {
            // L = D - W_sym
            let mut l = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    if i == j {
                        l[i * n + j] = degree_sym[i] - w_sym[i * n + j];
                    } else {
                        l[i * n + j] = -w_sym[i * n + j];
                    }
                }
            }
            l
        }
        LaplacianType::SymmetricNormalized => {
            // L_sym = I - D^{-1/2} W_sym D^{-1/2}
            let d_inv_sqrt: Vec<f64> = degree_sym
                .iter()
                .map(|d| if *d > 0.0 { 1.0 / d.sqrt() } else { 0.0 })
                .collect();
            let mut l = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    if i == j && degree_sym[i] > 0.0 {
                        l[i * n + j] = 1.0 - d_inv_sqrt[i] * w_sym[i * n + j] * d_inv_sqrt[j];
                    } else {
                        l[i * n + j] = -d_inv_sqrt[i] * w_sym[i * n + j] * d_inv_sqrt[j];
                    }
                }
            }
            l
        }
        LaplacianType::RandomWalkNormalized => {
            // L_rw = I - D^{-1} W_sym
            let d_inv: Vec<f64> = degree_sym
                .iter()
                .map(|d| if *d > 0.0 { 1.0 / d } else { 0.0 })
                .collect();
            let mut l = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    if i == j && degree_sym[i] > 0.0 {
                        l[i * n + j] = 1.0 - d_inv[i] * w_sym[i * n + j];
                    } else {
                        l[i * n + j] = -d_inv[i] * w_sym[i * n + j];
                    }
                }
            }
            l
        }
    };

    Ok(Laplacian {
        matrix,
        degree: degree_sym,
        weights: w_sym,
        normalized,
        num_vertices: n,
    })
}

/// Build a Laplacian from a TensionGraph.
///
/// Each vertex's outgoing weights are first scaled to sum to 1 (transition
/// probabilities), so only their proportions matter. Parallel edges add up.
pub fn build_laplacian_from_graph<V, A>(
    graph: &crate::TensionGraph<V, A>,
    laplacian_type: LaplacianType,
) -> Result<Laplacian, SpectralError>
where
    V: std::clone::Clone + std::cmp::Eq + std::hash::Hash,
    A: Clone + Into<f64>,
{
    let n = graph.vertex_count();
    if n > MAX_VERTICES || graph.adjacency.len() != n {
        return Err(SpectralError::InvalidInput(
            "too many vertices, or adjacency does not match",
        ));
    }
    let mut transitions = vec![0.0; n * n];
    for (i, neighbors) in graph.adjacency.iter().enumerate() {
        let weights: Vec<(usize, f64)> = neighbors
            .iter()
            .map(|(j, w)| (*j, Clone::clone(w).into()))
            .collect();
        if weights
            .iter()
            .any(|&(j, w)| j >= n || !(w.is_finite() && w >= 0.0))
        {
            return Err(SpectralError::InvalidInput(
                "edge target or weight is not valid",
            ));
        }
        let total: f64 = weights.iter().map(|(_, w)| w).sum();
        if !total.is_finite() {
            return Err(SpectralError::InvalidInput("edge weights overflow"));
        }
        if total > 0.0 {
            for (j, w) in weights {
                transitions[i * n + j] += w / total;
            }
        }
    }
    build_laplacian(&transitions, n, |_, _| 1.0, laplacian_type)
}

/// Convert Laplacian to a nalgebra DMatrix.
pub fn to_nalgebra(lap: &Laplacian) -> nalgebra::DMatrix<f64> {
    nalgebra::DMatrix::from_row_slice(lap.num_vertices, lap.num_vertices, &lap.matrix)
}
