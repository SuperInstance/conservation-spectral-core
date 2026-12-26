use crate::{EigenDecomposition, Laplacian, LaplacianType, SpectralError, MAX_VERTICES};
use nalgebra::DMatrix;

/// Eigen pairs of a symmetric matrix, sorted by eigenvalue.
fn symmetric(matrix: &[f64], n: usize) -> Result<Vec<(f64, Vec<f64>)>, SpectralError> {
    if n == 0 || n > MAX_VERTICES || matrix.len() != n * n {
        return Err(SpectralError::InvalidInput(
            "matrix must be n x n, 0 < n <= MAX_VERTICES",
        ));
    }
    if matrix.iter().any(|x| !x.is_finite()) {
        return Err(SpectralError::InvalidInput("matrix entry is not finite"));
    }
    let scale = matrix.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for i in 0..n {
        for j in 0..i {
            if (matrix[i * n + j] - matrix[j * n + i]).abs() > 1e-9 * scale {
                return Err(SpectralError::InvalidInput("matrix is not symmetric"));
            }
        }
    }
    let eig = DMatrix::from_row_slice(n, n, matrix)
        .try_symmetric_eigen(f64::EPSILON, 100 * n + 1000)
        .ok_or(SpectralError::NoConvergence)?;
    let mut pairs: Vec<(f64, Vec<f64>)> = (0..n)
        .map(|k| {
            (
                eig.eigenvalues[k],
                eig.eigenvectors.column(k).iter().copied().collect(),
            )
        })
        .collect();
    if pairs.iter().any(|p| !p.0.is_finite()) {
        return Err(SpectralError::NoConvergence);
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(pairs)
}

fn decomposition(
    pairs: Vec<(f64, Vec<f64>)>,
    laplacian_type: LaplacianType,
    n: usize,
) -> EigenDecomposition {
    let (eigenvalues, eigenvectors) = pairs.into_iter().unzip();
    EigenDecomposition {
        eigenvalues,
        eigenvectors,
        laplacian_type,
        num_vertices: n,
    }
}

/// Full eigendecomposition, eigenvalues ascending, eigenvectors of unit length.
///
/// A random-walk Laplacian is not symmetric. It is solved through the symmetric
/// matrix `D^1/2 L D^-1/2`, which has the same eigenvalues.
pub fn eigendecompose(lap: &Laplacian) -> Result<EigenDecomposition, SpectralError> {
    let n = lap.num_vertices;
    if n == 0 || n > MAX_VERTICES || lap.matrix.len() != n * n || lap.degree.len() != n {
        return Err(SpectralError::InvalidInput("Laplacian has the wrong shape"));
    }
    let kind = if lap.normalized {
        LaplacianType::SymmetricNormalized
    } else {
        LaplacianType::Unnormalized
    };
    match symmetric(&lap.matrix, n) {
        Err(SpectralError::InvalidInput("matrix is not symmetric")) if lap.normalized => {}
        other => return Ok(decomposition(other?, kind, n)),
    }
    let root: Vec<f64> = lap
        .degree
        .iter()
        .map(|&d| if d > 0.0 { d.sqrt() } else { 1.0 })
        .collect();
    let mut s = lap.matrix.clone();
    for i in 0..n {
        for j in 0..n {
            s[i * n + j] *= root[i] / root[j];
        }
    }
    let mut pairs = symmetric(&s, n)?;
    for (_, v) in &mut pairs {
        for (x, r) in v.iter_mut().zip(&root) {
            *x /= r;
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
    }
    Ok(decomposition(pairs, LaplacianType::RandomWalkNormalized, n))
}

/// The eigenvalue of largest absolute value of a symmetric matrix, with its
/// eigenvector. Computed by full decomposition; `_max_iters` and `_tolerance`
/// are kept for compatibility and ignored.
pub fn power_iteration(
    matrix: &[f64],
    n: usize,
    _max_iters: usize,
    _tolerance: f64,
) -> Result<(f64, Vec<f64>), SpectralError> {
    symmetric(matrix, n)?
        .into_iter()
        .max_by(|a, b| a.0.abs().total_cmp(&b.0.abs()))
        .ok_or(SpectralError::InvalidInput("empty matrix"))
}

/// The `k` smallest eigen pairs of a symmetric matrix. The matrix is dense, so
/// this is a full decomposition, not a Lanczos iteration; `_max_iters` is ignored.
pub fn lanczos_iteration(
    matrix: &[f64],
    n: usize,
    k: usize,
    _max_iters: usize,
) -> Result<EigenDecomposition, SpectralError> {
    let mut pairs = symmetric(matrix, n)?;
    pairs.truncate(k);
    Ok(decomposition(pairs, LaplacianType::Unnormalized, n))
}
