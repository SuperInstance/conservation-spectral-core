use crate::{
    Anomaly, AnomalyType, ConservationRatio, ConservationReport, EigenDecomposition, Fix,
    Laplacian, SpectralError, SpectralFingerprint, TensionGraph,
};
use std::hash::Hash;

/// True when eigenvalue `k` is repeated, so its eigenvector is not unique.
fn repeated(eigen: &EigenDecomposition, k: usize) -> bool {
    let e = &eigen.eigenvalues;
    let scale = e.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
    let near = |j: usize| (e[j] - e[k]).abs() <= 1e-8 * scale;
    // The last pair of a partial decomposition may repeat outside it.
    (k > 0 && near(k - 1))
        || (k + 1 < e.len() && near(k + 1))
        || (k + 1 == e.len() && e.len() < eigen.num_vertices)
}

/// How much `f` varies along the edges: `sum w_ij (f_i - f_j)^2 / sum f_i^2`.
/// 0 means `f` is constant on every connected component. `None` if `f` is zero.
pub(crate) fn edge_variation(lap: &Laplacian, f: &[f64]) -> Option<f64> {
    let n = lap.num_vertices;
    let size = f.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if size == 0.0 {
        return None;
    }
    let g: Vec<f64> = f.iter().map(|x| x / size).collect();
    let mut energy = 0.0;
    for i in 0..n {
        for j in (i + 1)..n {
            energy += lap.weights[i * n + j] * (g[i] - g[j]).powi(2);
        }
    }
    let out = energy / g.iter().map(|x| x * x).sum::<f64>();
    out.is_finite().then_some(out)
}

pub(crate) fn check_attribute(lap: &Laplacian, attribute: &[f64]) -> Result<(), SpectralError> {
    let n = lap.num_vertices;
    if n == 0 || lap.weights.len() != n * n || attribute.len() != n {
        return Err(SpectralError::InvalidInput(
            "need one attribute value per vertex",
        ));
    }
    if attribute.iter().any(|x| !x.is_finite()) {
        return Err(SpectralError::InvalidInput("attribute value is not finite"));
    }
    Ok(())
}

/// Conservation ratio of an attribute in eigenmode `k`: with `f_i` = eigenvector
/// component times attribute value, `sum w_ij (f_i - f_j)^2 / sum f_i^2`.
/// Low means conserved along the edges. Renumbering vertices does not change it.
///
/// It is `NotKnown` when the eigenvalue is repeated (the eigenvector could be any
/// mix) or when `f` is zero.
pub fn conservation_ratio(
    lap: &Laplacian,
    eigen: &EigenDecomposition,
    attribute: &[f64],
    k: usize,
) -> Result<f64, SpectralError> {
    check_attribute(lap, attribute)?;
    let phi = eigen
        .eigenvectors
        .get(k)
        .filter(|v| v.len() == lap.num_vertices && k < eigen.eigenvalues.len())
        .ok_or(SpectralError::InvalidInput(
            "no such eigenvector for this graph",
        ))?;
    if repeated(eigen, k) {
        return Err(SpectralError::NotKnown("repeated eigenvalue"));
    }
    let f: Vec<f64> = phi.iter().zip(attribute).map(|(p, a)| p * a).collect();
    edge_variation(lap, &f).ok_or(SpectralError::NotKnown("mode-weighted attribute is zero"))
}

/// Ratios for all eigenvectors. Undefined ones are `None`.
pub fn conservation_ratios(
    lap: &Laplacian,
    eigen: &EigenDecomposition,
    attribute: &[f64],
    attribute_name: &str,
) -> Result<Vec<ConservationRatio>, SpectralError> {
    check_attribute(lap, attribute)?;
    (0..eigen.eigenvalues.len())
        .map(|k| {
            let ratio = match conservation_ratio(lap, eigen, attribute, k) {
                Ok(r) => Some(r),
                Err(SpectralError::NotKnown(_)) => None,
                Err(e) => return Err(e),
            };
            Ok(ConservationRatio {
                eigenvector_index: k,
                eigenvalue: eigen.eigenvalues[k],
                ratio,
                attribute_name: attribute_name.to_string(),
            })
        })
        .collect()
}

/// Detect anomalies: vertices where eigenvector component deviates significantly.
/// Z-scores of every eigenvector after the first; repeated eigenvalues are
/// skipped. A z-score cannot exceed `sqrt(n - 1)`, so with a threshold of 2
/// nothing can be reported for five vertices or fewer.
pub fn detect_anomalies<V, A>(
    graph: &TensionGraph<V, A>,
    eigen: &EigenDecomposition,
    threshold: f64,
) -> Result<Vec<Anomaly>, SpectralError>
where
    V: Clone + Eq + Hash,
    A: Clone,
{
    let n = graph.vertex_count();
    if !(threshold.is_finite() && threshold >= 0.0) {
        return Err(SpectralError::InvalidInput(
            "threshold must be finite and not negative",
        ));
    }
    if n == 0
        || eigen.eigenvectors.len() != eigen.eigenvalues.len()
        || eigen.eigenvectors.iter().any(|v| v.len() != n)
    {
        return Err(SpectralError::InvalidInput(
            "decomposition does not match the graph",
        ));
    }

    let mut anomalies = Vec::new();

    // Check each significant eigenvector (skip eigenvalue 0 — constant vector)
    for k in 1..eigen.eigenvectors.len().min(n) {
        if repeated(eigen, k) {
            continue;
        }
        let phi = &eigen.eigenvectors[k];
        let mean = phi.iter().sum::<f64>() / n as f64;
        let std = {
            let var = phi.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
            var.sqrt()
        };

        if std < 1e-10 {
            continue;
        }

        for (i, &val) in phi.iter().enumerate() {
            let z_score = (val - mean) / std;
            if z_score.abs() > threshold {
                anomalies.push(Anomaly {
                    vertex_index: i,
                    score: z_score,
                    anomaly_type: if k == 1 {
                        AnomalyType::ConservationViolation
                    } else {
                        AnomalyType::SpectralOutlier
                    },
                    description: format!(
                        "Vertex {} has z-score {:.3} in eigenvector {} (eigenvalue {:.4})",
                        i, z_score, k, eigen.eigenvalues[k]
                    ),
                });
            }
        }
    }

    Ok(anomalies)
}

/// Compute spectral fingerprint from eigendecomposition.
pub fn spectral_fingerprint(eigen: &EigenDecomposition) -> SpectralFingerprint {
    let evals = &eigen.eigenvalues;
    let n = evals.len();

    if n == 0 {
        return SpectralFingerprint {
            eigenvalue_histogram: vec![],
            spectral_entropy: 0.0,
            effective_dimension: 0.0,
            gap_profile: vec![],
            conservation_profile: vec![],
        };
    }

    // Eigenvalue histogram (binned into sqrt(n) bins)
    let n_bins = (n as f64).sqrt().ceil() as usize;
    let emin = evals.iter().cloned().fold(f64::INFINITY, f64::min);
    let emax = evals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = emax - emin;
    let bin_width = if range > 1e-15 {
        range / n_bins as f64
    } else {
        1.0
    };
    let histogram: Vec<f64> = (0..n_bins)
        .map(|b| {
            evals
                .iter()
                .filter(|&&e| {
                    e >= emin + b as f64 * bin_width
                        && (b + 1 == n_bins || e < emin + (b + 1) as f64 * bin_width)
                })
                .count() as f64
        })
        .collect();

    // Spectral entropy: H = -Σ p_i log(p_i) where p_i = |λ_i| / Σ |λ_i|
    let total: f64 = evals.iter().map(|e| e.abs()).sum();
    let entropy = if total > 1e-15 {
        evals
            .iter()
            .map(|&e| {
                let p = e.abs() / total;
                if p > 1e-15 {
                    -p * p.ln()
                } else {
                    0.0
                }
            })
            .sum()
    } else {
        0.0
    };

    let effective_dim = if total > 1e-15 { entropy.exp() } else { 0.0 };

    // Gap profile
    let gaps: Vec<f64> = evals.windows(2).map(|w| w[1] - w[0]).collect();

    SpectralFingerprint {
        eigenvalue_histogram: histogram,
        spectral_entropy: entropy,
        effective_dimension: effective_dim,
        gap_profile: gaps,
        conservation_profile: vec![], // filled by caller
    }
}

/// Lower bound `lambda_2 / 2` on the Cheeger constant of the graph the
/// Laplacian was built from: cut weight over vertex count of the smaller side
/// (unnormalized), or over its degree sum (normalized). `None` below two values.
pub fn cheeger_lower_bound(eigen: &EigenDecomposition) -> Option<f64> {
    eigen.eigenvalues.get(1).map(|l| l.max(0.0) / 2.0)
}

/// Suggest corrections for detected anomalies.
pub fn suggest_correction<V, A>(graph: &TensionGraph<V, A>, anomaly: &Anomaly) -> Vec<Fix>
where
    V: Clone + Eq + Hash,
    A: Clone + Into<f64>,
{
    let mut fixes = Vec::new();

    // Look at edges incident to the anomalous vertex
    let vi = anomaly.vertex_index;
    if vi >= graph.vertex_count() || vi >= graph.adjacency.len() {
        return fixes;
    }
    {
        let neighbors = &graph.adjacency[vi];
        let has_incoming = graph.adjacency.iter().flatten().any(|(j, _)| *j == vi);
        if neighbors.is_empty() && !has_incoming {
            fixes.push(Fix {
                description: format!("Vertex {} is isolated — consider adding edges", vi),
                confidence: 0.8,
                suggested_weight: Some(1.0),
                edge: None,
            });
        } else {
            // Suggest adjusting edge weights to reduce the anomaly
            let total_weight: f64 = neighbors.iter().map(|(_, w)| Clone::clone(w).into()).sum();
            let avg_weight = total_weight / neighbors.len() as f64;

            for &(j, ref w) in neighbors {
                let w_f64: f64 = Clone::clone(w).into();
                if (w_f64 - avg_weight).abs() > avg_weight * 0.5 {
                    fixes.push(Fix {
                        description: format!(
                            "Edge {}→{} weight {:.3} deviates significantly from average {:.3}",
                            vi, j, w_f64, avg_weight
                        ),
                        confidence: 0.6,
                        suggested_weight: Some(avg_weight),
                        edge: Some((vi, j)),
                    });
                }
            }
        }
    }

    if fixes.is_empty() {
        fixes.push(Fix {
            description: format!(
                "Anomaly at vertex {} with score {:.3} — investigate manually",
                anomaly.vertex_index, anomaly.score
            ),
            confidence: 0.3,
            suggested_weight: None,
            edge: None,
        });
    }

    fixes
}

/// Full analysis: graph, unnormalized Laplacian, eigendecomposition, report.
///
/// If the graph has no attribute of this name, that is an error.
pub fn analyze<V, A>(
    graph: &TensionGraph<V, A>,
    attribute_name: &str,
) -> Result<ConservationReport, SpectralError>
where
    V: Clone + Eq + Hash,
    A: Clone + Into<f64>,
{
    let lap =
        crate::laplacian::build_laplacian_from_graph(graph, crate::LaplacianType::Unnormalized)?;
    let eigen = crate::eigen::eigendecompose(&lap)?;
    let attribute = graph
        .vertex_attributes
        .get(attribute_name)
        .ok_or(SpectralError::InvalidInput("no attribute of that name"))?;

    let ratios = conservation_ratios(&lap, &eigen, attribute, attribute_name)?;
    let anomalies = detect_anomalies(graph, &eigen, 2.0)?;
    let mut fingerprint = spectral_fingerprint(&eigen);
    fingerprint.conservation_profile = ratios.iter().map(|r| r.ratio).collect();

    Ok(ConservationReport {
        ratios,
        anomalies,
        spectral_gap: eigen.eigenvalues.get(1).copied(),
        cheeger_lower_bound: cheeger_lower_bound(&eigen),
        fingerprint,
    })
}
