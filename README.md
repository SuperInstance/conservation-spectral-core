# conservation-spectral-core

Spectral analysis of tension graphs for anomaly detection and fingerprinting — implemented in Rust.

## Features

- **Tension graphs** — generic weighted graphs with vertex attributes
- **Laplacian computation** — unnormalized, symmetric-normalized, and random-walk-normalized
- **Eigen decomposition** — eigenvalues and eigenvectors for spectral analysis
- **Conservation ratios** — how much an attribute, weighted by each mode, varies along the edges
- **Outlier detection** — z-scores of eigenvector components
- **Spectral fingerprinting** — eigenvalue histograms, spectral entropy, effective dimension, gap profiles
- **Cheeger bound** — `lambda_2 / 2`, a lower bound on the Cheeger constant

## Good to know

- Matrices are dense; at most 4096 vertices.
- Graphs are treated as undirected: each vertex's outgoing weights are scaled to sum to 1, then averaged with the reverse direction.
- A ratio is `None` when its eigenvalue is repeated, because the eigenvector is then not unique.
- A z-score cannot exceed `sqrt(n - 1)`, so `analyze` (threshold 2) reports nothing for five vertices or fewer.

## Usage

```rust
use conservation_spectral_core::{conservation, TensionGraph};

fn main() -> Result<(), conservation_spectral_core::SpectralError> {
    // Build a tension graph
    let mut graph: TensionGraph<&str, f64> = TensionGraph::new();
    graph.add_edge("a", "b", 1.0);
    graph.add_edge("b", "c", 2.0);
    graph.add_edge("c", "a", 1.5);

    // Add vertex attributes
    graph.add_attribute("importance", vec![1.0, 2.0, 1.5]);

    // Full conservation report with outliers and fingerprint
    let report = conservation::analyze(&graph, "importance")?;

    println!("Spectral gap: {:?}", report.spectral_gap);
    println!("Cheeger lower bound: {:?}", report.cheeger_lower_bound);
    println!("Anomalies found: {}", report.anomalies.len());
    Ok(())
}
```

## Installation

```toml
[dependencies]
conservation-spectral-core = "0.2"
```

## Limitations

This is a 0.x research-grade crate: the API may change between minor versions, and it has not been independently audited. Where results are numerical, they are computed in floating point with tolerances, so validate against your own references before relying on them in production.

## Links

- API docs: https://docs.rs/conservation-spectral-core
- crates.io: https://crates.io/crates/conservation-spectral-core

## License

MIT

Part of the [SuperInstance OpenConstruct](https://github.com/SuperInstance/OpenConstruct) ecosystem.
