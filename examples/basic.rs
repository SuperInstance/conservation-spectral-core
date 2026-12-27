//! Basic example for `conservation-spectral-core`, from the README quick-start (verified as a doctest where the crate includes it).
#![allow(unused_variables, unused_mut)]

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
