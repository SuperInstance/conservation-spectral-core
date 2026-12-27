//! Proving-ground harness for `conservation-spectral-core`: runs the README quick-start workload
//! 20 times, asserting its checks every iteration, and prints a deterministic
//! iteration count plus measured wall time. Same count on every machine;
//! elapsed time is the measured part. See docs/THOR-PROVING-GROUND.md.
#![allow(unused_variables, unused_mut)]

use conservation_spectral_core::{conservation, TensionGraph};

fn main() {
    let iterations: u64 = 20;
    let start = std::time::Instant::now();
    let mut count_checksum: u64 = 0;
    for i in 0..iterations {
        count_checksum += i + 1;
        (|| -> Result<(), conservation_spectral_core::SpectralError> {
            // Build a tension graph
            let mut graph: TensionGraph<&str, f64> = TensionGraph::new();
            graph.add_edge("a", "b", 1.0);
            graph.add_edge("b", "c", 2.0);
            graph.add_edge("c", "a", 1.5);

            // Add vertex attributes
            graph.add_attribute("importance", vec![1.0, 2.0, 1.5]);

            // Full conservation report with outliers and fingerprint
            let report = conservation::analyze(&graph, "importance")?;

            Ok(())
        })()
        .expect("proving-ground iteration failed");
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "proving_ground crate=conservation-spectral-core iterations={iterations} count_checksum={count_checksum} elapsed_ms={elapsed_ms:.3}"
    );
}
