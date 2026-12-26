use crate::{conservation, SpectralError};

/// An observation to feed into the tracker.
#[derive(Debug, Clone)]
pub struct Observation {
    /// Transition matrix as flat row-major (n*n)
    pub transitions: Vec<f64>,
    /// One value per vertex. Required: without it there is nothing to measure.
    pub attribute: Option<Vec<f64>>,
    /// Number of vertices
    pub num_vertices: usize,
}

/// Alert triggered when conservation drops below threshold.
#[derive(Debug, Clone)]
pub struct Alert {
    pub message: String,
    pub conservation_ratios: Vec<f64>,
    pub dropped_by: f64,
}

/// Real-time conservation tracking with sliding window.
pub struct ConservationTracker {
    pub window_size: usize,
    pub history: Vec<f64>,
    observations: Vec<Observation>,
    baseline: Option<f64>,
    threshold: f64,
}

impl ConservationTracker {
    /// A window below 3 is raised to 3, the fewest that can be compared.
    pub fn new(window_size: usize, threshold: f64) -> Self {
        Self {
            window_size: window_size.max(3),
            history: Vec::new(),
            observations: Vec::new(),
            baseline: None,
            threshold,
        }
    }

    /// Feed an observation. Its value is `sum w_ij (a_i - a_j)^2 / sum a_i^2`
    /// for the attribute `a`; low means conserved. A rejected observation
    /// changes nothing.
    pub fn feed(&mut self, obs: Observation) -> Result<(), SpectralError> {
        let lap = crate::laplacian::build_laplacian(
            &obs.transitions,
            obs.num_vertices,
            |_, _| 1.0,
            crate::LaplacianType::Unnormalized,
        )?;
        let attribute = obs
            .attribute
            .as_deref()
            .ok_or(SpectralError::InvalidInput("observation has no attribute"))?;
        conservation::check_attribute(&lap, attribute)?;
        let value = conservation::edge_variation(&lap, attribute)
            .ok_or(SpectralError::NotKnown("attribute is zero"))?;

        self.history.push(value);
        self.observations.push(obs);
        if self.baseline.is_none() && self.history.len() >= 3 {
            self.baseline = Some(value);
        }
        while self.history.len() > self.window_size.max(3) {
            self.history.remove(0);
            if !self.observations.is_empty() {
                self.observations.remove(0);
            }
        }
        Ok(())
    }

    /// Check if conservation has dropped below threshold. Returns alert if so.
    /// `Ok(None)` means no jump. Too little history is `NotKnown`, not a pass.
    pub fn check(&self) -> Result<Option<Alert>, SpectralError> {
        if self.history.len() < 3 {
            return Err(SpectralError::NotKnown("fewer than three observations"));
        }
        if !(self.threshold.is_finite() && self.threshold >= 0.0)
            || self.history.iter().any(|x| !x.is_finite())
        {
            return Err(SpectralError::InvalidInput("threshold or history"));
        }

        let recent = &self.history;
        let n = recent.len();

        // Compare recent mean to historical mean
        let historical_mean: f64 = recent[..n - 2].iter().sum::<f64>() / (n - 2) as f64;
        let recent_val = recent[n - 1];

        // Conservation DROPPED means the ratio INCREASED (higher variance = less conserved)
        let increase = recent_val - historical_mean;
        if increase > self.threshold * historical_mean.abs().max(1e-10) {
            return Ok(Some(Alert {
                message: format!(
                    "Conservation degraded: ratio jumped from {:.4} to {:.4} ({:.1}% increase)",
                    historical_mean,
                    recent_val,
                    increase / historical_mean.abs().max(1e-10) * 100.0
                ),
                conservation_ratios: recent.clone(),
                dropped_by: increase,
            }));
        }

        Ok(None)
    }

    /// The value of the third accepted observation.
    pub fn baseline(&self) -> Option<f64> {
        self.baseline
    }

    pub fn current_ratios(&self) -> &[f64] {
        &self.history
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.observations.clear();
        self.baseline = None;
    }
}
