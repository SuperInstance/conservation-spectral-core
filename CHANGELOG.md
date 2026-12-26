# Changelog

## 0.2.0

Breaking: most functions now return `Result`, and bad input is an error.

- Random-walk Laplacians are decomposed correctly.
- `conservation_ratio` takes the Laplacian and measures variation along edges, so renumbering vertices no longer changes it.
- `spectral_gap` is the second smallest eigenvalue. `cheeger_constant` is renamed `cheeger_lower_bound`.
- `power_iteration` and `lanczos_iteration` use a full decomposition and no longer miss eigenvalues.
- Parallel edges add up; a vertex with no weight gets a zero row.
- The tracker measures the attribute's variation along edges and no longer reports too little data as fine.
