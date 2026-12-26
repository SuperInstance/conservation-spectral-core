use conservation_spectral_core::*;

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Plain Jacobi rotations, independent of nalgebra.
fn jacobi(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    for _ in 0..100 {
        for p in 0..n {
            for q in p + 1..n {
                if a[p * n + q].abs() < 1e-300 {
                    continue;
                }
                let t = 0.5 * (2.0 * a[p * n + q]).atan2(a[q * n + q] - a[p * n + p]);
                let (s, c) = t.sin_cos();
                for k in 0..n {
                    let (x, y) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * x - s * y;
                    a[k * n + q] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * x - s * y;
                    a[q * n + k] = s * x + c * y;
                }
            }
        }
    }
    let mut d: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    d.sort_by(f64::total_cmp);
    d
}

fn random(r: &mut Rng, n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|_| if r.f() < 0.4 { r.f() } else { 0.0 })
        .collect()
}

#[test]
fn eigenvalues_match_jacobi_and_solve_the_matrix() {
    let mut r = Rng(1);
    for case in 0..600 {
        let n = 1 + case % 7;
        let w = random(&mut r, n);
        let sym = laplacian::build_laplacian(&w, n, |_, _| 1.0, LaplacianType::SymmetricNormalized)
            .unwrap();
        for kind in [
            LaplacianType::Unnormalized,
            LaplacianType::SymmetricNormalized,
            LaplacianType::RandomWalkNormalized,
        ] {
            let lap = laplacian::build_laplacian(&w, n, |_, _| 1.0, kind.clone()).unwrap();
            let e = eigen::eigendecompose(&lap).unwrap();
            // Random walk has the eigenvalues of the symmetric form.
            let base = if kind == LaplacianType::RandomWalkNormalized {
                &sym
            } else {
                &lap
            };
            for (a, b) in e.eigenvalues.iter().zip(jacobi(base.matrix.clone(), n)) {
                assert!((a - b).abs() < 1e-8, "case {case} {kind:?}: {a} {b}");
            }
            for (l, v) in e.eigenvalues.iter().zip(&e.eigenvectors) {
                for i in 0..n {
                    let mv: f64 = (0..n).map(|j| lap.get(i, j) * v[j]).sum();
                    assert!((mv - l * v[i]).abs() < 1e-7, "case {case} {kind:?}");
                }
            }
        }
    }
}

#[test]
fn cheeger_bound_holds_by_brute_force() {
    let mut r = Rng(2);
    for case in 0..500 {
        let n = 2 + case % 6;
        let w = random(&mut r, n);
        for normalized in [false, true] {
            let kind = if normalized {
                LaplacianType::SymmetricNormalized
            } else {
                LaplacianType::Unnormalized
            };
            let lap = laplacian::build_laplacian(&w, n, |_, _| 1.0, kind).unwrap();
            if normalized && lap.degree.contains(&0.0) {
                continue;
            }
            let mut h = f64::INFINITY;
            for set in 1..(1u32 << n) - 1 {
                let inside = |i: usize| set >> i & 1 == 1;
                let cut: f64 = (0..n * n)
                    .filter(|k| inside(k / n) && !inside(k % n))
                    .map(|k| lap.weights[k])
                    .sum();
                let size = |side: bool| -> f64 {
                    (0..n)
                        .filter(|&i| inside(i) == side)
                        .map(|i| if normalized { lap.degree[i] } else { 1.0 })
                        .sum()
                };
                h = h.min(cut / size(true).min(size(false)));
            }
            let e = eigen::eigendecompose(&lap).unwrap();
            let bound = conservation::cheeger_lower_bound(&e).unwrap();
            assert!(bound <= h + 1e-8, "case {case}: {bound} > {h}");
        }
    }
}

fn path(order: &[u32], weights: &[f64]) -> TensionGraph<u32, f64> {
    let mut g = TensionGraph::new();
    for &v in order {
        g.add_vertex(v);
    }
    for a in 0..order.len() as u32 - 1 {
        g.add_edge(a, a + 1, weights[a as usize]);
        g.add_edge(a + 1, a, weights[a as usize]);
    }
    g.add_attribute("x", order.iter().map(|&v| f64::from(v * v + 1)).collect());
    g
}

#[test]
fn renumbering_vertices_changes_no_ratio() {
    let w = [1.0, 3.0, 0.5, 2.0];
    let a = conservation::analyze(&path(&[0, 1, 2, 3, 4], &w), "x").unwrap();
    let b = conservation::analyze(&path(&[3, 0, 4, 2, 1], &w), "x").unwrap();
    for (p, q) in a.ratios.iter().zip(&b.ratios) {
        assert!((p.ratio.unwrap() - q.ratio.unwrap()).abs() < 1e-8);
    }
    let e = a.spectral_gap.unwrap();
    assert!((e - a.fingerprint.gap_profile[0]).abs() < 1e-8);
}

#[test]
fn parallel_edges_add_and_lone_vertices_count_as_components() {
    let mut g: TensionGraph<u32, f64> = TensionGraph::new();
    g.add_edge(0, 1, 1.0);
    g.add_edge(0, 1, 1.0);
    g.add_edge(0, 2, 2.0);
    let l = laplacian::build_laplacian_from_graph(&g, LaplacianType::Unnormalized).unwrap();
    assert!((l.get(0, 1) + 0.25).abs() < 1e-12);
    g.add_vertex(3);
    let l = laplacian::build_laplacian_from_graph(&g, LaplacianType::SymmetricNormalized).unwrap();
    assert_eq!(l.get(3, 3), 0.0);
}

#[test]
fn bad_input_is_an_error() {
    let bad = |w: &[f64], n| {
        laplacian::build_laplacian(w, n, |_, _| 1.0, LaplacianType::Unnormalized).is_err()
    };
    assert!(bad(&[0.0, f64::NAN, 0.0, 0.0], 2));
    assert!(bad(&[0.0, -1.0, 0.0, 0.0], 2));
    assert!(bad(&[0.0], 2));
    assert!(bad(&[], usize::MAX));
    assert!(eigen::power_iteration(&[1.0, 2.0, 3.0, f64::INFINITY], 2, 1, 0.0).is_err());
    assert!(eigen::lanczos_iteration(&[1.0], 3, 1, 1).is_err());
    // The start vector used to be in the kernel, giving 0.
    let top = eigen::power_iteration(&[1.0, -1.0, -1.0, 1.0], 2, 100, 1e-12).unwrap();
    assert!((top.0 - 2.0).abs() < 1e-12);
    let e = eigen::lanczos_iteration(&[1.0, 0.0, 0.0, 1.0], 2, 2, 10).unwrap();
    assert_eq!(e.eigenvalues.len(), 2);
    let empty: TensionGraph<u32, f64> = TensionGraph::new();
    assert!(conservation::analyze(&empty, "x").is_err());
    assert!(conservation::analyze(&path(&[0, 1], &[1.0]), "missing").is_err());
}

#[test]
fn tracker_does_not_pass_what_it_has_not_measured() {
    let obs = |attribute: Option<Vec<f64>>| tracker::Observation {
        transitions: vec![0.0, 1.0, 1.0, 0.0],
        attribute,
        num_vertices: 2,
    };
    let mut t = tracker::ConservationTracker::new(0, 0.5);
    assert!(t.check().is_err());
    assert!(t.feed(obs(None)).is_err());
    assert!(t.feed(obs(Some(vec![1.0]))).is_err());
    assert!(t.feed(obs(Some(vec![1.0, f64::NAN]))).is_err());
    for _ in 0..3 {
        t.feed(obs(Some(vec![1.0, 1.0]))).unwrap();
    }
    assert!(t.check().unwrap().is_none());
    t.feed(obs(Some(vec![1.0, -1.0]))).unwrap();
    assert!(t.check().unwrap().is_some());
}
