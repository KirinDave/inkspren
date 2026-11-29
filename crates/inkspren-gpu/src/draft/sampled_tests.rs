use super::*;

#[test]
fn sampled_walk_matches_scalar_selection_and_resume() {
    const ROWS: [[f32; 8]; WIDTH] = [
        [0.0, 1.7, 1.2, 0.1, -1.4, 0.7, 1.4, -4.0],
        [1.1, -8.0, 1.2, 0.1, 1.2, 1.7, -1.0, 0.4],
        [1.4, 0.1, 0.3, 1.0, 1.4, 1.1, 0.8, -8.0],
        [-3.0, 1.1, 1.5, 1.5, 0.7, 1.2, 1.3, -9.0],
        [0.5, -1.2, 1.6, 0.4, 1.3, -0.8, 0.9, -2.5],
        [-0.7, 1.4, -0.3, 1.8, 0.2, 1.1, -1.5, 0.6],
        [1.2, 0.8, -2.1, 0.5, 1.5, -0.4, 1.0, -3.2],
        [-1.8, 0.9, 1.1, -0.6, 0.3, 1.6, 1.4, -5.0],
    ];
    for seed in 0..32 {
        for (temperature, top_k, top_p, softcap) in [(1.0, 4, 0.95, 0.0), (0.61, 2, 0.5, 1.3), (1.47, 8, 1.0, 0.6)] {
            let sampler = || Sampler::new(temperature, top_k, top_p, softcap, seed);
            let mut scalar = sampler();
            // Start with a draw already made by the prompt or a previous turn.
            let root = scalar.sample(&ROWS[1]);
            let starting_rng = scalar.rng();
            let picks = ROWS.map(|row| scalar.sample(&row));
            for width in 1..=WIDTH {
                for reject_at in 0..width {
                    for callback_stop in 0..=width {
                        let mut proposal: [u32; WIDTH] = std::array::from_fn(|i| {
                            if i == 0 { root } else { picks[i - 1] }
                        });
                        if reject_at + 1 < width {
                            proposal[reject_at + 1] = (picks[reject_at] + 1) % ROWS[0].len() as u32;
                        }
                        // Reference: ordinary single-token rollout stops before advancing an
                        // unconsumed offer, or after drawing the first off-proposal choice.
                        let rows_before_mismatch = reject_at + 1;
                        let committed = callback_stop.min(rows_before_mismatch);
                        let expected_pending = (callback_stop >= rows_before_mismatch).then(|| picks[reject_at]);
                        let offered = (committed + usize::from(expected_pending.is_none())).min(width);
                        let mut expected = sampler();
                        expected.set_rng(starting_rng);
                        for row in &ROWS[..committed] {
                            expected.sample(row);
                        }
                        let mut target = sampler();
                        target.set_rng(starting_rng);
                        let mut trace = (target, Vec::new(), Vec::new());
                        let got = walk(
                            &mut trace,
                            &proposal[..width],
                            |(_, offered, _), id, row| { offered.push(id); row != callback_stop },
                            |(sampler, _, rows), row| { rows.push(row); Ok(sampler.sample(&ROWS[row])) },
                        ).unwrap();
                        assert_eq!(got, Walk { keep: committed, next: expected_pending });
                        assert_eq!(trace.1, proposal[..offered]);
                        assert_eq!(trace.2, (0..committed).collect::<Vec<_>>());
                        // A new scheduler owner must resume from the advanced RNG, not seed/reset.
                        let mut resumed = sampler();
                        resumed.set_rng(trace.0.rng());
                        for row in ROWS.iter().cycle().take(16) {
                            assert_eq!(resumed.sample(row), expected.sample(row));
                        }
                    }
                }
            }
        }
    }
}
