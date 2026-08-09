use super::ngram::{Edge, NgramModel};

/// Alias table entry: `(prob, alias)` where `prob` ∈ [0,1] determines whether
/// to use the alias slot, and `alias` is the alternative edge index.
pub type AliasEntry = (f32, u32);

/// Precomputed alias tables for O(1) weighted sampling per state.
///
/// `aliases[state_id]` is a Vec of `(prob, alias)` parallel to that state's edges.
pub type AliasTables = Vec<Vec<AliasEntry>>;

/// Build Walker's alias method tables for every state in the model.
pub fn build_alias_tables(model: &NgramModel) -> AliasTables {
    model
        .state_edges
        .iter()
        .map(|edges| build_alias_for_edges(edges))
        .collect()
}

/// Build an alias table for a single state's edge list.
///
/// Walker's alias method: given n weighted items, build two arrays `prob` and `alias`
/// such that a single uniform draw selects an item in O(1) with the correct distribution.
pub fn build_alias_for_edges(edges: &[Edge]) -> Vec<AliasEntry> {
    let n = edges.len();
    if n == 0 {
        return vec![];
    }

    // Scale weights so they sum to n (average weight = 1.0)
    let total: f32 = edges.iter().map(|e| e.weight).sum();
    let scale = n as f32 / total;
    let mut scaled: Vec<f32> = edges.iter().map(|e| e.weight * scale).collect();

    let mut prob = vec![0.0f32; n];
    let mut alias = vec![0u32; n];

    // Split into "small" (< 1.0) and "large" (>= 1.0) bins
    let mut small: Vec<usize> = Vec::new();
    let mut large: Vec<usize> = Vec::new();

    for (i, &w) in scaled.iter().enumerate() {
        if w < 1.0 {
            small.push(i);
        } else {
            large.push(i);
        }
    }

    while !small.is_empty() && !large.is_empty() {
        let s = small.pop().unwrap();
        let l = large.pop().unwrap();

        prob[s] = scaled[s];
        alias[s] = l as u32;

        scaled[l] = scaled[l] + scaled[s] - 1.0;

        if scaled[l] < 1.0 {
            small.push(l);
        } else {
            large.push(l);
        }
    }

    // Remainder bins. These have (scaled approx 1.0) after numerical drift
    for &i in small.iter().chain(large.iter()) {
        prob[i] = 1.0;
        alias[i] = i as u32;
    }

    prob.into_iter().zip(alias).collect()
}

/// Perform an O(1) alias-method sample.
///
/// `edge_count` must equal `aliases.len()` (enforced by callers).
#[inline]
pub fn alias_sample(aliases: &[AliasEntry], draw: u64, edge_count: u32) -> u32 {
    debug_assert_eq!(aliases.len(), edge_count as usize);
    let idx = (draw % edge_count as u64) as usize;
    let frac = ((draw >> 32) as f32) / (u32::MAX as f32 + 1.0);
    let (prob, alias) = aliases[idx];
    if frac < prob {
        idx as u32
    } else {
        alias
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_single_edge() {
        let edges = vec![Edge { next: 5, weight: 1.0 }];
        let table = build_alias_for_edges(&edges);
        assert_eq!(table.len(), 1);
        // Single edge should always be selected
        for draw in 0..100 {
            let selected = alias_sample(&table, draw, 1);
            assert_eq!(selected, 0);
        }
    }

    #[test]
    fn alias_uniform_two() {
        let edges = vec![
            Edge { next: 0, weight: 0.5 },
            Edge { next: 1, weight: 0.5 },
        ];
        let table = build_alias_for_edges(&edges);
        let mut counts = [0u64; 2];
        for draw in 0..100_000 {
            let selected = alias_sample(&table, draw as u64 * 0x9e3779b9, 2);
            counts[selected as usize] += 1;
        }
        // Should be roughly 50-50
        let ratio = counts[0] as f64 / counts[1] as f64;
        assert!(ratio > 0.9 && ratio < 1.1, "ratio was {}", ratio);
    }

    #[test]
    fn alias_skewed_distribution() {
        let edges = vec![
            Edge { next: 0, weight: 0.9 },
            Edge { next: 1, weight: 0.1 },
        ];
        let table = build_alias_for_edges(&edges);
        let mut counts = [0u32; 2];
        for i in 0..100_000 {
            // Use a u64 with good bit mixing
            let draw = (i as u64).wrapping_mul(0x9e3779b97f4a7c15);
            let selected = alias_sample(&table, draw, 2);
            counts[selected as usize] += 1;
        }
        // Should be roughly 90-10
        let ratio = counts[0] as f64 / 100_000.0;
        assert!(ratio > 0.85 && ratio < 0.95, "ratio was {}", ratio);
    }
}
