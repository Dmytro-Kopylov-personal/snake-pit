use std::collections::{BTreeMap, HashMap};

use super::alias::{build_alias_for_edges, AliasEntry};
use super::ingest;
use super::ngram::{ConceptId, Edge};

/// Assign words to classes via log-frequency binning.
/// Rank 0 (most frequent) → class 0, rank N-1 (least frequent) → class num_classes-1.
pub fn assign_classes(vocab_size: u32, num_classes: u16) -> Vec<u16> {
    let n = num_classes as f64;
    let total = vocab_size as f64;
    let mut classes = vec![0u16; vocab_size as usize];
    let ln_total = total.ln();
    if ln_total <= 0.0 {
        return classes;
    }
    for (i, entry) in classes.iter_mut().enumerate() {
        let rank = i as f64 + 1.0;
        let class = (rank.ln() / ln_total * n) as u16;
        *entry = class.min(num_classes - 1);
    }
    classes
}

/// A class-level n-gram edge.
#[derive(Debug, Clone)]
pub struct ClassEdge {
    pub next_class: u16,
    pub weight: f32,
}

/// Per-class word table: edges (word_id, weight) and precomputed alias for O(1) sampling.
#[derive(Debug, Clone)]
pub struct WithinClass {
    pub edges: Vec<Edge>,
    pub alias: Vec<AliasEntry>,
}

/// Complete class-based model: class n-gram + per-class word tables.
#[derive(Debug, Clone)]
pub struct ClassModel {
    pub num_classes: u16,
    pub class_order: u8,
    pub state_ids: HashMap<Vec<u16>, u32>,
    pub state_edges: Vec<Vec<ClassEdge>>,
    pub within_class: Vec<WithinClass>,
}

/// Build a class-based model from documents.
///
/// `class_order` controls the n-gram order over class sequences (typically 2 = bigram).
/// `alpha` is the temperature exponent (1.0 / temperature).
#[allow(clippy::too_many_arguments)]
pub fn build_class_model(
    docs: &[ingest::Document],
    vocab: &[String],
    token_to_id: &HashMap<String, ConceptId>,
    class_map: &[u16],
    num_classes: u16,
    class_order: u8,
    alpha: f32,
    vocab_counts: &[u32],
) -> ClassModel {
    let unk_id = token_to_id
        .get(super::ngram::UNK)
        .copied()
        .unwrap_or(0);
    let ctx_len = (class_order - 1) as usize;

    // Collect class-level transitions from documents
    let mut raw: HashMap<Vec<u16>, HashMap<u16, u32>> = HashMap::new();

    for doc in docs {
        let classes: Vec<u16> = doc
            .tokens
            .iter()
            .map(|t| {
                let id = token_to_id.get(t.as_str()).copied().unwrap_or(unk_id);
                class_map.get(id as usize).copied().unwrap_or(0)
            })
            .collect();

        if classes.len() < class_order as usize {
            continue;
        }

        for window in classes.windows(ctx_len + 1) {
            let ctx: Vec<u16> = window[..ctx_len].to_vec();
            let next = window[ctx_len];
            raw.entry(ctx)
                .or_default()
                .entry(next)
                .and_modify(|c| *c += 1)
                .or_insert(1);
        }
    }

    // Deterministic normalization via BTreeMap
    let mut sorted: BTreeMap<Vec<u16>, Vec<(u16, u32)>> = BTreeMap::new();
    for (ctx, next_counts) in raw {
        let total: u32 = next_counts.values().sum();
        if total < 2 {
            continue;
        }
        let mut edges: Vec<(u16, u32)> = next_counts.into_iter().collect();
        edges.sort_by_key(|(next, _)| *next);
        if !edges.is_empty() {
            sorted.insert(ctx, edges);
        }
    }

    let mut state_ids: HashMap<Vec<u16>, u32> = HashMap::new();
    let mut state_edges: Vec<Vec<ClassEdge>> = Vec::new();
    for (sid, (ctx, edges)) in sorted.iter().enumerate() {
        state_ids.insert(ctx.clone(), sid as u32);
        let total: f32 = edges
            .iter()
            .map(|(_, c)| (*c as f32).powf(alpha))
            .sum();
        let normalized: Vec<ClassEdge> = edges
            .iter()
            .map(|(next, count)| ClassEdge {
                next_class: *next,
                weight: (*count as f32).powf(alpha) / total,
            })
            .collect();
        state_edges.push(normalized);
    }

    // Build per-class word tables
    let skip: &[&str] = &[ingest::BOS, ingest::EOS, super::ngram::UNK];
    let mut within_class: Vec<WithinClass> = Vec::with_capacity(num_classes as usize);

    for c in 0..num_classes {
        let mut edges: Vec<Edge> = Vec::new();
        for (word_id, &cls) in class_map.iter().enumerate() {
            if cls != c {
                continue;
            }
            let token = &vocab[word_id];
            if skip.contains(&token.as_str()) {
                continue;
            }
            let cnt = vocab_counts[word_id];
            if cnt == 0 {
                continue;
            }
            edges.push(Edge {
                next: word_id as ConceptId,
                weight: cnt as f32,
            });
        }
        let alias = build_alias_for_edges(&edges);
        within_class.push(WithinClass { edges, alias });
    }

    ClassModel {
        num_classes,
        class_order,
        state_ids,
        state_edges,
        within_class,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::ingest;

    #[test]
    fn assign_classes_uniform_for_small_vocab() {
        let classes = assign_classes(10, 5);
        assert_eq!(classes.len(), 10);
        // All classes should be in [0, 4]
        for &c in &classes {
            assert!(c < 5);
        }
    }

    #[test]
    fn assign_classes_monotonic() {
        let classes = assign_classes(100, 10);
        // Classes should be non-decreasing (higher rank = higher or equal class)
        for i in 1..classes.len() {
            assert!(classes[i] >= classes[i - 1]);
        }
    }

    #[test]
    fn assign_classes_empty_vocab() {
        let classes = assign_classes(0, 5);
        assert!(classes.is_empty());
    }

    #[test]
    fn build_class_model_small() {
        let docs = vec![
            ingest::tokenize("the cat sat on the mat"),
            ingest::tokenize("the dog sat on the log"),
        ];
        // Build vocab manually to have class map
        let mut counts: HashMap<String, u32> = HashMap::new();
        for doc in &docs {
            for token in &doc.tokens {
                *counts.entry(token.clone()).or_default() += 1;
            }
        }
        let mut sorted: Vec<(String, u32)> = counts.into_iter().collect();
        sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let vocab: Vec<String> = sorted.iter().map(|(t, _)| t.clone()).collect();
        let vocab_counts: Vec<u32> = sorted.iter().map(|(_, c)| *c).collect();
        let token_to_id: HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();

        let num_classes = 4u16;
        let class_map = assign_classes(vocab.len() as u32, num_classes);
        let model = build_class_model(
            &docs,
            &vocab,
            &token_to_id,
            &class_map,
            num_classes,
            2,
            1.0,
            &vocab_counts,
        );

        assert_eq!(model.num_classes, 4);
        assert_eq!(model.class_order, 2);
        assert!(!model.state_edges.is_empty());
        assert_eq!(model.within_class.len(), 4);
    }

    #[test]
    fn within_class_tables_non_empty() {
        let docs = vec![
            ingest::tokenize("the cat sat"),
            ingest::tokenize("the dog ran"),
            ingest::tokenize("a cat naps"),
        ];
        let mut counts: HashMap<String, u32> = HashMap::new();
        for doc in &docs {
            for token in &doc.tokens {
                *counts.entry(token.clone()).or_default() += 1;
            }
        }
        counts.entry(super::super::ngram::UNK.to_string()).or_insert(1);
        let mut sorted: Vec<(String, u32)> = counts.into_iter().collect();
        sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let vocab: Vec<String> = sorted.iter().map(|(t, _)| t.clone()).collect();
        let vocab_counts: Vec<u32> = sorted.iter().map(|(_, c)| *c).collect();
        let token_to_id: HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();

        let num_classes = 3u16;
        let class_map = assign_classes(vocab.len() as u32, num_classes);
        let model = build_class_model(
            &docs,
            &vocab,
            &token_to_id,
            &class_map,
            num_classes,
            2,
            1.0,
            &vocab_counts,
        );

        // At least one class should have words
        let has_words: bool = model.within_class.iter().any(|wc| !wc.edges.is_empty());
        assert!(has_words);
    }
}
