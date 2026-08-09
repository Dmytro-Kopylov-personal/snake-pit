use std::collections::{BTreeMap, HashMap};

use crate::error::{Error, Result};
use super::ingest;

pub type ConceptId = u32;
pub type StateId = u32;

#[derive(Debug, Clone, Copy)]
pub struct Edge {
    pub next: ConceptId,
    pub weight: f32,
}

pub const UNK: &str = "<UNK>";

/// Built n-gram model ready to be compiled into alias tables and serialized.
#[derive(Debug)]
pub struct NgramModel {
    pub order: u8,
    /// Frequency-ranked vocabulary. Index = ConceptId.
    pub vocab: Vec<String>,
    /// Unique state id for each context.
    pub state_ids: HashMap<Vec<ConceptId>, StateId>,
    /// state_id → edge list (deterministically ordered via BTreeMap sort).
    pub state_edges: Vec<Vec<Edge>>,
    /// Temperature parameter for probability sharpening (1.0 = identity).
    pub temperature: f32,
    /// Per-ConceptId token counts from the corpus (parallel to vocab).
    pub vocab_counts: Vec<u32>,
}

impl NgramModel {
    /// Build an order-n n-gram model from documents (backward-compatible wrapper).
    /// `temperature` sharpens (<1.0) or flattens (>1.0) transition probabilities.
    pub fn build(docs: &[ingest::Document], order: u8, temperature: f32) -> Result<Self> {
        let mut models = Self::build_multilevel(docs, order, temperature)?;
        Ok(models.pop().unwrap())
    }

    /// Build models for orders 1..=n, all sharing the same vocabulary.
    /// The top model (last in the Vec) is byte-identical to `build()` output.
    pub fn build_multilevel(
        docs: &[ingest::Document],
        order: u8,
        temperature: f32,
    ) -> Result<Vec<Self>> {
        if order < 2 {
            return Err(Error::Build("ngram order must be >= 2".into()));
        }
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(Error::Build("temperature must be > 0 and finite".into()));
        }
        let alpha = 1.0 / temperature;

        let (vocab, token_to_id, vocab_counts) = build_vocabulary(docs);

        let mut models: Vec<Self> = Vec::with_capacity(order as usize);

        // Level 1: unigram model
        models.push(Self::build_unigram(
            vocab.clone(),
            vocab_counts.clone(),
            temperature,
        )?);

        // Levels 2..=order: standard n-gram window pass
        for k in 2..=order {
            models.push(Self::build_order_k(
                docs,
                k,
                alpha,
                vocab.clone(),
                &token_to_id,
                vocab_counts.clone(),
            ));
        }

        Ok(models)
    }

    /// Build a unigram model from a pre-built vocabulary and counts.
    /// Single state with edges for all non-sentinel tokens, weighted by frequency.
    fn build_unigram(
        vocab: Vec<String>,
        counts: Vec<u32>,
        temperature: f32,
    ) -> Result<Self> {
        let alpha = 1.0 / temperature;
        let skip: &[&str] = &[ingest::BOS, ingest::EOS, UNK];

        let mut edges: Vec<Edge> = Vec::new();
        for (i, token) in vocab.iter().enumerate() {
            if skip.contains(&token.as_str()) {
                continue;
            }
            let c = counts[i];
            if c == 0 {
                continue;
            }
            edges.push(Edge {
                next: i as ConceptId,
                weight: (c as f32).powf(alpha),
            });
        }

        let total: f32 = edges.iter().map(|e| e.weight).sum();
        if total == 0.0 {
            return Err(Error::Build("unigram model has zero total weight".into()));
        }
        for e in &mut edges {
            e.weight /= total;
        }

        let mut state_ids = HashMap::new();
        state_ids.insert(Vec::new(), 0);
        let state_edges = vec![edges];

        Ok(NgramModel {
            order: 1,
            vocab,
            state_ids,
            state_edges,
            temperature,
            vocab_counts: counts,
        })
    }

    /// Build an order-k model using a pre-built shared vocabulary.
    fn build_order_k(
        docs: &[ingest::Document],
        order: u8,
        alpha: f32,
        vocab: Vec<String>,
        token_to_id: &HashMap<String, ConceptId>,
        vocab_counts: Vec<u32>,
    ) -> Self {
        let unk_id = token_to_id.get(UNK).copied().unwrap_or(0);

        let raw_transitions = collect_transitions(docs, order, token_to_id, unk_id);

        let (state_ids, state_edges) = normalize_transitions(raw_transitions, alpha);

        NgramModel {
            order,
            vocab,
            state_ids,
            state_edges,
            temperature: 1.0 / alpha,
            vocab_counts,
        }
    }

    pub fn num_states(&self) -> usize {
        self.state_edges.len()
    }

    pub fn total_edges(&self) -> usize {
        self.state_edges.iter().map(|e| e.len()).sum()
    }
}

/// Collect n-gram transition counts from documents.
fn collect_transitions(
    docs: &[ingest::Document],
    order: u8,
    token_to_id: &HashMap<String, ConceptId>,
    unk_id: ConceptId,
) -> HashMap<Vec<ConceptId>, HashMap<ConceptId, u32>> {
    let mut raw: HashMap<Vec<ConceptId>, HashMap<ConceptId, u32>> = HashMap::new();
    let ctx_len = (order - 1) as usize;

    for doc in docs {
        let ids: Vec<ConceptId> = doc
            .tokens
            .iter()
            .map(|t| token_to_id.get(t.as_str()).copied().unwrap_or(unk_id))
            .collect();

        if ids.len() < order as usize {
            continue;
        }

        for window in ids.windows(ctx_len + 1) {
            let ctx: Vec<ConceptId> = window[..ctx_len].to_vec();
            let next = window[ctx_len];
            raw.entry(ctx)
                .or_default()
                .entry(next)
                .and_modify(|c| *c += 1)
                .or_insert(1);
        }
    }

    raw
}

/// Filter, sort, and normalize raw transition counts into state_edges.
fn normalize_transitions(
    raw: HashMap<Vec<ConceptId>, HashMap<ConceptId, u32>>,
    alpha: f32,
) -> (HashMap<Vec<ConceptId>, StateId>, Vec<Vec<Edge>>) {
    let mut sorted_contexts: BTreeMap<Vec<ConceptId>, Vec<(ConceptId, u32)>> = BTreeMap::new();
    for (ctx, next_counts) in raw {
        let total: u32 = next_counts.values().sum();
        if total < 2 {
            continue;
        }
        let mut edges: Vec<(ConceptId, u32)> = next_counts.into_iter().collect();
        edges.sort_by_key(|(next, _)| *next);
        if !edges.is_empty() {
            sorted_contexts.insert(ctx, edges);
        }
    }

    let mut state_ids = HashMap::new();
    let mut state_edges = Vec::new();
    for (sid, (ctx, edges)) in sorted_contexts.iter().enumerate() {
        state_ids.insert(ctx.clone(), sid as StateId);
        let total: f32 = edges.iter().map(|(_, c)| (*c as f32).powf(alpha)).sum();
        let normalized: Vec<Edge> = edges
            .iter()
            .map(|(next, count)| Edge {
                next: *next,
                weight: (*count as f32).powf(alpha) / total,
            })
            .collect();
        state_edges.push(normalized);
    }

    (state_ids, state_edges)
}

fn build_vocabulary(docs: &[ingest::Document]) -> (Vec<String>, HashMap<String, ConceptId>, Vec<u32>) {
    let mut counts: HashMap<String, u32> = HashMap::new();

    for doc in docs {
        for token in &doc.tokens {
            *counts.entry(token.clone()).or_default() += 1;
        }
    }

    counts.entry(UNK.to_string()).or_insert(1);

    let mut sorted: Vec<(String, u32)> = counts.into_iter().collect();
    // Sort by descending frequency, then alphabetically for determinism on ties
    sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let vocab: Vec<String> = sorted.iter().map(|(t, _)| t.clone()).collect();
    let vocab_counts: Vec<u32> = sorted.iter().map(|(_, c)| *c).collect();
    let token_to_id: HashMap<String, ConceptId> = vocab
        .iter()
        .enumerate()
        .map(|(i, t)| (t.clone(), i as ConceptId))
        .collect();

    (vocab, token_to_id, vocab_counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::ingest;

    #[test]
    fn build_order2_deterministic() {
        let docs = vec![
            ingest::tokenize("the cat sat on the mat"),
            ingest::tokenize("the dog sat on the log"),
        ];
        let m1 = NgramModel::build(&docs, 2, 1.0).unwrap();
        let m2 = NgramModel::build(&docs, 2, 1.0).unwrap();
        assert_eq!(m1.num_states(), m2.num_states());
        assert_eq!(m1.vocab, m2.vocab);
        // States should be in the same order
        for (e1, e2) in m1.state_edges.iter().zip(m2.state_edges.iter()) {
            assert_eq!(e1.len(), e2.len());
        }
    }

    #[test]
    fn build_order3() {
        let docs = vec![
            ingest::tokenize("the quick brown fox jumps over the lazy dog"),
            ingest::tokenize("the quick brown fox runs through the dark forest"),
            ingest::tokenize("a quick brown fox leaps over the tall fence"),
        ];
        let model = NgramModel::build(&docs, 3, 1.0).unwrap();
        assert!(model.num_states() > 0);
        for edges in &model.state_edges {
            for edge in edges {
                assert!((edge.next as usize) < model.vocab.len());
                assert!(edge.weight > 0.0 && edge.weight <= 1.0);
            }
        }
    }

    #[test]
    fn unk_token_in_vocab() {
        let docs = vec![ingest::tokenize("hello world")];
        let model = NgramModel::build(&docs, 2, 1.0).unwrap();
        assert!(model.vocab.contains(&UNK.to_string()));
    }

    #[test]
    fn build_multilevel_order2() {
        let docs = vec![
            ingest::tokenize("the cat sat on the mat"),
            ingest::tokenize("the dog sat on the log"),
        ];
        let models = NgramModel::build_multilevel(&docs, 2, 1.0).unwrap();
        assert_eq!(models.len(), 2);
        // Level 1: unigram
        assert_eq!(models[0].order, 1);
        assert_eq!(models[0].num_states(), 1);
        assert!(!models[0].state_edges[0].is_empty());
        // Level 2: bigram (top model)
        assert_eq!(models[1].order, 2);
        assert!(models[1].num_states() > 0);
        // Vocabularies are identical (same indices)
        assert_eq!(models[0].vocab, models[1].vocab);
    }

    #[test]
    fn build_multilevel_order3() {
        let docs = vec![
            ingest::tokenize("the quick brown fox jumps"),
            ingest::tokenize("the quick brown fox runs"),
        ];
        let models = NgramModel::build_multilevel(&docs, 3, 1.0).unwrap();
        assert_eq!(models.len(), 3);
        assert_eq!(models[0].order, 1);
        assert_eq!(models[1].order, 2);
        assert_eq!(models[2].order, 3);
        // Unigram has edges for at least the content words
        let unigram_words: Vec<&str> = models[0].state_edges[0]
            .iter()
            .map(|e| models[0].vocab[e.next as usize].as_str())
            .collect();
        assert!(unigram_words.contains(&"fox"));
        assert!(unigram_words.contains(&"quick"));
        // Vocabularies identical across all levels
        assert_eq!(models[0].vocab, models[1].vocab);
        assert_eq!(models[0].vocab, models[2].vocab);
    }

    #[test]
    fn build_wrapper_matches_top_model() {
        let docs = vec![
            ingest::tokenize("the cat sat on the mat"),
            ingest::tokenize("the dog sat on the log"),
        ];
        let top = NgramModel::build(&docs, 2, 1.0).unwrap();
        let multi = NgramModel::build_multilevel(&docs, 2, 1.0).unwrap();
        let multi_top = &multi[1];
        assert_eq!(top.order, multi_top.order);
        assert_eq!(top.vocab, multi_top.vocab);
        assert_eq!(top.num_states(), multi_top.num_states());
        assert_eq!(top.total_edges(), multi_top.total_edges());
    }

    #[test]
    fn unigram_no_sentinels() {
        let docs = vec![ingest::tokenize("hello world")];
        let models = NgramModel::build_multilevel(&docs, 2, 1.0).unwrap();
        let unigram_edges = &models[0].state_edges[0];
        for edge in unigram_edges {
            let token = &models[0].vocab[edge.next as usize];
            assert!(!token.contains("BOS"));
            assert!(!token.contains("EOS"));
        }
    }

    #[test]
    fn multi_level_deterministic() {
        let docs = vec![
            ingest::tokenize("a b c d e"),
            ingest::tokenize("a b c d f"),
        ];
        let m1 = NgramModel::build_multilevel(&docs, 3, 1.0).unwrap();
        let m2 = NgramModel::build_multilevel(&docs, 3, 1.0).unwrap();
        assert_eq!(m1.len(), m2.len());
        for (a, b) in m1.iter().zip(m2.iter()) {
            assert_eq!(a.order, b.order);
            assert_eq!(a.vocab, b.vocab);
            assert_eq!(a.num_states(), b.num_states());
            assert_eq!(a.total_edges(), b.total_edges());
        }
    }
}
