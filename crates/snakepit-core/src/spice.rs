use std::collections::HashMap;

use crate::build::alias::{build_alias_for_edges, AliasEntry};
use crate::build::ingest;
use crate::build::ngram::{ConceptId, Edge, NgramModel};

/// Tables and parameters for all spice-rack features.
#[derive(Debug, Clone)]
pub struct SpiceTables {
    pub lambda: f32,
    pub unigram_edges: Vec<Edge>,
    pub unigram_alias: Vec<AliasEntry>,
    pub anchors: Vec<Vec<ConceptId>>,
    pub anchor_interval: u32,
    pub hallucinations: Vec<Vec<ConceptId>>,
    pub hall_interval: u32,
}

impl Default for SpiceTables {
    fn default() -> Self {
        SpiceTables {
            lambda: 0.0,
            unigram_edges: Vec::new(),
            unigram_alias: Vec::new(),
            anchors: Vec::new(),
            anchor_interval: 0,
            hallucinations: Vec::new(),
            hall_interval: 0,
        }
    }
}

impl SpiceTables {
    pub fn is_empty(&self) -> bool {
        self.unigram_alias.is_empty()
            && self.anchors.is_empty()
            && self.hallucinations.is_empty()
    }
}

/// Build a unigram alias table + edge list from the top-K most frequent words,
/// excluding sentinel tokens. Returns (edges, alias) for serialization.
pub fn build_unigram_tables(
    counts: &[u32],
    vocab: &[String],
    top_k: u32,
) -> (Vec<Edge>, Vec<AliasEntry>) {
    use crate::build::ingest;
    let skip: Vec<&str> = vec![ingest::BOS, ingest::EOS, crate::build::ngram::UNK];
    let mut edges: Vec<Edge> = Vec::with_capacity(top_k as usize);
    for id in 0..vocab.len() {
        if edges.len() >= top_k as usize {
            break;
        }
        let token_str = vocab[id].as_str();
        if skip.contains(&token_str) {
            continue;
        }
        edges.push(Edge {
            next: id as ConceptId,
            weight: counts[id] as f32,
        });
    }
    let alias = build_alias_for_edges(&edges);
    (edges, alias)
}

/// Extract sentence-length anchor sequences from a corpus.
/// Sentences are split at `.`/`!`/`?` tokens, filtered to min_len..=max_len,
/// deduplicated, and stride-selected down to max_anchors.
pub fn extract_anchors(
    docs: &[ingest::Document],
    token_to_id: &HashMap<String, ConceptId>,
    max_anchors: u32,
    min_len: usize,
    max_len: usize,
) -> Vec<Vec<ConceptId>> {
    let unk_id = token_to_id.get(crate::build::ngram::UNK).copied().unwrap_or(0);
    let mut sequences: Vec<Vec<ConceptId>> = Vec::new();

    for doc in docs {
        let mut current: Vec<ConceptId> = Vec::new();
        for token in &doc.tokens {
            let id = token_to_id.get(token).copied().unwrap_or(unk_id);
            current.push(id);
            if token == "." || token == "!" || token == "?" {
                if current.len() >= min_len && current.len() <= max_len {
                    sequences.push(current.clone());
                }
                current = Vec::new();
            }
        }
    }

    if sequences.is_empty() || max_anchors == 0 {
        return Vec::new();
    }

    sequences.sort();
    sequences.dedup();

    let total = sequences.len();
    let stride = if total <= max_anchors as usize {
        1
    } else {
        total / max_anchors as usize
    };
    let mut selected: Vec<Vec<ConceptId>> = Vec::with_capacity(max_anchors as usize);
    let mut i = 0;
    while i < total && selected.len() < max_anchors as usize {
        selected.push(sequences[i].clone());
        i += stride;
    }
    selected
}

/// Tokenize a claims file (one claim per line) into ConceptId sequences.
/// Lines containing `<UNK>` are dropped.
pub fn tokenize_claims(
    path: &str,
    token_to_id: &HashMap<String, ConceptId>,
    unk_id: ConceptId,
    max_claims: u32,
    max_len: usize,
) -> Vec<Vec<ConceptId>> {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => return Vec::new(),
    };
    let mut claims: Vec<Vec<ConceptId>> = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if claims.len() >= max_claims as usize {
            break;
        }
        let doc = ingest::tokenize(line);
        let ids: Vec<ConceptId> = doc
            .tokens
            .iter()
            .map(|t| token_to_id.get(t.as_str()).copied().unwrap_or(unk_id))
            .collect();
        if ids.len() <= max_len && !ids.contains(&unk_id) {
            claims.push(ids);
        }
    }
    claims
}

/// Build spice tables from the n-gram model and corpus.
#[allow(clippy::too_many_arguments)]
pub fn build_spice_tables(
    _model: &NgramModel,
    lambda: f32,
    top_k: u32,
    vocab: &[String],
    counts: &[u32],
    docs: &[ingest::Document],
    max_anchors: u32,
    anchor_interval: u32,
    claims_path: &str,
    hall_interval: u32,
) -> SpiceTables {
    let (unigram_edges, unigram_alias) = if lambda > 0.0 && top_k > 0 {
        build_unigram_tables(counts, vocab, top_k)
    } else {
        (Vec::new(), Vec::new())
    };

    let token_to_id: HashMap<String, ConceptId> = vocab
        .iter()
        .enumerate()
        .map(|(i, t)| (t.clone(), i as ConceptId))
        .collect();
    let unk_id = token_to_id
        .get(crate::build::ngram::UNK)
        .copied()
        .unwrap_or(0);

    let anchors = if max_anchors > 0 && anchor_interval > 0 {
        extract_anchors(docs, &token_to_id, max_anchors, 6, 25)
    } else {
        Vec::new()
    };

    let hallucinations = if !claims_path.is_empty() && hall_interval > 0 {
        tokenize_claims(claims_path, &token_to_id, unk_id, 200, 40)
    } else {
        Vec::new()
    };

    SpiceTables {
        lambda,
        unigram_edges,
        unigram_alias,
        anchors,
        anchor_interval,
        hallucinations,
        hall_interval,
    }
}
