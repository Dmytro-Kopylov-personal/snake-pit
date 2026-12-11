use std::fs;

use crate::error::{Error, Result};

use super::ingest;

// --- SerializedRings: pre-computed rings from Python/FAISS ---

/// Pre-computed synonym rings read from a binary file (produced by embed_vocab.py --out-rings).
///
/// The binary format is identical to the synonym section in the blob:
///   [swap_prob f32][num_rings u32][reserved u64]
///   [ring_offsets u32*(N+1)][synonym_ids u32*total][alias (f32,u32)*total]
pub struct SerializedRings {
    pub swap_prob: f32,
    pub num_rings: u32,
    /// Raw bytes of the entire section (header + offsets + ids + alias tables).
    data: Vec<u8>,
}

impl SerializedRings {
    /// Byte length of this section when written to a blob.
    pub fn section_len(&self) -> u64 {
        self.data.len() as u64
    }

    /// Reference to the raw section bytes (for direct copy into blob).
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }
}

/// Read pre-computed synonym rings from a binary file.
///
/// Validates the format and ring offset monotonicity. Returns the validated
/// `SerializedRings` ready for direct embedding into a blob.
pub fn read_rings_file(path: &str) -> Result<SerializedRings> {
    let data = fs::read(path).map_err(Error::Io)?;

    if data.len() < 16 {
        return Err(Error::Build(format!(
            "{}: too small for rings header ({} bytes)",
            path,
            data.len()
        )));
    }

    let swap_prob = f32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    let num_rings = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    // bytes 8-15: reserved, skip validation

    if !swap_prob.is_finite() || !(0.0..=1.0).contains(&swap_prob) {
        return Err(Error::Build(format!(
            "{}: invalid swap_prob {}",
            path, swap_prob
        )));
    }

    let num_rings_u = num_rings as usize;
    if num_rings == 0 {
        return Err(Error::Build(format!("{}: num_rings is zero", path)));
    }

    // Ring offset table: (num_rings + 1) × u32
    let offsets_start = 16usize;
    let offsets_bytes = (num_rings_u + 1) * 4;
    if offsets_start + offsets_bytes > data.len() {
        return Err(Error::Build(format!(
            "{}: ring offsets out of bounds",
            path
        )));
    }

    // Validate offsets: must be monotonic non-decreasing
    let mut prev: u32 = 0;
    for i in 0..=num_rings_u {
        let off = offsets_start + i * 4;
        let val = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
        if val < prev {
            return Err(Error::Build(format!(
                "{}: ring offset {} is not monotonic ({} < {})",
                path, i, val, prev
            )));
        }
        prev = val;
    }
    let total_slots = prev as usize;

    let ids_start = offsets_start + offsets_bytes;
    let ids_bytes = total_slots * 4;
    let alias_start = ids_start + ids_bytes;
    let alias_bytes = total_slots * 8;

    if alias_start + alias_bytes > data.len() {
        return Err(Error::Build(format!(
            "{}: synonym data out of bounds (need {} + {} bytes, have {})",
            path,
            alias_start,
            alias_bytes,
            data.len()
        )));
    }

    // Validate synonym IDs are within vocab bounds (best-effort)
    for i in 0..total_slots {
        let o = ids_start + i * 4;
        let id = u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
        if id >= num_rings {
            return Err(Error::Build(format!(
                "{}: synonym id {} at slot {} is out of range (>= {})",
                path, id, i, num_rings
            )));
        }
    }

    let expected_len = alias_start + alias_bytes;
    if data.len() != expected_len {
        return Err(Error::Build(format!(
            "{}: trailing bytes after synonym data ({} vs expected {})",
            path,
            data.len(),
            expected_len
        )));
    }

    Ok(SerializedRings {
        swap_prob,
        num_rings,
        data,
    })
}

/// Embeddings for a vocabulary subset, read from a self-describing binary file.
pub struct EmbeddingFile {
    pub words: Vec<String>,
    pub dim: u32,
    /// L2-normalized row-major matrix; row i corresponds to words[i].
    pub matrix: Vec<f32>,
}

impl EmbeddingFile {
    /// Get the embedding for a word, if present.
    pub fn get(&self, word: &str) -> Option<&[f32]> {
        let d = self.dim as usize;
        self.words
            .iter()
            .position(|w| w == word)
            .map(|i| &self.matrix[i * d..(i + 1) * d])
    }
}

/// Read embeddings from a self-describing binary file.
///
/// Format:
///   [u32 num_words][u32 dim][u32 reserved]
///   [u32 str_offsets[num_words+1]]  (relative to string-data start)
///   [NUL-terminated UTF-8 strings...]
///   [f32 matrix[num_words * dim], row-major, little-endian]
pub fn read_embeddings(path: &str) -> Result<EmbeddingFile> {
    let data = fs::read(path).map_err(Error::Io)?;
    if data.len() < 12 {
        return Err(Error::Build(format!("{}: too small for embedding header", path)));
    }
    let num_words = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    let dim = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if num_words == 0 || num_words > 10_000_000 {
        return Err(Error::Build(format!(
            "{}: implausible num_words {}",
            path, num_words
        )));
    }
    if dim == 0 || dim > 4096 {
        return Err(Error::Build(format!(
            "{}: implausible dim {}",
            path, dim
        )));
    }

    let table_start = 12;
    let table_bytes = (num_words + 1) * 4;
    let str_start = table_start + table_bytes;
    if str_start > data.len() {
        return Err(Error::Build("embedding string table out of bounds".into()));
    }
    let total_str = u32::from_le_bytes([
        data[str_start - 4],
        data[str_start - 3],
        data[str_start - 2],
        data[str_start - 1],
    ]) as usize;
    if str_start + total_str > data.len() {
        return Err(Error::Build("embedding strings out of bounds".into()));
    }

    let mut words = Vec::with_capacity(num_words);
    for i in 0..num_words {
        let off = u32::from_le_bytes([
            data[table_start + i * 4],
            data[table_start + i * 4 + 1],
            data[table_start + i * 4 + 2],
            data[table_start + i * 4 + 3],
        ]) as usize;
        let end = u32::from_le_bytes([
            data[table_start + (i + 1) * 4],
            data[table_start + (i + 1) * 4 + 1],
            data[table_start + (i + 1) * 4 + 2],
            data[table_start + (i + 1) * 4 + 3],
        ]) as usize;
        if end < off || end > total_str {
            return Err(Error::Build(
                "embedding string offsets not monotonic".into(),
            ));
        }
        let raw = &data[str_start + off..str_start + end];
        let s = String::from_utf8_lossy(raw)
            .trim_end_matches('\0')
            .to_string();
        words.push(s);
    }

    let matrix_start = str_start + total_str;
    let floats = num_words
        .checked_mul(dim)
        .ok_or_else(|| Error::Build("embedding matrix size overflow".into()))?;
    if matrix_start + floats * 4 > data.len() {
        return Err(Error::Build("embedding matrix out of bounds".into()));
    }
    let mut matrix = Vec::with_capacity(floats);
    for i in 0..floats {
        let o = matrix_start + i * 4;
        matrix.push(f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]));
    }

    // L2-normalize rows so cosine == dot product at search time.
    // Zero-norm rows (failed embeddings) are dropped.
    let d = dim;
    let mut kept: Vec<(String, Vec<f32>)> = Vec::with_capacity(num_words);
    for (i, w) in words.into_iter().enumerate() {
        let row = &matrix[i * d..(i + 1) * d];
        let norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 1e-8 {
            kept.push((w, row.iter().map(|v| v / norm).collect()));
        }
    }
    let words: Vec<String> = kept.iter().map(|(w, _)| w.clone()).collect();
    let mut matrix = Vec::with_capacity(words.len() * d);
    for (_, row) in kept {
        matrix.extend_from_slice(&row);
    }
    Ok(EmbeddingFile {
        words,
        dim: d as u32,
        matrix,
    })
}

/// One synonym slot: concept id + similarity weight.
#[derive(Debug, Clone)]
pub struct SynonymSlot {
    pub id: u32,
    pub weight: f32,
}

/// Precomputed synonym rings for the entire vocabulary.
pub struct SynonymRings {
    pub swap_prob: f32,
    /// rings.len() == vocab.len(). Empty vec = no synonyms for that word.
    pub rings: Vec<Vec<SynonymSlot>>,
}

/// Build synonym rings: for each vocab word with an embedding, keep the top-k
/// other embedded words whose cosine similarity exceeds `threshold`.
/// Sentinels and the word itself are excluded. Words without embeddings get
/// empty rings.
pub fn build_synonym_rings(
    vocab: &[String],
    emb: &EmbeddingFile,
    top_k: u32,
    threshold: f32,
    swap_prob: f32,
) -> SynonymRings {
    let skip: &[&str] = &[ingest::BOS, ingest::EOS, super::ngram::UNK];
    let top_k = top_k as usize;

    // Map vocab word → embedding row index (None for sentinels / missing words)
    let emb_index: std::collections::HashMap<&str, usize> = emb
        .words
        .iter()
        .enumerate()
        .map(|(i, w)| (w.as_str(), i))
        .collect();
    let embedded: Vec<Option<usize>> = vocab
        .iter()
        .map(|w| {
            if skip.contains(&w.as_str()) {
                None
            } else {
                emb_index.get(w.as_str()).copied()
            }
        })
        .collect();

    let d = emb.dim as usize;
    let mut rings: Vec<Vec<SynonymSlot>> = Vec::with_capacity(vocab.len());

    for (word_id, me) in embedded.iter().enumerate() {
        let mut best: Vec<(f32, usize)> = Vec::with_capacity(top_k);
        match me {
            None => rings.push(Vec::new()),
            Some(my_row) => {
                let my_row = *my_row;
                let my = &emb.matrix[my_row * d..(my_row + 1) * d];
                for (cand, them) in embedded.iter().enumerate() {
                    if cand == word_id || them.is_none() {
                        continue;
                    }
                    let row = &emb.matrix[them.unwrap() * d..(them.unwrap() + 1) * d];
                    let sim: f32 = my.iter().zip(row.iter()).map(|(a, b)| a * b).sum();
                    if sim <= threshold {
                        continue;
                    }
                    // Bounded insertion: keep top_k, sorted descending by sim,
                    // ties broken by lower candidate id (deterministic).
                    if best.len() < top_k {
                        best.push((sim, cand));
                        best.sort_by(|a, b| {
                            b.0.partial_cmp(&a.0)
                                .unwrap()
                                .then(a.1.cmp(&b.1))
                        });
                    } else if sim > best.last().unwrap().0
                        || (sim == best.last().unwrap().0 && cand < best.last().unwrap().1)
                    {
                        best.pop();
                        best.push((sim, cand));
                        best.sort_by(|a, b| {
                            b.0.partial_cmp(&a.0)
                                .unwrap()
                                .then(a.1.cmp(&b.1))
                        });
                    }
                }
                rings.push(
                    best.into_iter()
                        .map(|(sim, id)| SynonymSlot {
                            id: id as u32,
                            weight: sim,
                        })
                        .collect(),
                );
            }
        }
    }

    SynonymRings { swap_prob, rings }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_embedding_file(path: &str, words: &[&str], matrix: &[f32], dim: u32) {
        let mut buf = Vec::new();
        let n = words.len() as u32;
        buf.extend_from_slice(&n.to_le_bytes());
        buf.extend_from_slice(&dim.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
        let encoded: Vec<Vec<u8>> = words
            .iter()
            .map(|w| {
                let mut b = w.as_bytes().to_vec();
                b.push(0);
                b
            })
            .collect();
        let mut offsets = vec![0u32];
        for e in &encoded {
            offsets.push(offsets.last().unwrap() + e.len() as u32);
        }
        for off in &offsets {
            buf.extend_from_slice(&off.to_le_bytes());
        }
        for e in &encoded {
            buf.extend_from_slice(e);
        }
        // L2-normalize each row
        let d = dim as usize;
        for i in 0..words.len() {
            let row = &matrix[i * d..(i + 1) * d];
            let norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            for v in row {
                let val = if norm > 1e-8 { *v / norm } else { 0.0 };
                buf.extend_from_slice(&val.to_le_bytes());
            }
        }
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn read_embeddings_round_trip() {
        let tmp = std::env::temp_dir().join(format!("snakepit_emb_rt_{}.bin", std::process::id()));
        let words = vec!["cat", "dog", "bird"];
        // Simple embeddings: each word as one-hot-ish (cat=[1,0], dog=[0.7,0.7], bird=[0,1])
        let matrix = vec![1.0f32, 0.0, 0.7, 0.7, 0.0, 1.0];
        write_embedding_file(tmp.to_str().unwrap(), &words, &matrix, 2);

        let emb = read_embeddings(tmp.to_str().unwrap()).unwrap();
        assert_eq!(emb.words.len(), 3);
        assert_eq!(emb.dim, 2);
        // All rows should be L2-normalized
        assert!((emb.matrix[0] - 1.0).abs() < 0.001);
        assert!((emb.matrix[2] - 0.707).abs() < 0.01);
        // Lookup
        let cat_emb = emb.get("cat").unwrap();
        assert_eq!(cat_emb.len(), 2);
        let _ = std::fs::remove_file(tmp);
    }

    #[test]
    fn read_embeddings_missing_word() {
        let tmp =
            std::env::temp_dir().join(format!("snakepit_emb_mw_{}.bin", std::process::id()));
        write_embedding_file(tmp.to_str().unwrap(), &["hello"], &[1.0, 0.0, 0.0], 3);
        let emb = read_embeddings(tmp.to_str().unwrap()).unwrap();
        assert!(emb.get("nonexistent").is_none());
        let _ = std::fs::remove_file(tmp);
    }

    #[test]
    fn read_embeddings_rejects_truncated() {
        let tmp =
            std::env::temp_dir().join(format!("snakepit_emb_tr_{}.bin", std::process::id()));
        // Claim 5 words but only write data for 1
        let mut buf = Vec::new();
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // offset[0] = 0
        buf.extend_from_slice(&6u32.to_le_bytes()); // offset[1] = 6 (but only "hello\0" = 6)
        // missing offsets[2..5]
        std::fs::write(tmp.to_str().unwrap(), buf).unwrap();
        assert!(read_embeddings(tmp.to_str().unwrap()).is_err());
        let _ = std::fs::remove_file(tmp);
    }

    #[test]
    fn build_rings_clusters() {
        let tmp =
            std::env::temp_dir().join(format!("snakepit_rings_c_{}.bin", std::process::id()));
        let words = ["cat", "kitten", "feline", "dog", "<BOS>", "<EOS>", "<UNK>"];
        // cat=[1,0], kitten=[0.95,0.05], feline=[0.9,0.1], dog=[0,1]
        let matrix = vec![
            1.0, 0.0, // cat
            0.95, 0.05, // kitten
            0.9, 0.1, // feline
            0.0, 1.0, // dog
        ];
        write_embedding_file(tmp.to_str().unwrap(), &words[..4], &matrix, 2);
        let emb = read_embeddings(tmp.to_str().unwrap()).unwrap();

        let vocab: Vec<String> = words.iter().map(|s| s.to_string()).collect();
        let rings = build_synonym_rings(&vocab, &emb, 5, 0.8, 0.3);

        // cat (index 0): should have kitten, feline (not dog, not self)
        let cat_ring = &rings.rings[0];
        assert!(!cat_ring.is_empty());
        let cat_ids: Vec<u32> = cat_ring.iter().map(|s| s.id).collect();
        assert!(!cat_ids.contains(&0)); // not self
        assert!(cat_ids.contains(&1)); // kitten
        assert!(cat_ids.contains(&2)); // feline
        assert!(!cat_ids.contains(&3)); // dog (orthogonal, sim ~ 0)

        // Sentinels: empty rings
        assert!(rings.rings[4].is_empty()); // BOS
        assert!(rings.rings[5].is_empty()); // EOS
        assert!(rings.rings[6].is_empty()); // UNK

        let _ = std::fs::remove_file(tmp);
    }

    #[test]
    fn build_rings_threshold_and_cap() {
        let tmp =
            std::env::temp_dir().join(format!("snakepit_rings_tc_{}.bin", std::process::id()));
        let words = vec!["a", "b", "c", "d"];
        let matrix = vec![
            1.0, 0.0, // a
            0.99, 0.01, // b
            0.95, 0.05, // c
            0.87, 0.13, // d
        ];
        write_embedding_file(tmp.to_str().unwrap(), &words, &matrix, 2);
        let emb = read_embeddings(tmp.to_str().unwrap()).unwrap();

        let vocab: Vec<String> = words.iter().map(|s| s.to_string()).collect();

        // With top_k=2, should only get 2 even though 3 candidates exist
        let rings_2 = build_synonym_rings(&vocab, &emb, 2, 0.8, 0.3);
        assert_eq!(rings_2.rings[0].len(), 2);

        // With high threshold, only b qualifies (nearest neighbor)
        let rings_999 = build_synonym_rings(&vocab, &emb, 5, 0.999, 0.3);
        assert_eq!(rings_999.rings[0].len(), 1);
        assert_eq!(rings_999.rings[0][0].id, 1); // b

        let _ = std::fs::remove_file(tmp);
    }

    #[test]
    fn build_rings_deterministic() {
        let tmp =
            std::env::temp_dir().join(format!("snakepit_rings_d_{}.bin", std::process::id()));
        let words = vec!["x", "y", "z"];
        let matrix = vec![1.0, 0.0, 0.7, 0.7, 0.0, 1.0];
        write_embedding_file(tmp.to_str().unwrap(), &words, &matrix, 2);
        let emb = read_embeddings(tmp.to_str().unwrap()).unwrap();
        let vocab: Vec<String> = words.iter().map(|s| s.to_string()).collect();

        let r1 = build_synonym_rings(&vocab, &emb, 3, 0.5, 0.3);
        let r2 = build_synonym_rings(&vocab, &emb, 3, 0.5, 0.3);
        for (a, b) in r1.rings.iter().zip(r2.rings.iter()) {
            assert_eq!(a.len(), b.len());
            for (sa, sb) in a.iter().zip(b.iter()) {
                assert_eq!(sa.id, sb.id);
                assert!((sa.weight - sb.weight).abs() < 1e-6);
            }
        }
        let _ = std::fs::remove_file(tmp);
    }
}
