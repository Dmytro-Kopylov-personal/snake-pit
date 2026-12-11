use std::collections::HashMap;

use crate::blob::{build_context_map, pack_class_context, pack_context, parse_backoff_section, parse_class_sections, parse_synonym_section, read_f32, read_u32, Blob};
use crate::error::{Error, Result};
use crate::prng::Prng;

/// Runtime session state.
#[derive(Debug, Clone)]
pub struct Session {
    pub prng: Prng,
    pub budget: u32,
    /// Last (n-1) emitted ConceptIds, packed as u32s.
    pub context: Vec<u32>,
    /// Cumulative tokens emitted (sampled + injected), for interval checks.
    pub tokens_emitted: u32,
    /// Cursor into the anchors pool (advances on each injection).
    pub anchor_cursor: u32,
    /// Cursor into the hallucinations pool.
    pub hall_cursor: u32,
    /// Count of backoff resolutions (dead ends resolved via lower-order model).
    pub backoff_hits: u32,
    /// Count of fallback starter restarts (dead end with no backoff available).
    pub starter_restarts: u32,
    /// Fixed sliding window of the last 32 emitted concept IDs for synonym recency gating.
    pub recent_ring: [u32; 32],
    /// Write position in `recent_ring`.
    pub recent_pos: usize,
    /// Number of valid entries in `recent_ring` (0..=32).
    pub recent_len: usize,
    /// Legacy bitmask summary of recent window (kept non-saturating by recomputing from ring).
    pub recent_emissions: u32,
    /// Next token emission count at which to inject an anchor (0 = uninitialized).
    pub next_anchor_at: u32,
    /// Next token emission count at which to inject a hallucination (0 = uninitialized).
    pub next_hall_at: u32,
    /// Count of synonym swaps applied.
    pub synonym_swaps: u32,
    /// Ring buffer of recently emitted concept IDs for cache LM.
    pub cache_ring: Vec<u32>,
    /// Write position in the ring buffer.
    pub cache_pos: usize,
    /// Number of valid entries in the ring buffer (grows to cache_size).
    pub cache_len: usize,
    /// Number of cache hits (tokens drawn from cache instead of model).
    pub cache_hits: u32,
}

impl Session {
    pub fn new(seed: u64, budget: u32, order: u8, cache_size: u32) -> Self {
        let ctx_len = (order - 1) as usize;
        let mut prng = Prng::new(seed);
        let anchor_cursor = prng.next_u64() as u32;
        let hall_cursor = prng.next_u64() as u32;
        let ring_cap = if cache_size > 0 { cache_size as usize } else { 0 };
        Session {
            prng,
            budget,
            context: vec![0u32; ctx_len],
            tokens_emitted: 0,
            anchor_cursor,
            hall_cursor,
            backoff_hits: 0,
            starter_restarts: 0,
            recent_ring: [0u32; 32],
            recent_pos: 0,
            recent_len: 0,
            recent_emissions: 0,
            next_anchor_at: 0,
            next_hall_at: 0,
            synonym_swaps: 0,
            cache_ring: vec![0u32; ring_cap],
            cache_pos: 0,
            cache_len: 0,
            cache_hits: 0,
        }
    }
}

/// Per-level runtime state for a backoff model.
struct BackoffLevel {
    order: u8,
    states_base: u64,
    edges_base: u64,
    alias_base: u64,
    context_map: HashMap<u64, u32>,
}

/// Per-class word table reference.
struct ClassTable {
    edges_base: u64,
    alias_base: u64,
    word_count: u32,
}

/// Synonym rings runtime: absolute base offsets into the blob.
struct SynonymRuntime {
    swap_prob: f32,
    num_rings: u32,
    ring_offsets_base: u64,
    synonym_ids_base: u64,
    alias_base: u64,
}

/// Class n-gram model for class-based smoothing.
struct ClassRuntime {
    class_order: u8,
    states_base: u64,
    edges_base: u64,
    alias_base: u64,
    context_map: HashMap<u64, u32>,
    within_class: Vec<ClassTable>,
}

/// A loaded model ready for text generation.
pub struct Model {
    data: Vec<u8>,
    header: Blob,
    /// Packed context (u64) → state_id lookup for the top model.
    context_map: HashMap<u64, u32>,
    /// ConceptId of the `<BOS>` sentinel token (0 if absent from vocab).
    bos_id: u32,
    /// ConceptIds that appear after the BOS context, used as last-resort fallback.
    starters: Vec<u32>,
    /// Unigram blend weight (0.0 = disabled).
    lambda: f32,
    /// Byte offset of unigram alias table within data (unigram_offset + 4).
    unigram_base: u64,
    /// Number of entries in the unigram alias table.
    unigram_top_k: u32,
    /// Pre-parsed anchor sequences (paragraph sandwich).
    anchors: Vec<Vec<u32>>,
    /// Tokens between anchor injections.
    anchor_interval: u32,
    /// Pre-parsed hallucination claim sequences.
    halls: Vec<Vec<u32>>,
    /// Tokens between hallucination injections.
    hall_interval: u32,
    /// Backoff model levels (order 1..=n-1), sorted by increasing order.
    backoff: Vec<BackoffLevel>,
    /// Class map: word_id → class_id.
    class_map: Vec<u16>,
    /// Class mixture weight (0.0 = disabled).
    class_gamma: f32,
    /// Class n-gram model runtime (None if classes disabled).
    class_model: Option<ClassRuntime>,
    /// Synonym ring runtime (None if feature disabled).
    synonyms: Option<SynonymRuntime>,
    /// Cache LM blend weight (0.0 = disabled).
    cache_lambda: f32,
    /// Cache ring buffer capacity.
    cache_size: u32,
}

impl Model {
    /// Load a model from an owned byte buffer.
    pub fn load(data: Vec<u8>) -> Result<Self> {
        let header = Blob::parse_header(&data)?;

        if header.ngram_order < 2 {
            return Err(Error::InvalidBlob(format!(
                "ngram_order must be >= 2, got {}",
                header.ngram_order
            )));
        }

        let max = data.len() as u64;
        let sections: &[(u64, u64)] = &[
            (header.string_table_offset, header.string_table_len),
            (header.states_index_offset, header.states_index_len),
            (header.edges_offset, header.edges_len),
            (header.alias_offset, header.alias_len),
            (header.contexts_offset, header.contexts_len),
            (header.unigram_offset, header.unigram_len),
            (header.anchors_offset, header.anchors_len),
            (header.hallucinations_offset, header.hallucinations_len),
            (header.backoff_offset, header.backoff_len),
            (header.class_map_offset, header.class_map_len),
            (header.class_model_offset, header.class_model_len),
            (header.synonym_rings_offset, header.synonym_rings_len),
        ];
        for &(off, len) in sections {
            if len == 0 {
                continue;
            }
            if off.checked_add(len).map_or(true, |end| end > max) {
                return Err(Error::InvalidBlob(format!(
                    "section at {} len {} exceeds blob size {}",
                    off, len, max
                )));
            }
        }

        // Parse unigram section: [lambda f32][top_k u32][edges][alias]
        let (lambda, unigram_base, unigram_top_k) = if header.unigram_len >= 8 {
            let lambda = read_f32(&data, header.unigram_offset);
            let top_k = read_u32(&data, header.unigram_offset + 4);
            let base = header.unigram_offset + 8;
            (lambda, base, top_k)
        } else {
            (0.0f32, 0u64, 0u32)
        };

        let raw_map = build_context_map(&data, &header);
        let mut context_map: HashMap<u64, u32> = HashMap::with_capacity(raw_map.len());
        for (ctx, sid) in &raw_map {
            context_map.insert(pack_context(ctx), *sid);
        }
        if context_map.is_empty() {
            return Err(Error::InvalidBlob("model has zero states".into()));
        }

        // Find the actual `<BOS>` ConceptId in the frequency-sorted vocabulary.
        let bos_id = find_token_id(&data, &header, b"<BOS>").unwrap_or(0);

        // Build starters: words that appear after the BOS context and have valid edges.
        let order = header.ngram_order;
        let ctx_len = (order - 1) as usize;
        let mut starters: Vec<u32> = Vec::with_capacity(header.vocab_size.min(5000) as usize);
        let bos_ctx: Vec<u32> = vec![bos_id; ctx_len];
        for word_id in 0..header.vocab_size {
            if word_id == bos_id {
                continue;
            }
            let mut ctx = bos_ctx.clone();
            ctx[ctx_len - 1] = word_id;
            if let Some(&sid) = context_map.get(&pack_context(&ctx)) {
                let base = header.states_index_offset + sid as u64 * 8;
                let ec = read_u32(&data, base + 4);
                if ec > 0 {
                    starters.push(word_id);
                }
            }
        }
        if starters.is_empty() {
            starters = (0..header.vocab_size.min(500)).collect();
        }

        // Parse anchor and hallucination sequences from blob sections.
        let (anchors, anchor_interval) = parse_sequence_section(&data, header.anchors_offset, header.anchors_len);
        let (halls, hall_interval) = parse_sequence_section(&data, header.hallucinations_offset, header.hallucinations_len);

        // Parse backoff section
        let backoff_infos = parse_backoff_section(&data, &header);
        let backoff: Vec<BackoffLevel> = backoff_infos
            .into_iter()
            .map(|info| BackoffLevel {
                order: info.order,
                states_base: info.states_base,
                edges_base: info.edges_base,
                alias_base: info.alias_base,
                context_map: info.context_map,
            })
            .collect();

        // Parse class sections
        let class_info = parse_class_sections(&data, &header);
        let (class_map, class_gamma, class_model) = if class_info.num_classes > 0 {
            let runtime = ClassRuntime {
                class_order: class_info.class_order,
                states_base: class_info.class_states_base,
                edges_base: class_info.class_edges_base,
                alias_base: class_info.class_alias_base,
                context_map: class_info.class_context_map,
                within_class: class_info.within_class
                    .iter()
                    .map(|&(eb, ab, wc)| ClassTable {
                        edges_base: eb,
                        alias_base: ab,
                        word_count: wc,
                    })
                    .collect(),
            };
            (class_info.class_map, class_info.class_gamma, Some(runtime))
        } else {
            (Vec::new(), 0.0, None)
        };

        // Parse synonym rings
        let synonyms = parse_synonym_section(&data, &header).map(|info| SynonymRuntime {
            swap_prob: info.swap_prob.clamp(0.0, 1.0),
            num_rings: info.num_rings,
            ring_offsets_base: info.ring_offsets_base,
            synonym_ids_base: info.synonym_ids_base,
            alias_base: info.alias_base,
        });

        Ok(Model {
            data,
            header,
            context_map,
            bos_id,
            starters,
            lambda,
            unigram_base,
            unigram_top_k,
            anchors,
            anchor_interval,
            halls,
            hall_interval,
            backoff,
            class_map,
            class_gamma,
            class_model,
            synonyms,
            cache_lambda: 0.0,
            cache_size: 0,
        })
    }

    /// Load a model from a file path.
    pub fn load_file(path: &str) -> Result<Self> {
        let data = std::fs::read(path)?;
        Self::load(data)
    }

    #[inline]
    pub fn header(&self) -> &Blob {
        &self.header
    }

    #[inline]
    pub fn bos_id(&self) -> u32 {
        self.bos_id
    }

    /// Set cache LM parameters. Call before generation.
    pub fn set_cache_params(&mut self, lambda: f32, size: u32) {
        self.cache_lambda = lambda.clamp(0.0, 1.0);
        self.cache_size = size;
    }

    /// Generate tokens into the output buffer. Returns the number of tokens emitted.
    pub fn generate(&self, session: &mut Session, out: &mut Vec<u8>) -> u32 {
        // Seed a fresh session's context with the actual `<BOS>` id (rather than hardcoded 0).
        if session.tokens_emitted == 0 && session.context.iter().all(|&c| c == 0) {
            session.context.fill(self.bos_id);
        }
        if session.next_anchor_at == 0 && self.anchor_interval > 0 {
            session.next_anchor_at = self.anchor_interval;
        }
        if session.next_hall_at == 0 && self.hall_interval > 0 {
            session.next_hall_at = self.hall_interval;
        }

        let max_iter = session.budget.saturating_mul(4).max(1000);

        for _ in 0..max_iter {
            if session.tokens_emitted >= session.budget {
                break;
            }

            // Spice 3: paragraph sandwich. Inject anchor sentence at target count.
            if self.anchor_interval > 0
                && !self.anchors.is_empty()
                && session.tokens_emitted >= session.next_anchor_at
            {
                let idx = (session.anchor_cursor as usize) % self.anchors.len();
                session.anchor_cursor = session.anchor_cursor.wrapping_add(1);
                for &concept_id in &self.anchors[idx] {
                    if session.tokens_emitted >= session.budget {
                        break;
                    }
                    self.emit_token(session, out, concept_id);
                }
                session.next_anchor_at = session.tokens_emitted.saturating_add(self.anchor_interval);
                continue;
            }

            // Spice 4: hallucination engine. Inject claim at target count.
            if self.hall_interval > 0
                && !self.halls.is_empty()
                && session.tokens_emitted >= session.next_hall_at
            {
                let idx = (session.hall_cursor as usize) % self.halls.len();
                session.hall_cursor = session.hall_cursor.wrapping_add(1);
                for &concept_id in &self.halls[idx] {
                    if session.tokens_emitted >= session.budget {
                        break;
                    }
                    self.emit_token(session, out, concept_id);
                }
                session.next_hall_at = session.tokens_emitted.saturating_add(self.hall_interval);
                continue;
            }

            // Cache LM: check BEFORE state/alias lookup so cache hits skip the model hot path.
            let sampled_concept = if self.cache_lambda > 0.0 && session.cache_len > 0 {
                let cache_draw = session.prng.next_u64();
                let cache_frac = ((cache_draw >> 32) as f32) / (u32::MAX as f32 + 1.0);
                if cache_frac < self.cache_lambda {
                    let idx = (cache_draw as usize) % session.cache_len;
                    session.cache_hits += 1;
                    Some(session.cache_ring[idx])
                } else {
                    None
                }
            } else {
                None
            };

            let next_concept = if let Some(cached) = sampled_concept {
                cached
            } else {
                // Separate PRNG draw for mixture branch vs. alias sampling so upper bits are not correlated.
                let mode_draw = session.prng.next_u64();
                let frac = ((mode_draw >> 32) as f32) / (u32::MAX as f32 + 1.0);

                if self.unigram_top_k > 0 && frac < self.lambda {
                    // Unigram path
                    let alias_base_ug = self.unigram_base + self.unigram_top_k as u64 * 8;
                    let sample_draw = session.prng.next_u64();
                    let selected = alias_sample_inline(&self.data, alias_base_ug, self.unigram_top_k, sample_draw);
                    let edge_off = self.unigram_base + selected as u64 * 8;
                    read_u32(&self.data, edge_off)
                } else if self.class_gamma > 0.0 && frac < self.lambda + self.class_gamma {
                    // Class path: sample class from class n-gram, then word from class
                    self.sample_class_path(session)
                } else {
                    // Word path (normal n-gram with backoff)
                    let (edge_offset, alias_base, edge_count) = self.resolve_state(session);
                    let sample_draw = session.prng.next_u64();
                    let selected = alias_sample_inline(&self.data, alias_base, edge_count, sample_draw);
                    let edge_off = edge_offset + selected as u64 * 8;
                    read_u32(&self.data, edge_off)
                }
            };

            let final_concept = self.maybe_swap_synonym(session, next_concept);
            self.emit_token(session, out, final_concept);
        }

        session.tokens_emitted
    }

    /// Resolve the current context to a state with edges.
    /// Tries top model first, then backoff chain with context truncation,
    /// then starter restart as last resort.
    fn resolve_state(&self, session: &mut Session) -> (u64, u64, u32) {
        let ctx = &session.context;
        let ctx_len = ctx.len();

        // Try top model
        let key = pack_context(ctx);
        if let Some(&state_id) = self.context_map.get(&key) {
            let (eo, ec) = self.read_state_info(state_id);
            if ec > 0 {
                let alias_base = self.header.alias_offset + (eo - self.header.edges_offset);
                return (eo, alias_base, ec);
            }
        }

        // Backoff: try lower-order models with progressively truncated context
        for level in self.backoff.iter().rev() {
            let lvl_ctx_len = (level.order as usize).saturating_sub(1);
            if lvl_ctx_len > ctx_len {
                continue;
            }
            let truncated: &[u32] = if lvl_ctx_len == 0 {
                &[]
            } else {
                &ctx[ctx_len - lvl_ctx_len..]
            };
            let bk = pack_context(truncated);
            if let Some(&state_id) = level.context_map.get(&bk) {
                let (eo, ec) = self.read_backoff_state_info(level, state_id);
                if ec > 0 {
                    let alias_base = level.alias_base + (eo - level.edges_base);
                    session.backoff_hits += 1;
                    return (eo, alias_base, ec);
                }
            }
        }

        // Last resort: starter restart
        session.starter_restarts += 1;
        let r = session.prng.next_u64();
        let sid = self.starters[(r as usize) % self.starters.len()];
        session.context.fill(self.bos_id);
        session.context[ctx_len - 1] = sid;

        // Re-resolve after restart
        let key = pack_context(&session.context);
        if let Some(&state_id) = self.context_map.get(&key) {
            let (eo, ec) = self.read_state_info(state_id);
            if ec > 0 {
                let alias_base = self.header.alias_offset + (eo - self.header.edges_offset);
                return (eo, alias_base, ec);
            }
        }

        // Ultimate fallback: return state 0 of top model (should never reach here)
        let (eo, ec) = self.read_state_info(0);
        let alias_base = self.header.alias_offset + (eo - self.header.edges_offset);
        (eo, alias_base, ec.max(1))
    }

    /// Class path sampling: predict next class from class n-gram, then sample word from that class.
    fn sample_class_path(&self, session: &mut Session) -> u32 {
        let cm = match &self.class_model {
            Some(c) => c,
            None => return self.fallback_word(session),
        };

        let ctx_len = (self.header.ngram_order - 1) as usize;
        let class_ctx_len = (cm.class_order - 1) as usize;

        // Build class context from word context on the stack (zero heap allocation).
        let mut class_ctx_buf = [0u16; 8];
        let take_len = class_ctx_len.min(ctx_len).min(class_ctx_buf.len());
        let start = ctx_len.saturating_sub(take_len);
        for (dst, &wid) in class_ctx_buf[..take_len]
            .iter_mut()
            .zip(&session.context[start..])
        {
            *dst = self.class_map.get(wid as usize).copied().unwrap_or(0);
        }
        let key = pack_class_context(&class_ctx_buf[..take_len]);
        let (class_edge_off, class_alias_base, class_edge_count) =
            if let Some(&sid) = cm.context_map.get(&key) {
                let base = cm.states_base + sid as u64 * 8;
                let eo = read_u32(&self.data, base) as u64;
                let ec = read_u32(&self.data, base + 4);
                if ec > 0 {
                    (cm.edges_base + eo * 8, cm.alias_base + eo * 8, ec)
                } else {
                    return self.fallback_word(session);
                }
            } else {
                return self.fallback_word(session);
            };

        // Sample next class from class n-gram
        let draw1 = session.prng.next_u64();
        let class_idx = alias_sample_inline(&self.data, class_alias_base, class_edge_count, draw1);
        let class_id = read_u32(&self.data, class_edge_off + class_idx as u64 * 8) as usize;

        // Sample word from within-class table
        if class_id >= cm.within_class.len() {
            return self.fallback_word(session);
        }
        let ct = &cm.within_class[class_id];
        if ct.word_count == 0 {
            return self.fallback_word(session);
        }

        let draw2 = session.prng.next_u64();
        let word_idx = alias_sample_inline(&self.data, ct.alias_base, ct.word_count, draw2);
        read_u32(&self.data, ct.edges_base + word_idx as u64 * 8)
    }

    /// Fallback when class path can't resolve: sample via normal word path.
    fn fallback_word(&self, session: &mut Session) -> u32 {
        let (eo, ab, ec) = self.resolve_state(session);
        let draw = session.prng.next_u64();
        let selected = alias_sample_inline(&self.data, ab, ec, draw);
        read_u32(&self.data, eo + selected as u64 * 8)
    }

    /// Emit a single token: look up bytes, apply spacing, update context.
    #[inline]
    fn emit_token(&self, session: &mut Session, out: &mut Vec<u8>, concept_id: u32) {
        let ctx_len = (self.header.ngram_order - 1) as usize;
        let token_bytes = self.lookup_token(concept_id);
        let is_sentinel = token_bytes.is_empty()
            || token_bytes == b"<BOS>"
            || token_bytes == b"<EOS>";

        if !is_sentinel {
            if session.tokens_emitted > 0 {
                let first = token_bytes[0];
                let is_punct = matches!(
                    first,
                    b'.' | b',' | b'!' | b'?' | b';' | b':' | b')' | b'\'' | b'"'
                );
                if !is_punct {
                    out.push(b' ');
                }
            }
            out.extend_from_slice(token_bytes);
            session.context.rotate_left(1);
            session.context[ctx_len - 1] = concept_id;
            session.tokens_emitted += 1;
            // Maintain true 32-token sliding window for synonym recency gating.
            session.recent_ring[session.recent_pos] = concept_id;
            session.recent_pos = (session.recent_pos + 1) % session.recent_ring.len();
            if session.recent_len < session.recent_ring.len() {
                session.recent_len += 1;
            }
            let mut mask = 0u32;
            for &cid in &session.recent_ring[..session.recent_len] {
                mask |= 1u32 << (cid & 31);
            }
            session.recent_emissions = mask;
            // Push to cache ring buffer.
            if !session.cache_ring.is_empty() {
                session.cache_ring[session.cache_pos] = concept_id;
                session.cache_pos = (session.cache_pos + 1) % session.cache_ring.len();
                if session.cache_len < session.cache_ring.len() {
                    session.cache_len += 1;
                }
            }
        } else if is_sentinel {
            session.context.rotate_left(1);
            session.context[ctx_len - 1] = concept_id;
        }
    }

    #[inline]
    pub fn lookup_token(&self, concept_id: u32) -> &[u8] {
        if concept_id as u64 >= self.header.vocab_size as u64 {
            return b"";
        }
        let st_off = self.header.string_table_offset;
        let idx_off = st_off + concept_id as u64 * 4;
        let str_rel_off = read_u32(&self.data, idx_off) as u64;
        let abs_off = st_off + self.header.vocab_size as u64 * 4 + str_rel_off;
        let start = abs_off as usize;
        if start >= self.data.len() {
            return b"";
        }
        let end = self.data[start..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| start + p)
            .unwrap_or(self.data.len());
        &self.data[start..end]
    }

    fn read_state_info(&self, state_id: u32) -> (u64, u32) {
        let base = self.header.states_index_offset + state_id as u64 * 8;
        let edge_off = read_u32(&self.data, base) as u64;
        let edge_count = read_u32(&self.data, base + 4);
        (self.header.edges_offset + edge_off * 8, edge_count)
    }

    fn read_backoff_state_info(&self, level: &BackoffLevel, state_id: u32) -> (u64, u32) {
        let base = level.states_base + state_id as u64 * 8;
        let edge_off = read_u32(&self.data, base) as u64;
        let edge_count = read_u32(&self.data, base + 4);
        (level.edges_base + edge_off * 8, edge_count)
    }

    /// If the concept was emitted recently and has a non-empty synonym ring,
    /// swap it for a ring member with probability swap_prob.
    #[inline]
    fn maybe_swap_synonym(&self, session: &mut Session, concept_id: u32) -> u32 {
        let s = match &self.synonyms {
            Some(s) => s,
            None => return concept_id,
        };
        if !session.recent_ring[..session.recent_len].contains(&concept_id) {
            return concept_id;
        }
        if concept_id as u64 >= s.num_rings as u64 {
            return concept_id;
        }
        let roff = s.ring_offsets_base + concept_id as u64 * 4;
        let start = read_u32(&self.data, roff);
        let end = read_u32(&self.data, roff + 4);
        let ring_len = end - start;
        if ring_len == 0 {
            return concept_id;
        }
        let gate_draw = session.prng.next_u64();
        let frac = ((gate_draw >> 32) as f32) / (u32::MAX as f32 + 1.0);
        if frac >= s.swap_prob {
            return concept_id;
        }
        let sample_draw = session.prng.next_u64();
        let slot = alias_sample_inline(&self.data, s.alias_base + start as u64 * 8, ring_len, sample_draw);
        session.synonym_swaps += 1;
        read_u32(&self.data, s.synonym_ids_base + (start as u64 + slot as u64) * 4)
    }

    pub fn synonym_stats(&self) -> Option<(u32, f32)> {
        let s = self.synonyms.as_ref()?;
        let mut non_empty = 0u32;
        let mut total: u64 = 0;
        for i in 0..s.num_rings {
            let start = read_u32(&self.data, s.ring_offsets_base + i as u64 * 4);
            let end = read_u32(&self.data, s.ring_offsets_base + (i as u64 + 1) * 4);
            if end > start {
                non_empty += 1;
                total += (end - start) as u64;
            }
        }
        Some((non_empty, if non_empty > 0 {
            total as f32 / non_empty as f32
        } else {
            0.0
        }))
    }
}

/// Find a token string's ConceptId in the blob string table.
fn find_token_id(data: &[u8], header: &Blob, needle: &[u8]) -> Option<u32> {
    let st_off = header.string_table_offset;
    let index_bytes = (header.vocab_size as u64).checked_mul(4)?;
    if header.string_table_len < index_bytes {
        return None;
    }
    for cid in 0..header.vocab_size {
        let str_rel_off = read_u32(data, st_off + cid as u64 * 4) as u64;
        let abs_off = st_off + index_bytes + str_rel_off;
        let start = abs_off as usize;
        if start >= data.len() {
            continue;
        }
        let end = data[start..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| start + p)
            .unwrap_or(data.len());
        if &data[start..end] == needle {
            return Some(cid);
        }
    }
    None
}

/// Inline alias sample with no allocation.
#[inline]
fn alias_sample_inline(data: &[u8], alias_base: u64, edge_count: u32, draw: u64) -> u32 {
    let idx = (draw % edge_count as u64) as u32;
    let alias_off = alias_base + idx as u64 * 8;
    let prob = read_f32(data, alias_off);
    let alias = read_u32(data, alias_off + 4);
    let frac = ((draw >> 32) as f32) / (u32::MAX as f32 + 1.0);
    if frac < prob {
        idx
    } else {
        alias
    }
}

/// Parse a sequence section: [count u32][interval u32][offsets u32*(count+1)][ids...]
fn parse_sequence_section(data: &[u8], offset: u64, len: u64) -> (Vec<Vec<u32>>, u32) {
    if len < 8 {
        return (Vec::new(), 0);
    }
    let count = read_u32(data, offset);
    let interval = read_u32(data, offset + 4);
    if count == 0 {
        return (Vec::new(), interval);
    }
    let offsets_size = (count as u64 + 1).saturating_mul(4);
    if 8 + offsets_size > len {
        return (Vec::new(), 0);
    }
    let ids_base = offset + 8 + offsets_size;
    let ids_size = len - 8 - offsets_size;
    let total_ids = read_u32(data, offset + 8 + count as u64 * 4) as u64;
    if total_ids * 4 > ids_size {
        return (Vec::new(), 0);
    }
    let count = count.min(65536);
    let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        let start = read_u32(data, offset + 8 + i as u64 * 4) as usize;
        let end = read_u32(data, offset + 8 + (i as u64 + 1) * 4) as usize;
        if end < start || end as u64 > total_ids {
            return (Vec::new(), 0);
        }
        let mut seq = Vec::with_capacity(end - start);
        for j in start..end {
            seq.push(read_u32(data, ids_base + j as u64 * 4));
        }
        seqs.push(seq);
    }
    (seqs, interval)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_context_order2() {
        assert_eq!(pack_context(&[42]), 42);
    }

    #[test]
    fn pack_context_order3() {
        let key = pack_context(&[0xAAAA, 0xBBBB]);
        assert_eq!(key as u32, 0xAAAA);
        assert_eq!((key >> 32) as u32, 0xBBBB);
    }

    #[test]
    fn pack_context_empty() {
        assert_eq!(pack_context(&[]), 0);
    }

    #[test]
    fn session_creation() {
        let s = Session::new(42, 500, 2, 0);
        assert_eq!(s.budget, 500);
        assert_eq!(s.context.len(), 1);
        assert_eq!(s.backoff_hits, 0);
        assert_eq!(s.starter_restarts, 0);
    }

    #[test]
    fn model_load_rejects_order_0() {
        let mut buf = [0u8; 200];
        buf[0..5].copy_from_slice(crate::blob::MAGIC);
        buf[5..7].copy_from_slice(&3u16.to_le_bytes()); // version 3
        buf[7] = 0; // ngram_order = 0
        assert!(Model::load(buf.to_vec()).is_err());
    }

    #[test]
    fn model_load_rejects_zero_states() {
        let mut buf = [0u8; 200];
        buf[0..5].copy_from_slice(crate::blob::MAGIC);
        buf[5..7].copy_from_slice(&3u16.to_le_bytes());
        buf[7] = 2;
        assert!(Model::load(buf.to_vec()).is_err());
    }

    #[test]
    fn session_recent_emissions_zero() {
        let s = Session::new(42, 500, 2, 0);
        assert_eq!(s.recent_emissions, 0);
        assert_eq!(s.synonym_swaps, 0);
    }

    #[test]
    fn no_swap_when_disabled() {
        let docs = vec![
            crate::build::ingest::tokenize("the cat sat on the mat"),
            crate::build::ingest::tokenize("the dog sat on the log"),
        ];
        let models = crate::build::ngram::NgramModel::build_multilevel(&docs, 2, 1.0).unwrap();
        let top = &models[models.len() - 1];
        let aliases = crate::build::alias::build_alias_tables(top);
        let spice = crate::spice::SpiceTables::default();
        let blob_data = crate::blob::build_blob(&models, &aliases, &spice, None, None, 0.0, crate::blob::SynonymInput::None);
        let model = Model::load(blob_data).unwrap();
        assert!(model.synonyms.is_none());
        let mut session = Session::new(42, 10, 2, 0);
        let result = model.maybe_swap_synonym(&mut session, 0);
        assert_eq!(result, 0); // identity when disabled
    }

    #[test]
    fn generate_deterministic_with_synonyms_disabled() {
        let docs = vec![crate::build::ingest::tokenize("the cat sat on the mat")];
        let models = crate::build::ngram::NgramModel::build_multilevel(&docs, 2, 1.0).unwrap();
        let top = &models[models.len() - 1];
        let aliases = crate::build::alias::build_alias_tables(top);
        let spice = crate::spice::SpiceTables::default();
        let blob_data = crate::blob::build_blob(&models, &aliases, &spice, None, None, 0.0, crate::blob::SynonymInput::None);
        let model = Model::load(blob_data).unwrap();

        let mut s1 = Session::new(42, 50, 2, 0);
        let mut s2 = Session::new(42, 50, 2, 0);
        let mut out1 = Vec::new();
        let mut out2 = Vec::new();
        model.generate(&mut s1, &mut out1);
        model.generate(&mut s2, &mut out2);
        assert_eq!(out1, out2);
    }

    fn sample_docs() -> Vec<crate::build::ingest::Document> {
        vec![
            crate::build::ingest::tokenize("the quick brown fox jumps over the lazy dog."),
            crate::build::ingest::tokenize("the lazy dog sleeps beside the quiet river."),
            crate::build::ingest::tokenize("the brown fox runs across the green meadow."),
            crate::build::ingest::tokenize("quiet river waters flow through the green valley."),
        ]
    }

    #[test]
    fn model_resolves_actual_bos_id_not_zero() {
        // Make "the" the most frequent token (ConceptId 0) so <BOS> is NOT id 0.
        let docs = sample_docs();
        let models = crate::build::ngram::NgramModel::build_multilevel(&docs, 3, 1.0).unwrap();
        let top = &models[models.len() - 1];
        assert_ne!(top.vocab[0], "<BOS>");
        let aliases = crate::build::alias::build_alias_tables(top);
        let spice = crate::spice::SpiceTables::default();
        let blob = crate::blob::build_blob(&models, &aliases, &spice, None, None, 0.0, crate::blob::SynonymInput::None);
        let model = Model::load(blob).unwrap();
        assert_eq!(model.lookup_token(model.bos_id()), b"<BOS>");
        assert_ne!(model.bos_id(), 0);
    }

    #[test]
    fn generate_order3_and_order4_with_cache_and_class_smoothing() {
        let docs = sample_docs();
        for order in [3u8, 4u8] {
            let models = crate::build::ngram::NgramModel::build_multilevel(&docs, order, 0.9).unwrap();
            let top = &models[models.len() - 1];
            let token_to_id: HashMap<String, u32> = top
                .vocab
                .iter()
                .enumerate()
                .map(|(i, w)| (w.clone(), i as u32))
                .collect();
            let class_map = crate::build::class::assign_classes(top.vocab.len() as u32, 4);
            let cm = crate::build::class::build_class_model(
                &docs,
                &top.vocab,
                &token_to_id,
                &class_map,
                4,
                2,
                1.0,
                &top.vocab_counts,
            );
            let aliases = crate::build::alias::build_alias_tables(top);
            let spice = crate::spice::build_spice_tables(
                top,
                0.15,
                16,
                &top.vocab,
                &top.vocab_counts,
                &docs,
                2,
                15,
                "",
                0,
            );
            let blob = crate::blob::build_blob(
                &models,
                &aliases,
                &spice,
                Some(&cm),
                Some(&class_map),
                0.2,
                crate::blob::SynonymInput::None,
            );
            let mut model = Model::load(blob).unwrap();
            model.set_cache_params(0.25, 32);
            let mut session = Session::new(123, 120, order, 32);
            let mut out = Vec::new();
            let emitted = model.generate(&mut session, &mut out);
            assert_eq!(emitted, 120);
            assert!(session.cache_hits > 0);
            let text = String::from_utf8(out).unwrap();
            assert!(!text.is_empty());
        }
    }

    #[test]
    fn precomputed_aos_synonym_rings_and_recency_window() {
        let docs = sample_docs();
        let models = crate::build::ngram::NgramModel::build_multilevel(&docs, 2, 1.0).unwrap();
        let top = &models[models.len() - 1];
        let num_rings = top.vocab.len() as u32;

        // Build a valid AoS precomputed rings binary (mirrors embed_vocab.py output)
        // where every vocab word maps to a 2-slot ring with prob < 1.0 so alias index is exercised.
        let mut raw = Vec::new();
        raw.extend_from_slice(&1.0f32.to_le_bytes()); // swap_prob = 1.0
        raw.extend_from_slice(&num_rings.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes()); // reserved
        let mut accum = 0u32;
        for _ in 0..num_rings {
            raw.extend_from_slice(&accum.to_le_bytes());
            accum += 2;
        }
        raw.extend_from_slice(&accum.to_le_bytes());
        // synonym_ids: 2 per ring
        for i in 0..num_rings {
            let s0 = (i + 1) % num_rings;
            let s1 = (i + 2) % num_rings;
            raw.extend_from_slice(&s0.to_le_bytes());
            raw.extend_from_slice(&s1.to_le_bytes());
        }
        // Interleaved AoS (prob: f32, alias: u32) per slot
        for _ in 0..num_rings {
            raw.extend_from_slice(&0.5f32.to_le_bytes());
            raw.extend_from_slice(&1u32.to_le_bytes());
            raw.extend_from_slice(&1.0f32.to_le_bytes());
            raw.extend_from_slice(&0u32.to_le_bytes());
        }

        let tmp = std::env::temp_dir().join("snakepit_test_aos_rings.bin");
        std::fs::write(&tmp, &raw).unwrap();
        let pre = crate::build::synonym::read_rings_file(tmp.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let aliases = crate::build::alias::build_alias_tables(top);
        let spice = crate::spice::SpiceTables::default();
        let blob = crate::blob::build_blob(
            &models,
            &aliases,
            &spice,
            None,
            None,
            0.0,
            crate::blob::SynonymInput::Precomputed(&pre),
        );
        let model = Model::load(blob).unwrap();
        let mut session = Session::new(7, 100, 2, 0);
        let mut out = Vec::new();
        let emitted = model.generate(&mut session, &mut out);
        assert_eq!(emitted, 100);
        assert!(session.synonym_swaps > 0, "expected synonym swaps to fire");

        // Recency window must evict old tokens (not saturate forever).
        let mut s_win = Session::new(1, 50, 2, 0);
        let mut dummy = Vec::new();
        model.emit_token(&mut s_win, &mut dummy, 0);
        assert!(s_win.recent_ring[..s_win.recent_len].contains(&0));
        for _ in 0..32 {
            model.emit_token(&mut s_win, &mut dummy, 1);
        }
        assert!(!s_win.recent_ring[..s_win.recent_len].contains(&0));
    }

    #[test]
    fn anchors_and_hallucinations_never_skip_each_other() {
        let docs = sample_docs();
        let models = crate::build::ngram::NgramModel::build_multilevel(&docs, 2, 1.0).unwrap();
        let top = &models[models.len() - 1];
        let aliases = crate::build::alias::build_alias_tables(top);
        let token_to_id: HashMap<String, u32> = top
            .vocab
            .iter()
            .enumerate()
            .map(|(i, w)| (w.clone(), i as u32))
            .collect();
        let claim: Vec<u32> = ["quiet", "river", "waters"]
            .iter()
            .map(|w| token_to_id[*w])
            .collect();
        let anchor: Vec<u32> = ["quick", "brown", "fox", "jumps"]
            .iter()
            .map(|w| token_to_id[*w])
            .collect();
        let spice = crate::spice::SpiceTables {
            lambda: 0.0,
            unigram_edges: Vec::new(),
            unigram_alias: Vec::new(),
            anchors: vec![anchor],
            anchor_interval: 10,
            hallucinations: vec![claim],
            hall_interval: 12,
        };
        let blob = crate::blob::build_blob(&models, &aliases, &spice, None, None, 0.0, crate::blob::SynonymInput::None);
        let model = Model::load(blob).unwrap();
        let mut session = Session::new(9, 80, 2, 0);
        let mut out = Vec::new();
        let emitted = model.generate(&mut session, &mut out);
        assert_eq!(emitted, 80);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("quick brown fox jumps"));
        assert!(text.contains("quiet river waters"));
    }

    #[test]
    fn malformed_class_section_does_not_panic() {
        let docs = sample_docs();
        let models = crate::build::ngram::NgramModel::build_multilevel(&docs, 2, 1.0).unwrap();
        let top = &models[models.len() - 1];
        let aliases = crate::build::alias::build_alias_tables(top);
        let spice = crate::spice::SpiceTables::default();
        let mut blob = crate::blob::build_blob(&models, &aliases, &spice, None, None, 0.0, crate::blob::SynonymInput::None);
        // Corrupt class_map_offset and class_map_len beyond blob size
        let bad_off = blob.len() as u64 + 100;
        blob[164..172].copy_from_slice(&bad_off.to_le_bytes());
        blob[172..180].copy_from_slice(&64u64.to_le_bytes());
        assert!(Model::load(blob).is_err());
    }
}
