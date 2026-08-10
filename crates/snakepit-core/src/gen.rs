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
    /// Saturating bitmap of the last 32 distinct emitted concept ids (id & 31).
    pub recent_emissions: u32,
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
            recent_emissions: 0,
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

        // Build starters: words that appear after the BOS context and have valid edges.
        let order = header.ngram_order;
        let ctx_len = (order - 1) as usize;
        let mut starters: Vec<u32> = Vec::with_capacity(header.vocab_size.min(5000) as usize);
        let bos_ctx: Vec<u32> = vec![0u32; ctx_len];
        for word_id in 0..header.vocab_size {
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

    /// Set cache LM parameters. Call before generation.
    pub fn set_cache_params(&mut self, lambda: f32, size: u32) {
        self.cache_lambda = lambda.clamp(0.0, 1.0);
        self.cache_size = size;
    }

    /// Generate tokens into the output buffer. Returns the number of tokens emitted.
    pub fn generate(&self, session: &mut Session, out: &mut Vec<u8>) -> u32 {
        let max_iter = session.budget.saturating_mul(4).max(1000);

        for _ in 0..max_iter {
            if session.tokens_emitted >= session.budget {
                break;
            }

            // Spice 3: paragraph sandwich. Inject anchor sentence at interval.
            if self.anchor_interval > 0
                && !self.anchors.is_empty()
                && session.tokens_emitted > 0
                && session.tokens_emitted % self.anchor_interval == 0
            {
                let idx = (session.anchor_cursor as usize) % self.anchors.len();
                session.anchor_cursor = session.anchor_cursor.wrapping_add(1);
                for &concept_id in &self.anchors[idx] {
                    if session.tokens_emitted >= session.budget {
                        break;
                    }
                    self.emit_token(session, out, concept_id);
                }
                continue;
            }

            // Spice 4: hallucination engine. Inject claim at interval.
            if self.hall_interval > 0
                && !self.halls.is_empty()
                && session.tokens_emitted > 0
                && session.tokens_emitted % self.hall_interval == 0
            {
                let idx = (session.hall_cursor as usize) % self.halls.len();
                session.hall_cursor = session.hall_cursor.wrapping_add(1);
                for &concept_id in &self.halls[idx] {
                    if session.tokens_emitted >= session.budget {
                        break;
                    }
                    self.emit_token(session, out, concept_id);
                }
                continue;
            }

            // Resolve state: try top model, backoff chain, then starter fallback.
            let (edge_offset, alias_base, edge_count) =
                self.resolve_state(session);

            let draw = session.prng.next_u64();
            let frac = ((draw >> 32) as f32) / (u32::MAX as f32 + 1.0);

            let next_concept = if self.unigram_top_k > 0 && frac < self.lambda {
                // Unigram path
                let alias_base_ug = self.unigram_base + self.unigram_top_k as u64 * 8;
                let selected = alias_sample_inline(&self.data, alias_base_ug, self.unigram_top_k, draw);
                let edge_off = self.unigram_base + selected as u64 * 8;
                read_u32(&self.data, edge_off)
            } else if self.class_gamma > 0.0 && frac < self.lambda + self.class_gamma {
                // Class path: sample class from class n-gram, then word from class
                self.sample_class_path(session)
            } else {
                // Word path (normal n-gram with backoff)
                let selected = alias_sample_inline(&self.data, alias_base, edge_count, draw);
                let edge_off = edge_offset + selected as u64 * 8;
                read_u32(&self.data, edge_off)
            };

            // Cache LM: with probability cache_lambda, draw from recent history.
            let cached = if self.cache_lambda > 0.0 && session.cache_len > 0 {
                let draw2 = session.prng.next_u64();
                let frac2 = ((draw2 >> 32) as f32) / (u32::MAX as f32 + 1.0);
                if frac2 < self.cache_lambda {
                    let idx = (draw2 as usize) % session.cache_len;
                    session.cache_hits += 1;
                    session.cache_ring[idx]
                } else {
                    next_concept
                }
            } else {
                next_concept
            };

            let final_concept = self.maybe_swap_synonym(session, cached);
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
        for i in 0..ctx_len {
            session.context[i] = 0;
        }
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

        // Build class context from word context (most recent words)
        let class_ctx: Vec<u16> = if class_ctx_len == 0 {
            vec![]
        } else {
            let start = ctx_len.saturating_sub(class_ctx_len);
            session.context[start..]
                .iter()
                .map(|&wid| self.class_map.get(wid as usize).copied().unwrap_or(0))
                .collect()
        };

        // Look up class context in class n-gram
        let key = pack_class_context(&class_ctx);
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
        let is_continuation = !token_bytes.is_empty() && (token_bytes[0] & 0xC0) == 0x80;

        if !is_sentinel && !is_continuation {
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
            session.recent_emissions |= 1u32 << (concept_id & 31);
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
        if session.recent_emissions & (1u32 << (concept_id & 31)) == 0 {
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
        let draw = session.prng.next_u64();
        let frac = ((draw >> 32) as f32) / (u32::MAX as f32 + 1.0);
        if frac >= s.swap_prob {
            return concept_id;
        }
        let slot = alias_sample_inline(&self.data, s.alias_base + start as u64 * 8, ring_len, draw);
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
}
