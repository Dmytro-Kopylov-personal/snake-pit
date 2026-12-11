use std::collections::HashMap;

use crate::build::alias::{build_alias_for_edges, AliasTables};
use crate::build::class::ClassModel;
use crate::build::ngram::{Edge, NgramModel};
use crate::build::synonym::{SerializedRings, SynonymRings};

/// Synonym ring input: either computed by Rust or pre-computed by Python/FAISS.
pub enum SynonymInput<'a> {
    /// No synonym rings.
    None,
    /// Build-time computation (Rust brute-force, O(V²)).
    Compute(&'a SynonymRings),
    /// Pre-computed rings from embed_vocab.py --out-rings (FAISS fast path).
    Precomputed(&'a SerializedRings),
}
use crate::error::{Error, Result};
use crate::spice::SpiceTables;

/// Magic bytes identifying a Snake Pit blob.
pub const MAGIC: &[u8; 5] = b"SNKPT";
pub const CURRENT_VERSION: u16 = 3;
/// Bit 0 of the flags byte: synonym ring section present.
pub const FLAG_SYNONYM_RINGS: u8 = 1 << 0;

/// Blob header. All offsets are absolute byte positions within the blob.
#[derive(Debug, Clone)]
pub struct Blob {
    pub ngram_order: u8,
    pub num_states: u32,
    pub vocab_size: u32,
    pub total_edges: u32,
    pub string_table_offset: u64,
    pub string_table_len: u64,
    pub states_index_offset: u64,
    pub states_index_len: u64,
    pub edges_offset: u64,
    pub edges_len: u64,
    pub alias_offset: u64,
    pub alias_len: u64,
    pub contexts_offset: u64,
    pub contexts_len: u64,
    pub unigram_offset: u64,
    pub unigram_len: u64,
    pub anchors_offset: u64,
    pub anchors_len: u64,
    pub hallucinations_offset: u64,
    pub hallucinations_len: u64,
    // v3 fields
    pub backoff_offset: u64,
    pub backoff_len: u64,
    pub class_map_offset: u64,
    pub class_map_len: u64,
    pub class_model_offset: u64,
    pub class_model_len: u64,
    pub num_backoff_levels: u8,
    pub flags: u8,
    // v3.1: synonym ring section (flags bit 0; zeroed on old blobs)
    pub synonym_rings_offset: u64,
    pub synonym_rings_len: u64,
}

/// Wire-format header size in bytes.
pub const HEADER_SIZE: usize = 216;

impl Blob {
    /// Serialize the header into a byte buffer.
    pub fn write_header(&self, buf: &mut [u8; HEADER_SIZE]) {
        buf[..HEADER_SIZE].fill(0);
        buf[0..5].copy_from_slice(MAGIC);
        buf[5..7].copy_from_slice(&CURRENT_VERSION.to_le_bytes());
        buf[7] = self.ngram_order;
        buf[8..12].copy_from_slice(&self.num_states.to_le_bytes());
        buf[12..16].copy_from_slice(&self.vocab_size.to_le_bytes());
        buf[16..20].copy_from_slice(&self.total_edges.to_le_bytes());
        buf[20..28].copy_from_slice(&self.string_table_offset.to_le_bytes());
        buf[28..36].copy_from_slice(&self.string_table_len.to_le_bytes());
        buf[36..44].copy_from_slice(&self.states_index_offset.to_le_bytes());
        buf[44..52].copy_from_slice(&self.states_index_len.to_le_bytes());
        buf[52..60].copy_from_slice(&self.edges_offset.to_le_bytes());
        buf[60..68].copy_from_slice(&self.edges_len.to_le_bytes());
        buf[68..76].copy_from_slice(&self.alias_offset.to_le_bytes());
        buf[76..84].copy_from_slice(&self.alias_len.to_le_bytes());
        buf[84..92].copy_from_slice(&self.contexts_offset.to_le_bytes());
        buf[92..100].copy_from_slice(&self.contexts_len.to_le_bytes());
        buf[100..108].copy_from_slice(&self.unigram_offset.to_le_bytes());
        buf[108..116].copy_from_slice(&self.unigram_len.to_le_bytes());
        buf[116..124].copy_from_slice(&self.anchors_offset.to_le_bytes());
        buf[124..132].copy_from_slice(&self.anchors_len.to_le_bytes());
        buf[132..140].copy_from_slice(&self.hallucinations_offset.to_le_bytes());
        buf[140..148].copy_from_slice(&self.hallucinations_len.to_le_bytes());
        // v3 fields
        buf[148..156].copy_from_slice(&self.backoff_offset.to_le_bytes());
        buf[156..164].copy_from_slice(&self.backoff_len.to_le_bytes());
        buf[164..172].copy_from_slice(&self.class_map_offset.to_le_bytes());
        buf[172..180].copy_from_slice(&self.class_map_len.to_le_bytes());
        buf[180..188].copy_from_slice(&self.class_model_offset.to_le_bytes());
        buf[188..196].copy_from_slice(&self.class_model_len.to_le_bytes());
        buf[196] = self.num_backoff_levels;
        buf[197] = self.flags;
        // 198..200 reserved zero
        buf[200..208].copy_from_slice(&self.synonym_rings_offset.to_le_bytes());
        buf[208..216].copy_from_slice(&self.synonym_rings_len.to_le_bytes());
    }

    /// Parse a header from the start of a blob.
    pub fn parse_header(data: &[u8]) -> Result<Self> {
        if data.len() < 200 {
            return Err(Error::InvalidBlob("blob too small for header".into()));
        }
        if &data[0..5] != MAGIC {
            return Err(Error::InvalidBlob("invalid magic bytes".into()));
        }
        let version = u16::from_le_bytes([data[5], data[6]]);
        if version != CURRENT_VERSION {
            return Err(Error::InvalidBlob(format!(
                "unsupported version {} (expected {})",
                version, CURRENT_VERSION
            )));
        }
        Ok(Blob {
            ngram_order: data[7],
            num_states: u32::from_le_bytes(le4(data, 8)),
            vocab_size: u32::from_le_bytes(le4(data, 12)),
            total_edges: u32::from_le_bytes(le4(data, 16)),
            string_table_offset: u64::from_le_bytes(le8(data, 20)),
            string_table_len: u64::from_le_bytes(le8(data, 28)),
            states_index_offset: u64::from_le_bytes(le8(data, 36)),
            states_index_len: u64::from_le_bytes(le8(data, 44)),
            edges_offset: u64::from_le_bytes(le8(data, 52)),
            edges_len: u64::from_le_bytes(le8(data, 60)),
            alias_offset: u64::from_le_bytes(le8(data, 68)),
            alias_len: u64::from_le_bytes(le8(data, 76)),
            contexts_offset: u64::from_le_bytes(le8(data, 84)),
            contexts_len: u64::from_le_bytes(le8(data, 92)),
            unigram_offset: u64::from_le_bytes(le8(data, 100)),
            unigram_len: u64::from_le_bytes(le8(data, 108)),
            anchors_offset: u64::from_le_bytes(le8(data, 116)),
            anchors_len: u64::from_le_bytes(le8(data, 124)),
            hallucinations_offset: u64::from_le_bytes(le8(data, 132)),
            hallucinations_len: u64::from_le_bytes(le8(data, 140)),
            backoff_offset: u64::from_le_bytes(le8(data, 148)),
            backoff_len: u64::from_le_bytes(le8(data, 156)),
            class_map_offset: u64::from_le_bytes(le8(data, 164)),
            class_map_len: u64::from_le_bytes(le8(data, 172)),
            class_model_offset: u64::from_le_bytes(le8(data, 180)),
            class_model_len: u64::from_le_bytes(le8(data, 188)),
            num_backoff_levels: data[196],
            flags: data[197],
            // v3.1 synonym fields: only present when FLAG_SYNONYM_RINGS is set
            // and the header spans the full 216 bytes (old v3.0 blobs used 200-byte headers).
            synonym_rings_offset: if (data[197] & FLAG_SYNONYM_RINGS) != 0 && data.len() >= 216 {
                u64::from_le_bytes(le8(data, 200))
            } else {
                0
            },
            synonym_rings_len: if (data[197] & FLAG_SYNONYM_RINGS) != 0 && data.len() >= 216 {
                u64::from_le_bytes(le8(data, 208))
            } else {
                0
            },
        })
    }
}

fn le4(data: &[u8], o: usize) -> [u8; 4] {
    [data[o], data[o + 1], data[o + 2], data[o + 3]]
}
fn le8(data: &[u8], o: usize) -> [u8; 8] {
    [
        data[o], data[o + 1], data[o + 2], data[o + 3],
        data[o + 4], data[o + 5], data[o + 6], data[o + 7],
    ]
}

/// Read a u32 from a byte slice at the given absolute offset.
#[inline]
pub fn read_u32(data: &[u8], offset: u64) -> u32 {
    let o = offset as usize;
    u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]])
}

/// Read an f32 from a byte slice at the given absolute offset.
#[inline]
pub fn read_f32(data: &[u8], offset: u64) -> f32 {
    let o = offset as usize;
    f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]])
}

/// Build a complete v3 blob from multi-level n-gram models, alias tables, and spice tables.
/// `models` must be the output of `NgramModel::build_multilevel()`, orders 1..=n.
/// The last model is the top model stored in main sections; lower-order models
/// go into the backoff section.
/// `class_model` enables class-based smoothing when provided.
pub fn build_blob(
    models: &[NgramModel],
    alias_tables: &AliasTables,
    spice: &SpiceTables,
    class_model: Option<&ClassModel>,
    class_map: Option<&[u16]>,
    class_gamma: f32,
    synonym_input: SynonymInput,
) -> Vec<u8> {
    let top = models.last().expect("build_blob requires at least one model");
    let order = top.order;
    let ctx_len = (order - 1) as usize;
    let num_states = top.state_edges.len() as u32;
    let vocab_size = top.vocab.len() as u32;
    let total_edges: u32 = top.state_edges.iter().map(|e| e.len() as u32).sum();

    // Pass 1: compute section sizes
    let string_table_data_len: u64 = top.vocab.iter().map(|t| t.len() as u64 + 1).sum();
    let string_table_offsets_len = vocab_size as u64 * 4;
    let string_table_len = string_table_offsets_len + string_table_data_len;

    let states_index_len = (num_states as u64 + 1) * 8;
    let edges_len = total_edges as u64 * 8;
    let alias_len = total_edges as u64 * 8;
    let contexts_len = num_states as u64 * ctx_len as u64 * 4;

    let unigram_len = if spice.unigram_edges.is_empty() {
        0
    } else {
        let k = spice.unigram_edges.len() as u64;
        8 + k * 8 + k * 8
    };

    let anchors_len = anchor_section_len(&spice.anchors);
    let halls_len = anchor_section_len(&spice.hallucinations);

    // Backoff section: levels 1..=n-1 (models[0..n-1])
    let backoff_models = if models.len() > 1 {
        &models[..models.len() - 1]
    } else {
        &[]
    };
    let backoff_len = backoff_section_len(backoff_models);
    let num_backoff_levels = backoff_models.len() as u8;

    // Class sections
    let (class_map_len, class_model_len) = class_section_lens(class_model, vocab_size);

    // Synonym section
    let synonym_rings_len = match &synonym_input {
        SynonymInput::None => 0,
        SynonymInput::Compute(rings) => synonym_section_len(Some(rings)),
        SynonymInput::Precomputed(rings) => rings.section_len(),
    };

    // Pass 2: layout sections sequentially after header
    let header = HEADER_SIZE as u64;
    let string_table_offset = header;
    let states_index_offset = align(string_table_offset + string_table_len, 8);
    let edges_offset = align(states_index_offset + states_index_len, 8);
    let alias_offset = align(edges_offset + edges_len, 8);
    let contexts_offset = align(alias_offset + alias_len, 8);
    let unigram_offset = align(contexts_offset + contexts_len, 8);
    let anchors_offset = align(unigram_offset + unigram_len, 8);
    let hallucinations_offset = align(anchors_offset + anchors_len, 8);
    let backoff_offset = if backoff_len > 0 {
        align(hallucinations_offset + halls_len, 8)
    } else {
        0
    };
    let class_map_offset = if class_map_len > 0 {
        let after_backoff = if backoff_len > 0 {
            backoff_offset + backoff_len
        } else {
            hallucinations_offset + halls_len
        };
        align(after_backoff, 8)
    } else {
        0
    };
    let class_model_offset = if class_model_len > 0 {
        align(class_map_offset + class_map_len, 8)
    } else {
        0
    };
    let synonym_rings_offset = if synonym_rings_len > 0 {
        let after_class = if class_model_len > 0 {
            class_model_offset + class_model_len
        } else if class_map_len > 0 {
            class_map_offset + class_map_len
        } else if backoff_len > 0 {
            backoff_offset + backoff_len
        } else {
            hallucinations_offset + halls_len
        };
        align(after_class, 8)
    } else {
        0
    };
    let total_size = {
        let mut end = synonym_rings_offset + synonym_rings_len;
        if synonym_rings_len == 0 {
            end = hallucinations_offset + halls_len;
            if backoff_len > 0 {
                end = backoff_offset + backoff_len;
            }
            if class_map_len > 0 {
                end = class_map_offset + class_map_len;
            }
            if class_model_len > 0 {
                end = class_model_offset + class_model_len;
            }
        }
        end
    };

    let mut data = vec![0u8; total_size as usize];

    // Write header
    let blob = Blob {
        ngram_order: order,
        num_states,
        vocab_size,
        total_edges,
        string_table_offset,
        string_table_len,
        states_index_offset,
        states_index_len,
        edges_offset,
        edges_len,
        alias_offset,
        alias_len,
        contexts_offset,
        contexts_len,
        unigram_offset,
        unigram_len,
        anchors_offset,
        anchors_len,
        hallucinations_offset,
        hallucinations_len: halls_len,
        backoff_offset,
        backoff_len,
        class_map_offset,
        class_map_len,
        class_model_offset,
        class_model_len,
        num_backoff_levels,
        flags: if synonym_rings_len > 0 { FLAG_SYNONYM_RINGS } else { 0 },
        synonym_rings_offset,
        synonym_rings_len,
    };
    let mut header_buf = [0u8; HEADER_SIZE];
    blob.write_header(&mut header_buf);
    data[..HEADER_SIZE].copy_from_slice(&header_buf);

    // Write string table
    let offsets_start = string_table_offset as usize;
    let strings_start = offsets_start + string_table_offsets_len as usize;
    let mut current_str_off: u32 = 0;
    for (i, token) in top.vocab.iter().enumerate() {
        let off_pos = offsets_start + i * 4;
        data[off_pos..off_pos + 4].copy_from_slice(&current_str_off.to_le_bytes());
        let str_pos = strings_start + current_str_off as usize;
        let token_bytes = token.as_bytes();
        data[str_pos..str_pos + token_bytes.len()].copy_from_slice(token_bytes);
        data[str_pos + token_bytes.len()] = 0;
        current_str_off += token_bytes.len() as u32 + 1;
    }

    // Write states index
    write_states_index(&mut data, states_index_offset, &top.state_edges);

    // Write edges
    write_edges(&mut data, edges_offset, &top.state_edges);

    // Write alias tables
    let mut apos = alias_offset as usize;
    for table in alias_tables {
        for (prob, alias) in table {
            data[apos..apos + 4].copy_from_slice(&prob.to_le_bytes());
            data[apos + 4..apos + 8].copy_from_slice(&alias.to_le_bytes());
            apos += 8;
        }
    }

    // Write contexts
    write_contexts(&mut data, contexts_offset, &top.state_ids, ctx_len);

    // Write unigram section
    if unigram_len > 0 {
        let uoff = unigram_offset as usize;
        let k = spice.unigram_edges.len() as u32;
        data[uoff..uoff + 4].copy_from_slice(&spice.lambda.to_le_bytes());
        data[uoff + 4..uoff + 8].copy_from_slice(&k.to_le_bytes());
        let mut upos = uoff + 8;
        for edge in &spice.unigram_edges {
            data[upos..upos + 4].copy_from_slice(&edge.next.to_le_bytes());
            data[upos + 4..upos + 8].copy_from_slice(&edge.weight.to_le_bytes());
            upos += 8;
        }
        for (prob, alias) in &spice.unigram_alias {
            data[upos..upos + 4].copy_from_slice(&prob.to_le_bytes());
            data[upos + 4..upos + 8].copy_from_slice(&alias.to_le_bytes());
            upos += 8;
        }
    }

    // Write anchors section
    write_sequence_section(&mut data, anchors_offset, &spice.anchors, spice.anchor_interval);

    // Write hallucinations section
    write_sequence_section(&mut data, hallucinations_offset, &spice.hallucinations, spice.hall_interval);

    // Write backoff section
    if backoff_len > 0 {
        write_backoff_section(&mut data, backoff_offset, backoff_models);
    }

    // Write class sections
    if class_map_len > 0 {
        if let (Some(cm), Some(cmap)) = (class_model, class_map) {
            write_class_map_section(&mut data, class_map_offset, cmap, cm, class_gamma);
        }
    }
    if class_model_len > 0 {
        if let Some(cm) = class_model {
            write_class_model_section(&mut data, class_model_offset, cm);
        }
    }

    // Write synonym section
    match &synonym_input {
        SynonymInput::None => {}
        SynonymInput::Compute(rings) => {
            write_synonym_section(&mut data, synonym_rings_offset, rings);
        }
        SynonymInput::Precomputed(rings) => {
            write_synonym_rings_raw(&mut data, synonym_rings_offset, rings);
        }
    }

    data
}

/// Backoff section layout:
///   [u32 num_levels][u32 reserved]
///   per level (40B):
///     [u32 num_states][u32 total_edges]
///     [u64 states_index_rel][u64 edges_rel][u64 alias_rel][u64 contexts_rel]
///   data blocks (states_index, edges, alias, contexts for each level, in order)
const BACKOFF_LEVEL_HEADER_SIZE: u64 = 40;

fn backoff_section_len(models: &[NgramModel]) -> u64 {
    if models.is_empty() {
        return 0;
    }
    let header_size = 8 + models.len() as u64 * BACKOFF_LEVEL_HEADER_SIZE;
    let mut data_size: u64 = 0;
    for m in models {
        let ns = m.state_edges.len() as u64;
        let te: u64 = m.state_edges.iter().map(|e| e.len() as u64).sum();
        let cl = (m.order - 1) as u64;
        data_size += align((ns + 1) * 8, 8);       // states_index
        data_size += align(te * 8, 8);              // edges
        data_size += align(te * 8, 8);              // alias
        data_size += align(ns * cl * 4, 8);         // contexts
    }
    header_size + data_size
}

fn write_backoff_section(data: &mut [u8], section_offset: u64, models: &[NgramModel]) {
    let base = section_offset as usize;
    let num_levels = models.len() as u32;

    // Section header
    data[base..base + 4].copy_from_slice(&num_levels.to_le_bytes());
    data[base + 4..base + 8].fill(0); // reserved

    // Compute per-level metadata
    let header_table_off = base + 8;
    let data_start = header_table_off + num_levels as usize * BACKOFF_LEVEL_HEADER_SIZE as usize;
    let mut cursor: u64 = (data_start - base) as u64; // running offset relative to section start

    let mut level_offsets: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(num_levels as usize);

    for m in models {
        let ns = m.state_edges.len() as u64;
        let te: u64 = m.state_edges.iter().map(|e| e.len() as u64).sum();
        let cl = (m.order - 1) as u64;

        let si_off = cursor;
        let si_len = (ns + 1) * 8;
        cursor = align(cursor + si_len, 8);

        let ed_off = cursor;
        let ed_len = te * 8;
        cursor = align(cursor + ed_len, 8);

        let al_off = cursor;
        let al_len = te * 8;
        cursor = align(cursor + al_len, 8);

        let cx_off = cursor;
        let cx_len = ns * cl * 4;
        cursor = align(cursor + cx_len, 8);

        level_offsets.push((si_off, ed_off, al_off, cx_off));
    }

    // Write per-level headers
    for (i, m) in models.iter().enumerate() {
        let ns = m.state_edges.len() as u32;
        let te: u32 = m.state_edges.iter().map(|e| e.len() as u32).sum();
        let hpos = header_table_off + i * BACKOFF_LEVEL_HEADER_SIZE as usize;
        let (si_off, ed_off, al_off, cx_off) = level_offsets[i];

        data[hpos..hpos + 4].copy_from_slice(&ns.to_le_bytes());
        data[hpos + 4..hpos + 8].copy_from_slice(&te.to_le_bytes());
        data[hpos + 8..hpos + 16].copy_from_slice(&si_off.to_le_bytes());
        data[hpos + 16..hpos + 24].copy_from_slice(&ed_off.to_le_bytes());
        data[hpos + 24..hpos + 32].copy_from_slice(&al_off.to_le_bytes());
        data[hpos + 32..hpos + 40].copy_from_slice(&cx_off.to_le_bytes());
    }

    // Write data blocks
    for (i, m) in models.iter().enumerate() {
        let (si_off, ed_off, al_off, cx_off) = level_offsets[i];
        let abs_si = base + si_off as usize;
        let abs_ed = base + ed_off as usize;
        let abs_al = base + al_off as usize;
        let abs_cx = base + cx_off as usize;
        let ctx_len = (m.order - 1) as usize;

        write_states_index_at(data, abs_si, &m.state_edges);
        write_edges_at(data, abs_ed, &m.state_edges);

        // Alias tables
        let mut apos = abs_al;
        for edges in &m.state_edges {
            let table = build_alias_for_edges(edges);
            for (prob, alias) in &table {
                data[apos..apos + 4].copy_from_slice(&prob.to_le_bytes());
                data[apos + 4..apos + 8].copy_from_slice(&alias.to_le_bytes());
                apos += 8;
            }
        }

        if ctx_len > 0 {
            write_contexts_at(data, abs_cx, &m.state_ids, ctx_len);
        }
    }
}

/// Parse the backoff section into per-level context maps and data offsets.
/// Returns Vec of (order, num_states, state_offset, edge_offset, alias_offset, context_map).
pub fn parse_backoff_section(
    data: &[u8],
    header: &Blob,
) -> Vec<BackoffLevelInfo> {
    if header.backoff_len < 8 || header.num_backoff_levels == 0 {
        return Vec::new();
    }

    let section_base = header.backoff_offset as usize;
    let num_levels = read_u32(data, header.backoff_offset) as usize;
    let num_levels = num_levels.min(header.num_backoff_levels as usize).min(16);
    if num_levels == 0 {
        return Vec::new();
    }

    let mut levels: Vec<BackoffLevelInfo> = Vec::with_capacity(num_levels);
    let section_end = section_base + header.backoff_len as usize;

    for i in 0..num_levels {
        let hpos = section_base + 8 + i * BACKOFF_LEVEL_HEADER_SIZE as usize;
        if hpos + BACKOFF_LEVEL_HEADER_SIZE as usize > data.len() {
            break;
        }

        let num_states = u32::from_le_bytes([data[hpos], data[hpos+1], data[hpos+2], data[hpos+3]]);
        let _total_edges = u32::from_le_bytes([data[hpos+4], data[hpos+5], data[hpos+6], data[hpos+7]]);
        let si_rel = u64::from_le_bytes(le8(data, hpos + 8));
        let ed_rel = u64::from_le_bytes(le8(data, hpos + 16));
        let al_rel = u64::from_le_bytes(le8(data, hpos + 24));
        let cx_rel = u64::from_le_bytes(le8(data, hpos + 32));

        let order = i as u8 + 1;
        let ctx_len = (order.saturating_sub(1)) as usize;

        let states_base = section_base + si_rel as usize;
        let edges_base = section_base + ed_rel as usize;
        let alias_base = section_base + al_rel as usize;
        let contexts_base = section_base + cx_rel as usize;

        // Build context map for this level
        let mut context_map: HashMap<u64, u32> = HashMap::with_capacity(num_states as usize);
        if ctx_len > 0 {
            for sid in 0..num_states {
                let ctx_off = contexts_base + sid as usize * ctx_len * 4;
                if ctx_off + ctx_len * 4 > section_end {
                    break;
                }
                let mut ctx = Vec::with_capacity(ctx_len);
                for j in 0..ctx_len {
                    ctx.push(read_u32(data, ctx_off as u64 + j as u64 * 4));
                }
                context_map.insert(pack_context(&ctx), sid);
            }
        } else {
            // Unigram: single state with empty context
            context_map.insert(pack_context(&[]), 0);
        }

        levels.push(BackoffLevelInfo {
            order,
            num_states,
            states_base: states_base as u64,
            edges_base: edges_base as u64,
            alias_base: alias_base as u64,
            context_map,
        });
    }

    levels
}

/// Pack a context into a u64 key for fast hashing.
#[inline]
pub fn pack_context(ctx: &[u32]) -> u64 {
    match ctx.len() {
        0 => 0,
        1 => ctx[0] as u64,
        2 => ctx[0] as u64 | ((ctx[1] as u64) << 32),
        _ => {
            let mut h: u64 = 0x9E3779B97F4A7C15;
            for &w in ctx {
                h = h.rotate_left(7).wrapping_add(w as u64);
            }
            h
        }
    }
}

/// Parsed backoff level info for runtime use.
#[derive(Debug, Clone)]
pub struct BackoffLevelInfo {
    pub order: u8,
    pub num_states: u32,
    pub states_base: u64,
    pub edges_base: u64,
    pub alias_base: u64,
    pub context_map: HashMap<u64, u32>,
}

// --- Synonym section helpers ---

fn synonym_section_len(rings: Option<&SynonymRings>) -> u64 {
    let rings = match rings {
        Some(r) => r,
        None => return 0,
    };
    let num_rings = rings.rings.len() as u64;
    if num_rings == 0 {
        return 0;
    }
    let total: u64 = rings.rings.iter().map(|r| r.len() as u64).sum();
    16 + (num_rings + 1) * 4 + total * 4 + total * 8
}

// --- Class section helpers ---

fn class_section_lens(class_model: Option<&ClassModel>, vocab_size: u32) -> (u64, u64) {
    let cm = match class_model {
        Some(c) => c,
        None => return (0, 0),
    };
    // class_map: [u16 num_classes][u16 class_order][u32 reserved][u16 × vocab]
    let map_len = 8 + vocab_size as u64 * 2;

    // class_model: n-gram model over classes + per-class word tables
    let num_states = cm.state_edges.len() as u64;
    let total_edges: u64 = cm.state_edges.iter().map(|e| e.len() as u64).sum();
    let ctx_len = (cm.class_order - 1) as u64;

    let states_index_len = (num_states + 1) * 8;
    let edges_len = total_edges * 8;
    let alias_len = total_edges * 8;
    let contexts_len = num_states * ctx_len * 4;

    let mut model_len = 16 // header: [u32 num_states][u32 total_edges][u32 ctx_len][u32 reserved]
        + align(states_index_len, 8)
        + align(edges_len, 8)
        + align(alias_len, 8)
        + align(contexts_len, 8);

    // Per-class word tables
    model_len += 4; // [u32 num_classes]
    for wc in &cm.within_class {
        let k = wc.edges.len() as u64;
        model_len += 4; // word_count u32
        model_len += k * 8; // edges
        model_len += k * 8; // alias
    }

    (map_len, model_len)
}

fn write_class_map_section(
    data: &mut [u8],
    offset: u64,
    class_map: &[u16],
    class_model: &ClassModel,
    class_gamma: f32,
) {
    let base = offset as usize;
    let num_classes = class_model.num_classes;
    let class_order = class_model.class_order;

    data[base..base + 2].copy_from_slice(&num_classes.to_le_bytes());
    data[base + 2] = class_order;
    data[base + 3] = 0; // pad
    data[base + 4..base + 8].copy_from_slice(&class_gamma.to_le_bytes());

    let map_base = base + 8;
    for (i, &cls) in class_map.iter().enumerate() {
        let pos = map_base + i * 2;
        data[pos..pos + 2].copy_from_slice(&cls.to_le_bytes());
    }
}

fn write_class_model_section(data: &mut [u8], offset: u64, cm: &ClassModel) {
    let base = offset as usize;
    let num_states = cm.state_edges.len() as u32;
    let total_edges: u32 = cm.state_edges.iter().map(|e| e.len() as u32).sum();
    let ctx_len = (cm.class_order - 1) as u32;

    // Section header
    data[base..base + 4].copy_from_slice(&num_states.to_le_bytes());
    data[base + 4..base + 8].copy_from_slice(&total_edges.to_le_bytes());
    data[base + 8..base + 12].copy_from_slice(&ctx_len.to_le_bytes());
    data[base + 12..base + 16].fill(0); // reserved

    let mut cursor = (base + 16) as u64;

    // States index
    let si_off = cursor;
    let si_len = (num_states as u64 + 1) * 8;
    write_states_index_class(data, si_off, &cm.state_edges);
    cursor = align(cursor + si_len, 8);

    // Edges
    let ed_off = cursor;
    let ed_len = total_edges as u64 * 8;
    write_edges_class(data, ed_off, &cm.state_edges);
    cursor = align(cursor + ed_len, 8);

    // Alias
    let al_off = cursor;
    let al_len = total_edges as u64 * 8;
    write_alias_class(data, al_off, &cm.state_edges);
    cursor = align(cursor + al_len, 8);

    // Contexts
    let cx_off = cursor;
    if ctx_len > 0 {
        write_contexts_class(data, cx_off, &cm.state_ids, ctx_len as usize);
    }
    cursor = align(cursor + num_states as u64 * ctx_len as u64 * 4, 8);

    // Per-class word tables
    let num_classes = cm.num_classes as u32;
    let tables_off = cursor as usize;
    data[tables_off..tables_off + 4].copy_from_slice(&num_classes.to_le_bytes());
    let mut tpos = tables_off + 4;

    for wc in &cm.within_class {
        let k = wc.edges.len() as u32;
        data[tpos..tpos + 4].copy_from_slice(&k.to_le_bytes());
        tpos += 4;

        // Edges
        for edge in &wc.edges {
            data[tpos..tpos + 4].copy_from_slice(&edge.next.to_le_bytes());
            data[tpos + 4..tpos + 8].copy_from_slice(&edge.weight.to_le_bytes());
            tpos += 8;
        }

        // Alias
        for (prob, alias) in &wc.alias {
            data[tpos..tpos + 4].copy_from_slice(&prob.to_le_bytes());
            data[tpos + 4..tpos + 8].copy_from_slice(&alias.to_le_bytes());
            tpos += 8;
        }
    }
}

fn write_states_index_class(data: &mut [u8], offset: u64, state_edges: &[Vec<crate::build::class::ClassEdge>]) {
    let pos = offset as usize;
    let mut accum: u32 = 0;
    for (i, edges) in state_edges.iter().enumerate() {
        let p = pos + i * 8;
        data[p..p + 4].copy_from_slice(&accum.to_le_bytes());
        data[p + 4..p + 8].copy_from_slice(&(edges.len() as u32).to_le_bytes());
        accum += edges.len() as u32;
    }
    // Sentinel
    let p = pos + state_edges.len() * 8;
    data[p..p + 4].copy_from_slice(&accum.to_le_bytes());
    data[p + 4..p + 8].fill(0);
}

fn write_edges_class(data: &mut [u8], offset: u64, state_edges: &[Vec<crate::build::class::ClassEdge>]) {
    let mut epos = offset as usize;
    for edges in state_edges {
        for edge in edges {
            data[epos..epos + 4].copy_from_slice(&(edge.next_class as u32).to_le_bytes());
            data[epos + 4..epos + 8].copy_from_slice(&edge.weight.to_le_bytes());
            epos += 8;
        }
    }
}

fn write_alias_class(data: &mut [u8], offset: u64, state_edges: &[Vec<crate::build::class::ClassEdge>]) {
    let mut apos = offset as usize;
    for edges in state_edges {
        // Build temp edges for alias computation
        let temp: Vec<crate::build::ngram::Edge> = edges
            .iter()
            .map(|e| crate::build::ngram::Edge {
                next: e.next_class as u32,
                weight: e.weight,
            })
            .collect();
        let table = build_alias_for_edges(&temp);
        for (prob, alias) in &table {
            data[apos..apos + 4].copy_from_slice(&prob.to_le_bytes());
            data[apos + 4..apos + 8].copy_from_slice(&alias.to_le_bytes());
            apos += 8;
        }
    }
}

fn write_contexts_class(
    data: &mut [u8],
    offset: u64,
    state_ids: &HashMap<Vec<u16>, u32>,
    ctx_len: usize,
) {
    let mut contexts: Vec<(&Vec<u16>, u32)> = state_ids.iter().map(|(ctx, sid)| (ctx, *sid)).collect();
    contexts.sort_by_key(|(_, sid)| *sid);
    let mut cpos = offset as usize;
    for (ctx, _) in contexts {
        for tid in ctx.iter().take(ctx_len) {
            data[cpos..cpos + 4].copy_from_slice(&(*tid as u32).to_le_bytes());
            cpos += 4;
        }
    }
}

/// Parsed class model info for runtime use.
#[derive(Debug, Clone)]
pub struct ClassModelInfo {
    pub num_classes: u16,
    pub class_order: u8,
    pub class_gamma: f32,
    pub class_map: Vec<u16>,
    /// Class n-gram: states_index base, edges base, alias base, context_map
    pub class_states_base: u64,
    pub class_edges_base: u64,
    pub class_alias_base: u64,
    pub class_context_map: HashMap<u64, u32>,
    /// Per-class word tables: (edges_base, alias_base, word_count)
    pub within_class: Vec<(u64, u64, u32)>,
}

/// Parse class sections from the blob.
pub fn parse_class_sections(data: &[u8], header: &Blob) -> ClassModelInfo {
    let empty = ClassModelInfo {
        num_classes: 0,
        class_order: 0,
        class_gamma: 0.0,
        class_map: Vec::new(),
        class_states_base: 0,
        class_edges_base: 0,
        class_alias_base: 0,
        class_context_map: HashMap::new(),
        within_class: Vec::new(),
    };

    if header.class_map_len < 8 || header.class_model_len < 16 {
        return empty;
    }

    let data_len = data.len() as u64;
    if header.class_map_offset.checked_add(header.class_map_len).map_or(true, |e| e > data_len)
        || header.class_model_offset.checked_add(header.class_model_len).map_or(true, |e| e > data_len)
    {
        return empty;
    }

    // Parse class_map
    let map_base = header.class_map_offset as usize;
    let num_classes = u16::from_le_bytes([data[map_base], data[map_base + 1]]);
    let class_order = data[map_base + 2];
    let class_gamma = f32::from_le_bytes([data[map_base+4], data[map_base+5], data[map_base+6], data[map_base+7]]);
    let vocab_size = header.vocab_size as usize;
    let map_data_len = 8u64.saturating_add((vocab_size as u64).saturating_mul(2));
    if map_data_len > header.class_map_len {
        return empty;
    }

    let mut class_map = vec![0u16; vocab_size];
    let entries_base = map_base + 8;
    for (i, entry) in class_map.iter_mut().enumerate().take(vocab_size) {
        let pos = entries_base + i * 2;
        *entry = u16::from_le_bytes([data[pos], data[pos + 1]]);
    }

    // Parse class_model
    let model_base = header.class_model_offset as usize;
    let model_end = header.class_model_offset + header.class_model_len;
    let num_states = u32::from_le_bytes([data[model_base], data[model_base+1], data[model_base+2], data[model_base+3]]);
    let total_edges = u32::from_le_bytes([data[model_base+4], data[model_base+5], data[model_base+6], data[model_base+7]]);
    let ctx_len = u32::from_le_bytes([data[model_base+8], data[model_base+9], data[model_base+10], data[model_base+11]]);

    let mut cursor = (model_base + 16) as u64;

    // States index
    let si_off = cursor;
    let si_len = (num_states as u64 + 1).saturating_mul(8);
    cursor = align(cursor.saturating_add(si_len), 8);
    if cursor > model_end {
        return empty;
    }

    // Edges
    let ed_off = cursor;
    let ed_len = (total_edges as u64).saturating_mul(8);
    cursor = align(cursor.saturating_add(ed_len), 8);
    if cursor > model_end {
        return empty;
    }

    // Alias
    let al_off = cursor;
    let al_len = (total_edges as u64).saturating_mul(8);
    cursor = align(cursor.saturating_add(al_len), 8);
    if cursor > model_end {
        return empty;
    }

    // Contexts. Build context_map
    let cx_off = cursor;
    let cx_len = (num_states as u64)
        .saturating_mul(ctx_len as u64)
        .saturating_mul(4);
    cursor = align(cursor.saturating_add(cx_len), 8);
    if cursor > model_end {
        return empty;
    }
    let mut class_context_map: HashMap<u64, u32> = HashMap::with_capacity(num_states as usize);
    if ctx_len > 0 {
        for sid in 0..num_states {
            let ctx_pos = cx_off + sid as u64 * ctx_len as u64 * 4;
            let mut ctx: Vec<u16> = Vec::with_capacity(ctx_len as usize);
            for j in 0..ctx_len {
                let v = read_u32(data, ctx_pos + j as u64 * 4);
                ctx.push(v as u16);
            }
            // Pack class context: use low 16 bits per class id
            let key = pack_class_context(&ctx);
            class_context_map.insert(key, sid);
        }
    } else {
        class_context_map.insert(0, 0);
    }

    // Per-class word tables
    if cursor.saturating_add(4) > model_end {
        return empty;
    }
    let tables_off = cursor as usize;
    let parsed_num_classes = u32::from_le_bytes([
        data[tables_off], data[tables_off+1], data[tables_off+2], data[tables_off+3],
    ]) as usize;
    let num_classes = parsed_num_classes.min(num_classes as usize);

    let mut tpos = (tables_off as u64) + 4;
    let mut within_class: Vec<(u64, u64, u32)> = Vec::with_capacity(num_classes);

    for _ in 0..num_classes {
        if tpos.saturating_add(4) > model_end {
            return empty;
        }
        let word_count = read_u32(data, tpos);
        tpos += 4;

        let edges_base = tpos;
        let edge_bytes = (word_count as u64).saturating_mul(8);
        let alias_base = edges_base.saturating_add(edge_bytes);
        let alias_bytes = (word_count as u64).saturating_mul(8);
        tpos = alias_base.saturating_add(alias_bytes);
        if tpos > model_end {
            return empty;
        }

        within_class.push((edges_base, alias_base, word_count));
    }

    ClassModelInfo {
        num_classes: num_classes as u16,
        class_order,
        class_gamma,
        class_map,
        class_states_base: si_off,
        class_edges_base: ed_off,
        class_alias_base: al_off,
        class_context_map,
        within_class,
    }
}

/// Pack a class context (Vec<u16>) into a u64 key.
#[inline]
pub fn pack_class_context(ctx: &[u16]) -> u64 {
    match ctx.len() {
        0 => 0,
        1 => ctx[0] as u64,
        2 => (ctx[0] as u64) | ((ctx[1] as u64) << 16),
        3 => (ctx[0] as u64) | ((ctx[1] as u64) << 16) | ((ctx[2] as u64) << 32),
        _ => {
            let mut h: u64 = 0x9E3779B97F4A7C15;
            for &w in ctx {
                h = h.rotate_left(7).wrapping_add(w as u64);
            }
            h
        }
    }
}

// --- Synonym section parse ---

#[derive(Debug, Clone)]
pub struct SynonymSectionInfo {
    pub swap_prob: f32,
    pub num_rings: u32,
    pub ring_offsets_base: u64,
    pub synonym_ids_base: u64,
    pub alias_base: u64,
}

pub fn parse_synonym_section(data: &[u8], header: &Blob) -> Option<SynonymSectionInfo> {
    if header.flags & FLAG_SYNONYM_RINGS == 0 {
        return None;
    }
    let section = header.synonym_rings_offset as usize;
    let section_len = header.synonym_rings_len as usize;
    if section_len < 16 || section + section_len > data.len() {
        return None;
    }
    let swap_prob = read_f32(data, header.synonym_rings_offset);
    let num_rings = read_u32(data, header.synonym_rings_offset + 4);
    if num_rings == 0 || num_rings as u64 > header.vocab_size as u64 {
        return None;
    }
    let ring_offsets_base = section as u64 + 16;
    let ring_table = (num_rings as u64 + 1) * 4;
    if 16 + ring_table > section_len as u64 {
        return None;
    }
    let total = read_u32(data, ring_offsets_base + num_rings as u64 * 4) as u64;
    let ids_base = ring_offsets_base + ring_table;
    let alias_base = ids_base + total * 4;
    if 16 + ring_table + total * 4 + total * 8 > section_len as u64 {
        return None;
    }
    Some(SynonymSectionInfo {
        swap_prob,
        num_rings,
        ring_offsets_base,
        synonym_ids_base: ids_base,
        alias_base,
    })
}

/// Write synonym rings section.
fn write_synonym_section(data: &mut [u8], offset: u64, rings: &SynonymRings) {
    let base = offset as usize;
    let num_rings = rings.rings.len() as u32;

    data[base..base + 4].copy_from_slice(&rings.swap_prob.to_le_bytes());
    data[base + 4..base + 8].copy_from_slice(&num_rings.to_le_bytes());
    data[base + 8..base + 16].fill(0);

    let roff_base = base + 16;
    let mut accum: u32 = 0;
    for (i, ring) in rings.rings.iter().enumerate() {
        let pos = roff_base + i * 4;
        data[pos..pos + 4].copy_from_slice(&accum.to_le_bytes());
        accum += ring.len() as u32;
    }
    let sent = roff_base + num_rings as usize * 4;
    data[sent..sent + 4].copy_from_slice(&accum.to_le_bytes());

    let ids_base = roff_base + (num_rings as usize + 1) * 4;
    let mut ipos = ids_base;
    for ring in &rings.rings {
        for slot in ring {
            data[ipos..ipos + 4].copy_from_slice(&slot.id.to_le_bytes());
            ipos += 4;
        }
    }

    let mut apos = ids_base + accum as usize * 4;
    for ring in &rings.rings {
        let temp: Vec<Edge> = ring
            .iter()
            .map(|s| Edge {
                next: s.id,
                weight: s.weight,
            })
            .collect();
        let table = build_alias_for_edges(&temp);
        for (prob, alias) in &table {
            data[apos..apos + 4].copy_from_slice(&prob.to_le_bytes());
            data[apos + 4..apos + 8].copy_from_slice(&alias.to_le_bytes());
            apos += 8;
        }
    }
}

/// Copy pre-computed synonym rings directly into the blob (FAISS fast path).
fn write_synonym_rings_raw(data: &mut [u8], offset: u64, rings: &SerializedRings) {
    let base = offset as usize;
    let bytes = rings.as_bytes();
    data[base..base + bytes.len()].copy_from_slice(bytes);
}

// --- Section write helpers ---

fn write_states_index(data: &mut [u8], offset: u64, state_edges: &[Vec<crate::build::ngram::Edge>]) {
    write_states_index_at(data, offset as usize, state_edges);
}

fn write_states_index_at(data: &mut [u8], pos: usize, state_edges: &[Vec<crate::build::ngram::Edge>]) {
    let mut edge_offset_accum: u32 = 0;
    for (i, edges) in state_edges.iter().enumerate() {
        let p = pos + i * 8;
        data[p..p + 4].copy_from_slice(&edge_offset_accum.to_le_bytes());
        data[p + 4..p + 8].copy_from_slice(&(edges.len() as u32).to_le_bytes());
        edge_offset_accum += edges.len() as u32;
    }
    // Sentinel
    let p = pos + state_edges.len() * 8;
    data[p..p + 4].copy_from_slice(&edge_offset_accum.to_le_bytes());
    data[p + 4..p + 8].fill(0);
}

fn write_edges(data: &mut [u8], offset: u64, state_edges: &[Vec<crate::build::ngram::Edge>]) {
    write_edges_at(data, offset as usize, state_edges);
}

fn write_edges_at(data: &mut [u8], pos: usize, state_edges: &[Vec<crate::build::ngram::Edge>]) {
    let mut epos = pos;
    for edges in state_edges {
        for edge in edges {
            data[epos..epos + 4].copy_from_slice(&edge.next.to_le_bytes());
            data[epos + 4..epos + 8].copy_from_slice(&edge.weight.to_le_bytes());
            epos += 8;
        }
    }
}

fn write_contexts(
    data: &mut [u8],
    offset: u64,
    state_ids: &HashMap<Vec<u32>, u32>,
    ctx_len: usize,
) {
    write_contexts_at(data, offset as usize, state_ids, ctx_len);
}

fn write_contexts_at(
    data: &mut [u8],
    pos: usize,
    state_ids: &HashMap<Vec<u32>, u32>,
    ctx_len: usize,
) {
    let mut contexts: Vec<(&Vec<u32>, u32)> = state_ids.iter().map(|(ctx, sid)| (ctx, *sid)).collect();
    contexts.sort_by_key(|(_, sid)| *sid);
    let mut cpos = pos;
    for (ctx, _) in contexts {
        for tid in ctx.iter().take(ctx_len) {
            data[cpos..cpos + 4].copy_from_slice(&tid.to_le_bytes());
            cpos += 4;
        }
    }
}

// --- helpers ---

fn align(offset: u64, alignment: u64) -> u64 {
    (offset + alignment - 1) & !(alignment - 1)
}

fn anchor_section_len(sequences: &[Vec<u32>]) -> u64 {
    if sequences.is_empty() {
        return 0;
    }
    let count = sequences.len() as u32;
    8 + (count as u64 + 1) * 4 + sequences.iter().map(|s| s.len() as u64 * 4).sum::<u64>()
}

fn write_sequence_section(
    data: &mut [u8],
    offset: u64,
    sequences: &[Vec<u32>],
    interval: u32,
) {
    if sequences.is_empty() {
        return;
    }
    let count = sequences.len() as u32;
    let base = offset as usize;
    data[base..base + 4].copy_from_slice(&count.to_le_bytes());
    data[base + 4..base + 8].copy_from_slice(&interval.to_le_bytes());
    let mut accum: u32 = 0;
    for (i, seq) in sequences.iter().enumerate() {
        let pos = base + 8 + i * 4;
        data[pos..pos + 4].copy_from_slice(&accum.to_le_bytes());
        accum += seq.len() as u32;
    }
    let sent_pos = base + 8 + count as usize * 4;
    data[sent_pos..sent_pos + 4].copy_from_slice(&accum.to_le_bytes());
    let ids_base = base + 8 + (count as usize + 1) * 4;
    let mut ipos = ids_base;
    for seq in sequences {
        for &id in seq {
            data[ipos..ipos + 4].copy_from_slice(&id.to_le_bytes());
            ipos += 4;
        }
    }
}

/// Build a context→state_id lookup map from the blob's contexts section.
pub fn build_context_map(data: &[u8], header: &Blob) -> HashMap<Vec<u32>, u32> {
    let ctx_len = (header.ngram_order - 1) as usize;
    let mut map = HashMap::with_capacity(header.num_states as usize);
    for i in 0..header.num_states {
        let base = header.contexts_offset + i as u64 * ctx_len as u64 * 4;
        let mut ctx = Vec::with_capacity(ctx_len);
        for j in 0..ctx_len {
            ctx.push(read_u32(data, base + j as u64 * 4));
        }
        map.insert(ctx, i);
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::{alias::build_alias_tables, ingest, ngram::NgramModel};

    #[test]
    fn round_trip_header() {
        let blob = Blob {
            ngram_order: 2,
            num_states: 1000,
            vocab_size: 5000,
            total_edges: 20000,
            string_table_offset: 200,
            string_table_len: 100000,
            states_index_offset: 100200,
            states_index_len: 8000,
            edges_offset: 108200,
            edges_len: 160000,
            alias_offset: 268200,
            alias_len: 160000,
            contexts_offset: 428200,
            contexts_len: 4000,
            unigram_offset: 0,
            unigram_len: 0,
            anchors_offset: 0,
            anchors_len: 0,
            hallucinations_offset: 0,
            hallucinations_len: 0,
            backoff_offset: 0,
            backoff_len: 0,
            class_map_offset: 0,
            class_map_len: 0,
            class_model_offset: 0,
            class_model_len: 0,
            num_backoff_levels: 0,
            flags: 0,
            synonym_rings_offset: 0,
            synonym_rings_len: 0,
        };
        let mut buf = [0u8; HEADER_SIZE];
        blob.write_header(&mut buf);
        let parsed = Blob::parse_header(&buf).unwrap();
        assert_eq!(parsed.ngram_order, blob.ngram_order);
        assert_eq!(parsed.num_states, blob.num_states);
        assert_eq!(parsed.vocab_size, blob.vocab_size);
        assert_eq!(parsed.string_table_offset, blob.string_table_offset);
        assert_eq!(parsed.backoff_offset, blob.backoff_offset);
        assert_eq!(parsed.num_backoff_levels, 0);
        assert_eq!(parsed.synonym_rings_offset, 0);
        assert_eq!(parsed.synonym_rings_len, 0);
    }

    #[test]
    fn bad_magic() {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0] = b'X';
        assert!(Blob::parse_header(&buf).is_err());
    }

    #[test]
    fn bad_version() {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..5].copy_from_slice(MAGIC);
        assert!(Blob::parse_header(&buf).is_err());
    }

    #[test]
    fn too_small() {
        assert!(Blob::parse_header(&[0u8; 10]).is_err());
    }

    #[test]
    fn build_and_round_trip() {
        let docs = vec![
            ingest::tokenize("the cat sat on the mat"),
            ingest::tokenize("the dog sat on the log"),
        ];
        let models = NgramModel::build_multilevel(&docs, 2, 1.0).unwrap();
        let top = &models[models.len() - 1];
        let aliases = build_alias_tables(top);
        let spice = crate::spice::SpiceTables::default();
        let blob_data = build_blob(&models, &aliases, &spice, None, None, 0.0, SynonymInput::None);
        let header = Blob::parse_header(&blob_data).unwrap();
        assert_eq!(header.ngram_order, 2);
        assert_eq!(header.vocab_size as usize, top.vocab.len());
        assert_eq!(header.num_states as usize, top.num_states());
        assert_eq!(header.num_backoff_levels, 1); // unigram level
        // Build context map for top model
        let ctx_map = build_context_map(&blob_data, &header);
        assert_eq!(ctx_map.len(), top.num_states());
    }

    #[test]
    fn backoff_section_round_trip() {
        let docs = vec![
            ingest::tokenize("the cat sat on the mat"),
            ingest::tokenize("the dog sat on the log"),
            ingest::tokenize("the cat saw the dog"),
        ];
        let models = NgramModel::build_multilevel(&docs, 3, 1.0).unwrap();
        let top = &models[models.len() - 1];
        let aliases = build_alias_tables(top);
        let spice = crate::spice::SpiceTables::default();
        let blob_data = build_blob(&models, &aliases, &spice, None, None, 0.0, SynonymInput::None);

        let header = Blob::parse_header(&blob_data).unwrap();
        assert_eq!(header.num_backoff_levels, 2); // unigram + bigram
        assert!(header.backoff_len > 0);

        let backoff = parse_backoff_section(&blob_data, &header);
        assert_eq!(backoff.len(), 2);
        assert_eq!(backoff[0].order, 1);
        assert_eq!(backoff[1].order, 2);
        // Unigram has empty context map with single sentinel key
        assert!(backoff[0].context_map.contains_key(&0));
    }

    #[test]
    fn no_backoff_for_order2_with_no_backoff_models() {
        let docs = vec![ingest::tokenize("hello world")];
        let models = NgramModel::build_multilevel(&docs, 2, 1.0).unwrap();
        assert_eq!(models.len(), 2);
        let top = &models[models.len() - 1];
        let aliases = build_alias_tables(top);
        let spice = crate::spice::SpiceTables::default();
        let blob_data = build_blob(&models, &aliases, &spice, None, None, 0.0, SynonymInput::None);
        let header = Blob::parse_header(&blob_data).unwrap();
        assert_eq!(header.num_backoff_levels, 1);
        assert!(header.backoff_len > 0);
    }

    #[test]
    fn synonym_section_round_trip() {
        use crate::build::synonym::{SynonymSlot, SynonymRings};
        let docs = vec![ingest::tokenize("hello world")];
        let models = NgramModel::build_multilevel(&docs, 2, 1.0).unwrap();
        let top = &models[models.len() - 1];
        let aliases = build_alias_tables(top);
        let spice = crate::spice::SpiceTables::default();

        // Build synonym rings with one non-empty ring
        let _rings = SynonymRings {
            swap_prob: 0.3,
            rings: vec![
                vec![],
                vec![SynonymSlot { id: 0, weight: 1.0 }],
                vec![],
                // ...rest of vocab gets empty rings
            ],
        };
        // Pad rings vec to match vocab size
        let mut padded_rings = Vec::new();
        for _ in 0..top.vocab.len() {
            padded_rings.push(vec![]);
        }
        // word 0 = hello, word 1 = world (with synonym pointing to hello)
        padded_rings[1] = vec![SynonymSlot { id: 0, weight: 0.8 }];

        let full_rings = SynonymRings {
            swap_prob: 0.3,
            rings: padded_rings,
        };

        let blob_data = build_blob(&models, &aliases, &spice, None, None, 0.0, SynonymInput::Compute(&full_rings));
        let header = Blob::parse_header(&blob_data).unwrap();
        assert!(header.flags & FLAG_SYNONYM_RINGS != 0);
        assert!(header.synonym_rings_len > 0);

        let info = parse_synonym_section(&blob_data, &header).unwrap();
        assert_eq!(info.num_rings, top.vocab.len() as u32);
        assert!((info.swap_prob - 0.3).abs() < 0.001);
        // First ring (hello) should be empty, second should have 1 synonym
        let r0_start = read_u32(&blob_data, info.ring_offsets_base);
        let r0_end = read_u32(&blob_data, info.ring_offsets_base + 4);
        assert_eq!(r0_end - r0_start, 0);
        let r1_end = read_u32(&blob_data, info.ring_offsets_base + 8);
        assert_eq!(r1_end - r0_end, 1);
    }
}
