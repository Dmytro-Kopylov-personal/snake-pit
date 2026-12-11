use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use snakepit_core::{
    blob::{build_blob, SynonymInput},
    build::{
        alias::build_alias_tables,
        ngram::NgramModel,
    },
    gen::{Model, Session},
};

#[derive(Parser)]
#[command(name = "snakepit", about = "Snake Pit adversarial text synthesis engine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Build a model blob from a corpus directory.
    Build {
        /// Directory containing .txt corpus files (repeatable).
        #[arg(long, required = true)]
        corpus: Vec<String>,
        /// Output blob path.
        #[arg(long, default_value = "model.snkpt")]
        out: String,
        /// N-gram order (2, 3, or 4).
        #[arg(long, default_value = "2")]
        order: u8,
        /// Temperature for probability sharpening (<1.0 = sharper, >1.0 = flatter).
        #[arg(long, default_value = "1.0")]
        temperature: f32,
        /// Unigram blend weight (0.0 = disabled, 0.2 = 20% unigram tokens).
        #[arg(long, default_value = "0.0")]
        lambda: f32,
        /// Number of top-frequency words in the unigram alias table.
        #[arg(long, default_value = "512")]
        top_k: u32,
        /// Number of anchor sentences for paragraph sandwich (0 = disabled).
        #[arg(long, default_value = "0")]
        anchors: u32,
        /// Tokens between anchor injections.
        #[arg(long, default_value = "48")]
        anchor_interval: u32,
        /// Path to claims file for hallucination engine.
        #[arg(long, default_value = "")]
        hallucinations: String,
        /// Tokens between hallucination injections.
        #[arg(long, default_value = "600")]
        hall_interval: u32,
        /// Number of classes for class-based smoothing (0 = disabled).
        #[arg(long, default_value = "0")]
        classes: u16,
        /// Class mixture weight (0.0 = disabled, 0.2 = 20% class path tokens).
        #[arg(long, default_value = "0.0")]
        class_gamma: f32,
        /// Path to vocabulary embeddings file for synonym rings.
        #[arg(long, default_value = "")]
        synonym_embeddings: String,
        /// Max synonyms per word in each ring.
        #[arg(long, default_value = "5")]
        synonym_top_k: u32,
        /// Minimum cosine similarity for synonym inclusion (0.0-1.0).
        #[arg(long, default_value = "0.7")]
        synonym_threshold: f32,
        /// Probability of swapping a word for a synonym at generation time (0.0-1.0).
        #[arg(long, default_value = "0.15")]
        synonym_swap_prob: f32,
        /// Path to pre-computed synonym rings file (FAISS fast path).
        #[arg(long, default_value = "")]
        synonym_rings: String,
    },
    /// Generate text from a model blob.
    Generate {
        /// Path to the model blob.
        #[arg(long)]
        model: String,
        /// PRNG seed for deterministic generation.
        #[arg(long, default_value = "0")]
        seed: u64,
        /// Number of tokens to generate.
        #[arg(long, default_value = "200")]
        budget: u32,
        /// Cache LM blend weight (0.0 = disabled, 0.15 = 15% cache tokens).
        #[arg(long, default_value = "0.0")]
        cache_lambda: f32,
        /// Cache ring buffer size in tokens.
        #[arg(long, default_value = "200")]
        cache_size: u32,
    },
    /// Benchmark generation performance.
    Bench {
        /// Path to the model blob.
        #[arg(long)]
        model: String,
        /// Number of timed iterations.
        #[arg(long, default_value = "10")]
        iterations: u32,
        /// Tokens per iteration.
        #[arg(long, default_value = "1000")]
        budget: u32,
        /// Cache LM blend weight (0.0 = disabled).
        #[arg(long, default_value = "0.0")]
        cache_lambda: f32,
        /// Cache ring buffer size in tokens.
        #[arg(long, default_value = "200")]
        cache_size: u32,
    },
    /// Inspect a model blob (print metadata).
    Inspect {
        /// Path to the model blob.
        #[arg(long)]
        model: String,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Build { corpus, out, order, temperature, lambda, top_k, anchors, anchor_interval, hallucinations, hall_interval, classes, class_gamma, synonym_embeddings, synonym_top_k, synonym_threshold, synonym_swap_prob, synonym_rings } => cmd_build(&corpus, &out, order, temperature, lambda, top_k, anchors, anchor_interval, &hallucinations, hall_interval, classes, class_gamma, &synonym_embeddings, synonym_top_k, synonym_threshold, synonym_swap_prob, &synonym_rings),
        Command::Generate { model, seed, budget, cache_lambda, cache_size } => cmd_generate(&model, seed, budget, cache_lambda, cache_size),
        Command::Bench { model, iterations, budget, cache_lambda, cache_size } => cmd_bench(&model, iterations, budget, cache_lambda, cache_size),
        Command::Inspect { model } => cmd_inspect(&model),
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_build(
    corpus: &[String],
    out: &str,
    order: u8,
    temperature: f32,
    lambda: f32,
    top_k: u32,
    anchors: u32,
    anchor_interval: u32,
    hallucinations: &str,
    hall_interval: u32,
    classes: u16,
    class_gamma: f32,
    synonym_embeddings: &str,
    synonym_top_k: u32,
    synonym_threshold: f32,
    synonym_swap_prob: f32,
    synonym_rings_path: &str,
) -> Result<()> {
    println!("Ingesting corpus from {:?}...", corpus);
    let t0 = Instant::now();
    let docs = snakepit_core::build::ingest::ingest_dirs(corpus).context("failed to ingest corpus")?;
    println!(
        "  {} documents, {} total tokens",
        docs.len(),
        docs.iter().map(|d| d.tokens.len()).sum::<usize>()
    );

    if !(2..=4).contains(&order) {
        anyhow::bail!("order must be in [2, 4], got {}", order);
    }
    println!("Building order-{} n-gram model with backoff (T={:.2})...", order, temperature);
    let models = NgramModel::build_multilevel(&docs, order, temperature).context("failed to build n-gram model")?;
    let model = models.last().context("no models built")?;
    println!("  vocabulary: {} tokens", model.vocab.len());
    println!("  states: {}", model.num_states());
    println!("  edges: {}", model.total_edges());
    println!("  backoff levels: {}", models.len() - 1);

    if !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) {
        anyhow::bail!("lambda must be in [0.0, 1.0], got {}", lambda);
    }
    if !class_gamma.is_finite() || !(0.0..=1.0).contains(&class_gamma) {
        anyhow::bail!("class-gamma must be in [0.0, 1.0], got {}", class_gamma);
    }
    if lambda + class_gamma > 1.0 {
        anyhow::bail!(
            "lambda ({}) + class-gamma ({}) must be <= 1.0",
            lambda,
            class_gamma
        );
    }

    let use_synonyms_emb = !synonym_embeddings.is_empty();
    let use_synonyms_rings = !synonym_rings_path.is_empty();

    if use_synonyms_emb && use_synonyms_rings {
        anyhow::bail!("--synonym-embeddings and --synonym-rings are mutually exclusive");
    }

    if use_synonyms_emb {
        if synonym_top_k == 0 {
            anyhow::bail!("synonym-top-k must be > 0");
        }
        if !synonym_threshold.is_finite() || !(0.0..=1.0).contains(&synonym_threshold) {
            anyhow::bail!("synonym-threshold must be in [0.0, 1.0], got {}", synonym_threshold);
        }
        if !synonym_swap_prob.is_finite() || !(0.0..=1.0).contains(&synonym_swap_prob) {
            anyhow::bail!("synonym-swap-prob must be in [0.0, 1.0], got {}", synonym_swap_prob);
        }
    }

    // Build class model if enabled
    let (class_model, class_map) = if classes > 0 && class_gamma > 0.0 {
        println!(
            "Building class model ({} classes, gamma={:.2})...",
            classes, class_gamma
        );
        let class_map = snakepit_core::build::class::assign_classes(
            model.vocab.len() as u32,
            classes,
        );
        let token_to_id: std::collections::HashMap<String, u32> = model
            .vocab
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let cm = snakepit_core::build::class::build_class_model(
            &docs,
            &model.vocab,
            &token_to_id,
            &class_map,
            classes,
            2, // class bigram
            1.0 / temperature,
            &model.vocab_counts,
        );
        println!(
            "  class states: {}, class edges: {}",
            cm.state_edges.len(),
            cm.state_edges.iter().map(|e| e.len()).sum::<usize>()
        );
        (Some(cm), Some(class_map))
    } else {
        (None, None)
    };

    // Build or load synonym rings
    let precomputed_rings;
    let computed_rings;
    let synonym_input = if use_synonyms_rings {
        println!("Loading pre-computed synonym rings from {}...", synonym_rings_path);
        precomputed_rings = snakepit_core::build::synonym::read_rings_file(synonym_rings_path)
            .context("failed to read synonym rings")?;
        if precomputed_rings.num_rings as usize != model.vocab.len() {
            anyhow::bail!(
                "synonym rings count ({}) does not match corpus vocabulary size ({}); rebuild rings against the same corpus",
                precomputed_rings.num_rings,
                model.vocab.len()
            );
        }
        println!(
            "  swap_prob={:.2}, num_rings={}, section {} bytes",
            precomputed_rings.swap_prob,
            precomputed_rings.num_rings,
            precomputed_rings.section_len()
        );
        SynonymInput::Precomputed(&precomputed_rings)
    } else if use_synonyms_emb {
        println!(
            "Loading synonym embeddings from {}...",
            synonym_embeddings
        );
        let emb = snakepit_core::build::synonym::read_embeddings(synonym_embeddings)
            .context("failed to read synonym embeddings")?;
        println!(
            "  {} words, dim={}",
            emb.words.len(),
            emb.dim
        );
        println!(
            "Building synonym rings (top_k={}, threshold={:.2}, swap_prob={:.2})...",
            synonym_top_k, synonym_threshold, synonym_swap_prob
        );
        computed_rings = snakepit_core::build::synonym::build_synonym_rings(
            &model.vocab,
            &emb,
            synonym_top_k,
            synonym_threshold,
            synonym_swap_prob,
        );
        let non_empty = computed_rings.rings.iter().filter(|r| !r.is_empty()).count();
        let total_syns: usize = computed_rings.rings.iter().map(|r| r.len()).sum();
        println!(
            "  {} non-empty rings, {} total synonym entries, avg {:.1}/ring",
            non_empty,
            total_syns,
            if non_empty > 0 { total_syns as f32 / non_empty as f32 } else { 0.0 }
        );
        SynonymInput::Compute(&computed_rings)
    } else {
        SynonymInput::None
    };

    println!("Computing alias tables...");
    let alias_tables = build_alias_tables(model);

    println!(
        "Building spice tables (lambda={:.2}, top_k={}, anchors={}/{}, halls={}/{})...",
        lambda, top_k, anchors, anchor_interval,
        if hallucinations.is_empty() { "none" } else { hallucinations }, hall_interval,
    );
    let spice = snakepit_core::spice::build_spice_tables(
        model,
        lambda,
        top_k,
        &model.vocab,
        &model.vocab_counts,
        &docs,
        anchors,
        anchor_interval,
        hallucinations,
        hall_interval,
    );

    println!(
        "  spice: anchors={}, hallucinations={}",
        spice.anchors.len(),
        spice.hallucinations.len()
    );

    println!("Serializing blob...");
    let blob_data = build_blob(&models, &alias_tables, &spice, class_model.as_ref(), class_map.as_deref(), class_gamma, synonym_input);
    std::fs::write(out, &blob_data).context("failed to write blob")?;
    let elapsed = t0.elapsed();

    println!(
        "Wrote {} ({} bytes) in {:.2}s",
        out,
        blob_data.len(),
        elapsed.as_secs_f64()
    );
    Ok(())
}

fn cmd_generate(model_path: &str, seed: u64, budget: u32, cache_lambda: f32, cache_size: u32) -> Result<()> {
    let mut model = Model::load_file(model_path).context("failed to load model")?;
    model.set_cache_params(cache_lambda, cache_size);
    let order = model.header().ngram_order;
    let mut session = Session::new(seed, budget, order, cache_size);
    let mut out = Vec::new();
    let emitted = model.generate(&mut session, &mut out);
    let text = String::from_utf8_lossy(&out);
    println!("{}", text);
    if emitted < budget {
        eprintln!("\n[generated {} of {} requested tokens]", emitted, budget);
    }
    if session.backoff_hits > 0 || session.starter_restarts > 0 {
        eprintln!(
            "[backoff hits: {}, starter restarts: {}]",
            session.backoff_hits, session.starter_restarts
        );
    }
    if session.synonym_swaps > 0 {
        eprintln!("[synonym swaps: {}]", session.synonym_swaps);
    }
    if session.cache_hits > 0 {
        eprintln!("[cache hits: {}]", session.cache_hits);
    }
    Ok(())
}

fn cmd_bench(model_path: &str, iterations: u32, budget: u32, cache_lambda: f32, cache_size: u32) -> Result<()> {
    let t_load = Instant::now();
    let mut model = Model::load_file(model_path).context("failed to load model")?;
    model.set_cache_params(cache_lambda, cache_size);
    let load_time = t_load.elapsed();
    let order = model.header().ngram_order;

    println!("Model loaded in {:.2}ms", load_time.as_secs_f64() * 1000.0);
    println!(
        "  order={}, vocab={}, states={}, edges={}",
        order,
        model.header().vocab_size,
        model.header().num_states,
        model.header().total_edges,
    );

    // Warmup with a seed distinct from benchmark runs.
    let mut session = Session::new(0x0D15C0DE, budget, order, cache_size);
    let mut warmup = Vec::new();
    model.generate(&mut session, &mut warmup);

    // Benchmark
    let mut latencies_us: Vec<f64> = Vec::with_capacity(iterations as usize);
    let mut total_tokens = 0u64;
    let mut total_elapsed = std::time::Duration::ZERO;

    for i in 0..iterations {
        let mut session = Session::new(0xDEADBEEF + i as u64, budget, order, cache_size);
        let mut out = Vec::new();
        let t0 = Instant::now();
        let emitted = model.generate(&mut session, &mut out);
        let elapsed = t0.elapsed();
        total_tokens += emitted as u64;
        total_elapsed += elapsed;
        if emitted > 0 {
            latencies_us.push(elapsed.as_micros() as f64 / emitted as f64);
        }
    }

    if latencies_us.is_empty() {
        println!("No tokens emitted, cannot compute statistics.");
        return Ok(());
    }

    latencies_us.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let mean = latencies_us.iter().sum::<f64>() / latencies_us.len() as f64;
    let p50 = percentile(&latencies_us, 0.50);
    let p99 = percentile(&latencies_us, 0.99);
    let p999 = percentile(&latencies_us, 0.999);
    let tokens_per_sec = total_tokens as f64 / total_elapsed.as_secs_f64();

    println!("\nBenchmark results ({} iterations × {} tokens):", iterations, budget);
    println!("  total tokens:  {}", total_tokens);
    println!("  tokens/sec:    {:.0}", tokens_per_sec);
    println!("  µs/token:");
    println!("    mean:  {:.3}", mean);
    println!("    p50:   {:.3}", p50);
    println!("    p99:   {:.3}", p99);
    println!("    p99.9: {:.3}", p999);

    Ok(())
}

fn cmd_inspect(model_path: &str) -> Result<()> {
    let model = Model::load_file(model_path).context("failed to load model")?;
    let h = model.header();
    println!("Snake Pit model blob (v3)");
    println!("  n-gram order:      {}", h.ngram_order);
    println!("  vocabulary size:   {}", h.vocab_size);
    println!("  states:            {}", h.num_states);
    println!("  total edges:       {}", h.total_edges);
    println!("  avg edges/state:   {:.1}", h.total_edges as f64 / h.num_states.max(1) as f64);
    println!("  string table:      {} bytes", h.string_table_len);
    println!("  states index:      {} bytes", h.states_index_len);
    println!("  edges:             {} bytes", h.edges_len);
    println!("  alias tables:      {} bytes", h.alias_len);
    println!("  contexts:          {} bytes", h.contexts_len);
    if h.unigram_len > 0 {
        println!("  unigram table:     {} bytes", h.unigram_len);
    }
    if h.anchors_len > 0 {
        println!("  anchors:           {} bytes", h.anchors_len);
    }
    if h.hallucinations_len > 0 {
        println!("  hallucinations:    {} bytes", h.hallucinations_len);
    }
    println!("  backoff levels:    {}", h.num_backoff_levels);
    if h.backoff_len > 0 {
        println!("  backoff section:   {} bytes", h.backoff_len);
    }
    if h.class_map_len > 0 {
        println!("  class map:          {} bytes", h.class_map_len);
    }
    if h.class_model_len > 0 {
        println!("  class model:        {} bytes", h.class_model_len);
    }
    if (h.flags & snakepit_core::blob::FLAG_SYNONYM_RINGS) != 0 && h.synonym_rings_len > 0 {
        println!("  synonym rings:      {} bytes", h.synonym_rings_len);
        if let Some((non_empty, avg_size)) = model.synonym_stats() {
            println!("    non-empty rings:  {}", non_empty);
            println!("    avg ring size:    {:.1}", avg_size);
        }
    }

    // Sample a few tokens by frequency rank
    println!("\nTop tokens by frequency:");
    for i in 0..15.min(h.vocab_size) {
        let token = model.lookup_token(i);
        let s = std::str::from_utf8(token).unwrap_or("<invalid>");
        println!("  [{}] {}", i, s);
    }

    Ok(())
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (sorted.len() as f64 * p).ceil() as usize;
    sorted[(idx.max(1) - 1).min(sorted.len() - 1)]
}
