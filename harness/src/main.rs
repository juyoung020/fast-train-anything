mod aggregate;
mod model;
mod tools;
mod validate;

use clap::{Parser, Subcommand};
use std::path::PathBuf;

/// training-fast-anything harness
#[derive(Parser)]
#[command(name = "tfa", version, about)]
struct Cli {
    /// project root (default: nearest parent containing ontology/vocab.yaml)
    #[arg(long, global = true)]
    root: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// check every ontology/repos/*.yaml against SCHEMA + vocab, and coverage of work/all_repos.txt
    Validate {
        /// also print warnings and missing repos
        #[arg(long)]
        strict: bool,
    },
    /// aggregate records into ontology/techniques/, ontology/index.json and docs/*.md
    Build,
    /// look up techniques by bottleneck, category, id, domain or free text
    Query {
        #[arg(long)]
        bottleneck: Option<String>,
        #[arg(long)]
        category: Option<String>,
        #[arg(long)]
        technique: Option<String>,
        #[arg(long)]
        domain: Option<String>,
        #[arg(long)]
        text: Option<String>,
    },
    /// confirm every evidence path exists at the recorded commit (uses `gh api`, cached)
    CheckEvidence {
        #[arg(long)]
        repo: Option<String>,
        #[arg(long, default_value_t = 8)]
        jobs: usize,
    },
    /// time a command: warmup + repeats, optional throughput metric parsed from output, provenance JSON
    Bench {
        #[arg(long)]
        name: String,
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        #[arg(long, default_value_t = 5)]
        repeat: usize,
        /// e.g. "SPS=" — the last number after this text in stdout/stderr is recorded
        #[arg(long)]
        metric_prefix: Option<String>,
        #[arg(long, default_value = "bench")]
        out_dir: PathBuf,
        #[arg(last = true, required = true)]
        cmd: Vec<String>,
    },
    /// compare two bench JSON files and flag measurement problems
    Compare { a: PathBuf, b: PathBuf },
}

fn main() {
    let cli = Cli::parse();
    let code = match cli.cmd {
        Cmd::Validate { strict } => {
            let root = model::root_from(&cli.root);
            let r = validate::run(&root, strict, false);
            i32::from(r.errors > 0 || (strict && r.warnings > 0))
        }
        Cmd::Build => {
            let root = model::root_from(&cli.root);
            let r = validate::run(&root, false, true);
            if r.errors > 0 {
                eprintln!("note: {} schema errors — records with parse errors are skipped", r.errors);
            }
            match aggregate::run(&root) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("build failed: {e}");
                    1
                }
            }
        }
        Cmd::Query { bottleneck, category, technique, domain, text } => {
            let root = model::root_from(&cli.root);
            tools::query(&root, bottleneck, category, technique, domain, text);
            0
        }
        Cmd::CheckEvidence { repo, jobs } => {
            let root = model::root_from(&cli.root);
            match tools::check_evidence(&root, repo, jobs) {
                Ok(0) => 0,
                Ok(_) => 1,
                Err(e) => {
                    eprintln!("{e}");
                    2
                }
            }
        }
        Cmd::Bench { name, warmup, repeat, metric_prefix, out_dir, cmd } => {
            match tools::bench(tools::BenchOpts { name, warmup, repeat, metric_prefix, out_dir, cmd }) {
                Ok(_) => 0,
                Err(e) => {
                    eprintln!("bench failed: {e}");
                    1
                }
            }
        }
        Cmd::Compare { a, b } => match tools::compare(&a, &b) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("{e}");
                1
            }
        },
    };
    std::process::exit(code);
}
