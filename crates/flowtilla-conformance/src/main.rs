//! The `flowtilla-conformance` binary for the HTTP conformance harness
//! (`docs/design.md` section 6): parse the subcommand and call the
//! `flowtilla_conformance` library to run a scenario set against a server or to
//! compare two recorded result sets.
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use clap::{Args, Parser, Subcommand};
use flowtilla_conformance::{compare, runner};

#[derive(Parser)]
#[command(
    name = "flowtilla-conformance",
    version,
    about = "HTTP conformance harness: run scenarios against a server, normalize, compare"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Run(RunArgs),
    Compare(CompareArgs),
    Record(RecordArgs),
}

#[derive(Args)]
struct CommonArgs {
    #[arg(long, default_value = "conformance/scenarios")]
    scenarios_dir: PathBuf,
    #[arg(long, default_value = "conformance/targets.json")]
    targets: PathBuf,
    #[arg(long, default_value = "conformance/normalize.json")]
    normalize: PathBuf,
}

impl CommonArgs {
    fn options(
        &self,
        target: &str,
        out: PathBuf,
        only: Vec<String>,
        reference: Option<String>,
    ) -> runner::Options {
        runner::Options {
            target: target.to_string(),
            out,
            scenarios_dir: self.scenarios_dir.clone(),
            targets: self.targets.clone(),
            normalize: self.normalize.clone(),
            only,
            reference,
        }
    }
}

#[derive(Args)]
struct RunArgs {
    #[arg(long)]
    target: String,
    #[arg(long)]
    out: PathBuf,
    #[arg(long = "scenario", value_name = "NAME")]
    scenarios: Vec<String>,
    #[command(flatten)]
    common: CommonArgs,
}

#[derive(Args)]
struct CompareArgs {
    dir_a: PathBuf,
    dir_b: PathBuf,
    #[arg(long, default_value = "conformance/scenarios")]
    scenarios_dir: PathBuf,
}

#[derive(Args)]
struct RecordArgs {
    #[arg(long)]
    target: String,
    #[arg(long, default_value = "conformance/golden")]
    golden_dir: PathBuf,
    /// The tree and commit the results were recorded from, e.g.
    /// "basalt-live-main @ 0db0a4faa". Never a filesystem path.
    #[arg(long)]
    reference: String,
    #[command(flatten)]
    common: CommonArgs,
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Command::Run(args) => {
            let options = args
                .common
                .options(&args.target, args.out, args.scenarios, None);
            std::process::exit(run(&options));
        }
        Command::Compare(args) => std::process::exit(compare(&args)),
        Command::Record(args) => std::process::exit(record(&args)),
    }
}

fn run(options: &runner::Options) -> i32 {
    runner::install_signal_guard();
    let code = match runner::run(options) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            2
        }
    };
    runner::halt_if_signal_received();
    code
}

/// Records a target's results as goldens. The run goes into a fresh sibling
/// staging dir `<golden_dir>/<target>.new`; only when every scenario succeeded
/// is the previous golden dir swapped out for it (via `<target>.old`, removed
/// afterwards). On any failure the old goldens stay untouched and the staging
/// dir is kept for inspection.
fn record(args: &RecordArgs) -> i32 {
    if let Err(e) = check_reference(&args.reference) {
        eprintln!("error: {e}");
        return 2;
    }
    runner::install_signal_guard();
    let golden = args.golden_dir.join(&args.target);
    let staging = args.golden_dir.join(format!("{}.new", args.target));
    let old = args.golden_dir.join(format!("{}.old", args.target));
    for stale in [&staging, &old] {
        if let Err(e) = remove_tree(stale) {
            eprintln!("error: {e}");
            runner::halt_if_signal_received();
            return 2;
        }
    }
    let options = args.common.options(
        &args.target,
        staging.clone(),
        Vec::new(),
        Some(args.reference.clone()),
    );
    let code = match runner::run(&options) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            runner::halt_if_signal_received();
            println!(
                "record: kept the new results in {} for inspection",
                staging.display()
            );
            return 2;
        }
    };
    if code != 0 {
        runner::halt_if_signal_received();
        println!(
            "record: at least one scenario failed; goldens in {} left unchanged, new results kept in {}",
            golden.display(),
            staging.display()
        );
        return 1;
    }
    let swap = swap_golden(&golden, &staging, &old);
    runner::halt_if_signal_received();
    match swap {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            2
        }
    }
}

/// Move `staging` into `golden`, parking the previous `golden` at `old` first
/// and deleting it once the new one is in place. A failure at any step leaves
/// the previous goldens reachable.
fn swap_golden(golden: &Path, staging: &Path, old: &Path) -> Result<(), String> {
    if golden.exists() {
        std::fs::rename(golden, old)
            .map_err(|e| format!("cannot move {} to {}: {e}", golden.display(), old.display()))?;
    }
    match std::fs::rename(staging, golden) {
        Ok(()) => {}
        Err(e) => {
            if old.exists() {
                let _ = std::fs::rename(old, golden);
            }
            return Err(format!(
                "cannot move {} to {}: {e}",
                staging.display(),
                golden.display()
            ));
        }
    }
    remove_tree(old)
}

/// A reference names the recorded tree and commit (e.g.
/// "basalt-live-main @ 0db0a4faa") and must not be a path on this machine, so
/// the goldens stay meaningful for every other checkout.
fn check_reference(text: &str) -> Result<(), String> {
    if text.starts_with('/') || text.starts_with('~') || text.contains("/home") {
        return Err(format!(
            "--reference must be a tree name and a commit (e.g. \"basalt-live-main @ 0db0a4faa\"), never a filesystem path: {text}"
        ));
    }
    Ok(())
}

fn remove_tree(dir: &Path) -> Result<(), String> {
    match std::fs::remove_dir_all(dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("cannot remove {}: {e}", dir.display())),
    }
}

fn compare(args: &CompareArgs) -> i32 {
    let names = match runner::scenario_names(&args.scenarios_dir) {
        Ok(names) => names,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };
    let report = compare::compare_dirs(&args.dir_a, &args.dir_b, &names);
    for line in &report.lines {
        println!("{line}");
    }
    println!("{} scenarios, {} differ", report.scenarios, report.differing);
    report.exit_code()
}
