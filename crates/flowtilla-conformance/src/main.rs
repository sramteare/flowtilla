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
    fn options(&self, target: &str, out: PathBuf, only: Vec<String>, reference: Option<String>) -> runner::Options {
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
            let options = args.common.options(&args.target, args.out, args.scenarios, None);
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
/// and no shutdown signal has been seen is the previous golden dir swapped out
/// for it (via `<target>.old`, removed afterwards). On any failure, and while
/// shutting down (a run cut short may hold results for only some scenarios),
/// the old goldens stay untouched and the staging dir is kept for inspection.
fn record(args: &RecordArgs) -> i32 {
    if let Err(e) = check_reference(&args.reference) {
        eprintln!("error: {e}");
        return 2;
    }
    runner::install_signal_guard();
    let golden = args.golden_dir.join(&args.target);
    let staging = args.golden_dir.join(format!("{}.new", args.target));
    let old = args.golden_dir.join(format!("{}.old", args.target));
    if let Err(e) = restore_interrupted_swap(&golden, &old, &staging) {
        eprintln!("error: {e}");
        runner::halt_if_signal_received();
        return 2;
    }
    for stale in [&staging, &old] {
        if let Err(e) = remove_tree(stale) {
            eprintln!("error: {e}");
            runner::halt_if_signal_received();
            return 2;
        }
    }
    let options = args
        .common
        .options(&args.target, staging.clone(), Vec::new(), Some(args.reference.clone()));
    let code = match runner::run(&options) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            runner::halt_if_signal_received();
            println!("record: kept the new results in {} for inspection", staging.display());
            return 2;
        }
    };
    if !may_swap(code, runner::shutting_down()) {
        runner::halt_if_signal_received();
        let reason = if code != 0 {
            "at least one scenario failed"
        } else {
            "shutting down: the recorded set may be partial"
        };
        println!(
            "record: {reason}; goldens in {} left unchanged, new results kept in {}",
            golden.display(),
            staging.display()
        );
        return 1;
    }
    let swap = swap_golden(&golden, &staging, &old, runner::shutting_down);
    runner::halt_if_signal_received();
    match swap {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            2
        }
    }
}

/// Recover a golden swap killed between its two renames. `swap_golden` moves
/// the previous goldens to `old` and then `staging` into `golden`, so a
/// SIGKILL in that window leaves `golden` missing with BOTH `old` (the
/// previous goldens) and `staging` (the incoming recording) beside it. The
/// kill came before the second rename, so `staging` holds a complete, good
/// recording: FINISH the interrupted swap — promote `staging` to `golden`
/// and let the caller's stale cleanup remove `old`; restoring `old` instead
/// would resurrect the stale set and then delete the good one as stale.
/// When only `old` is present (the staged dir was already consumed or
/// cleaned), re-park `old` under `golden` instead, before the stale cleanup
/// of the next `record` would delete it for good. When `golden` exists,
/// `old` and `staging` are simply stale leftovers (the swap finished, or a
/// recovery already ran) and the cleanup removes them as usual.
fn restore_interrupted_swap(golden: &Path, old: &Path, staging: &Path) -> Result<(), String> {
    if golden.exists() || !old.exists() {
        return Ok(());
    }
    if staging.exists() {
        std::fs::rename(staging, golden).map_err(|e| {
            format!(
                "cannot finish the interrupted swap: cannot move {} to {}: {e}",
                staging.display(),
                golden.display()
            )
        })?;
        println!(
            "record: finished the interrupted swap: promoted {} to {}",
            staging.display(),
            golden.display()
        );
        return Ok(());
    }
    std::fs::rename(old, golden)
        .map_err(|e| format!("cannot restore {} from {}: {e}", golden.display(), old.display()))?;
    println!(
        "record: restored the goldens of an interrupted swap from {} to {}",
        old.display(),
        golden.display()
    );
    Ok(())
}

/// The swap decision of `record`: the staged set goes in only when every
/// scenario passed (exit code 0) and no shutdown signal has been seen. A run
/// cut short by SIGINT/SIGTERM stops starting scenarios and reports the ones
/// it never started as failed, but a signal may still arrive between the run
/// and the swap, so this decision (and the swap itself) re-checks the flag.
fn may_swap(code: i32, shutting_down: bool) -> bool {
    code == 0 && !shutting_down
}

/// Move `staging` into `golden`, parking the previous `golden` at `old` first
/// and deleting it once the new one is in place. A failure at any step leaves
/// the previous goldens reachable. The shutdown check (a seam like
/// `runner::spawn_with`'s; production passes `runner::shutting_down`) is
/// consulted between the two renames: a signal arriving in that window must
/// not let a possibly-partial set in, so the parked `old` is renamed back and
/// the swap is refused.
fn swap_golden(golden: &Path, staging: &Path, old: &Path, shutting_down: fn() -> bool) -> Result<(), String> {
    if golden.exists() {
        std::fs::rename(golden, old)
            .map_err(|e| format!("cannot move {} to {}: {e}", golden.display(), old.display()))?;
    }
    if shutting_down() {
        if old.exists() {
            std::fs::rename(old, golden)
                .map_err(|e| format!("cannot restore {} from {}: {e}", golden.display(), old.display()))?;
        }
        return Err("shutting down: the golden swap was refused, the previous goldens were left in place".to_string());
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

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> Result<PathBuf, String> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../logs/tmp")
            .join(format!("record-swap-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).map_err(|e| format!("{e}"))?;
        Ok(dir)
    }

    fn make_tree(dir: &Path, content: &str) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("{e}"))?;
        std::fs::write(dir.join("001-x.json"), content).map_err(|e| format!("{e}"))?;
        Ok(())
    }

    #[test]
    fn may_swap_only_says_yes_for_a_complete_successful_run() {
        assert!(may_swap(0, false));
        assert!(!may_swap(0, true), "a signal must never swap the set in");
        assert!(!may_swap(1, false));
        assert!(!may_swap(1, true));
        assert!(!may_swap(2, true));
    }

    #[test]
    fn swap_refused_mid_flight_restores_the_parked_goldens() -> Result<(), String> {
        let root = scratch("refused")?;
        let golden = root.join("fake");
        let staging = root.join("fake.new");
        let old = root.join("fake.old");
        make_tree(&golden, "old golden")?;
        make_tree(&staging, "new partial set")?;

        let result = swap_golden(&golden, &staging, &old, || true);
        assert!(result.is_err(), "a swap during shutdown must be refused: {result:?}");
        assert_eq!(
            std::fs::read_to_string(golden.join("001-x.json")).map_err(|e| format!("{e}"))?,
            "old golden",
            "the parked .old must be renamed back"
        );
        assert!(!old.exists(), "no .old may survive the refused swap");
        assert!(staging.is_dir(), "the staged results stay for inspection");
        std::fs::remove_dir_all(&root).map_err(|e| format!("{e}"))?;
        Ok(())
    }

    #[test]
    fn swap_refused_without_previous_goldens_keeps_the_staging_dir() -> Result<(), String> {
        let root = scratch("refused-no-golden")?;
        let golden = root.join("fake");
        let staging = root.join("fake.new");
        let old = root.join("fake.old");
        make_tree(&staging, "new partial set")?;

        let result = swap_golden(&golden, &staging, &old, || true);
        assert!(result.is_err());
        assert!(!golden.exists());
        assert!(staging.is_dir());
        std::fs::remove_dir_all(&root).map_err(|e| format!("{e}"))?;
        Ok(())
    }

    #[test]
    fn swap_without_a_signal_moves_the_staged_set_in() -> Result<(), String> {
        let root = scratch("allowed")?;
        let golden = root.join("fake");
        let staging = root.join("fake.new");
        let old = root.join("fake.old");
        make_tree(&golden, "old golden")?;
        make_tree(&staging, "new complete set")?;

        swap_golden(&golden, &staging, &old, || false)?;
        assert_eq!(
            std::fs::read_to_string(golden.join("001-x.json")).map_err(|e| format!("{e}"))?,
            "new complete set"
        );
        assert!(!staging.exists());
        assert!(!old.exists());
        std::fs::remove_dir_all(&root).map_err(|e| format!("{e}"))?;
        Ok(())
    }
}
