//! The `flowtilla-conformance` binary for the HTTP conformance harness
//! (`docs/design.md` section 6): parse the subcommand and call the
//! `flowtilla_conformance` library to run a scenario set against a server or to
//! compare two recorded result sets.
#![forbid(unsafe_code)]

use std::path::PathBuf;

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
    fn options(&self, target: &str, out: PathBuf, only: Vec<String>) -> runner::Options {
        runner::Options {
            target: target.to_string(),
            out,
            scenarios_dir: self.scenarios_dir.clone(),
            targets: self.targets.clone(),
            normalize: self.normalize.clone(),
            only,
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
}

#[derive(Args)]
struct RecordArgs {
    #[arg(long)]
    target: String,
    #[arg(long, default_value = "conformance/golden")]
    golden_dir: PathBuf,
    #[command(flatten)]
    common: CommonArgs,
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Command::Run(args) => {
            let options = args.common.options(&args.target, args.out, args.scenarios);
            std::process::exit(run(&options));
        }
        Command::Compare(args) => std::process::exit(compare(&args)),
        Command::Record(args) => {
            let out = args.golden_dir.join(&args.target);
            let options = args.common.options(&args.target, out, Vec::new());
            std::process::exit(run(&options));
        }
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

fn compare(args: &CompareArgs) -> i32 {
    let report = compare::compare_dirs(&args.dir_a, &args.dir_b);
    for line in &report.lines {
        println!("{line}");
    }
    println!("{} scenarios, {} differ", report.scenarios, report.differing);
    report.exit_code()
}
