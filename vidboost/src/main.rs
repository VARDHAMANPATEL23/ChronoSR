//! vidboost v3.0 CLI wrapper over the `vidboost` library crate.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use vidboost::{parse_cli_args, print_probe_report, print_usage, run_pipeline, CliParseOutcome};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = match parse_cli_args(&args) {
        Ok(CliParseOutcome::Help) => {
            print_usage();
            std::process::exit(2);
        }
        Ok(CliParseOutcome::Probe) => {
            print_probe_report();
            std::process::exit(0);
        }
        Ok(CliParseOutcome::Config(cfg)) => *cfg,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let cancel = Arc::new(AtomicBool::new(false));
    if let Err(e) = run_pipeline(cfg, cancel, None) {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
