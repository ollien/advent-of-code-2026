use std::{fmt::Display, fs::File, path::PathBuf};

use anyhow::Context;
use clap::Parser;
use clap_derive::Parser;
use criterion::Criterion;

#[derive(Parser, Debug)]
struct Args {
    input_file: PathBuf,

    #[arg(long)]
    bench: bool,
}

#[macro_export]
macro_rules! init {
    () => {{
        let profile = if cfg!(debug_assertions) {
            "dev"
        } else {
            "release"
        };

        $crate::_init(env!("CARGO_BIN_NAME"), profile)
    }};
}

pub struct RunInfo {
    pub file: File,
    args: Args,
    day_name: &'static str,
    profile_name: &'static str,
}

pub fn _init(day_name: &'static str, profile_name: &'static str) -> anyhow::Result<RunInfo> {
    let args = Args::parse();

    let file = File::open(&args.input_file).context("open input file")?;
    Ok(RunInfo {
        file,
        args,
        day_name,
        profile_name,
    })
}

pub fn run<T, P1, P2, P1R, P2R>(info: &RunInfo, input: T, part1: P1, part2: P2)
where
    T: Copy,
    P1: Fn(T) -> P1R,
    P1R: Display,
    P2: Fn(T) -> P2R,
    P2R: Display,
{
    if info.args.bench {
        let mut c = Criterion::default();
        c.bench_function(
            &format!("{}: Part 1 ({})", info.day_name, info.profile_name),
            |b| b.iter(|| part1(input)),
        );
        c.bench_function(
            &format!("{}: Part 2 ({})", info.day_name, info.profile_name),
            |b| b.iter(|| part2(input)),
        );
        c.final_summary();
    } else {
        println!("Part 1: {}", part1(input));
        println!("Part 2: {}", part2(input));
    }
}

pub fn todo<T>(_input: T) -> &'static str {
    "not yet implemented"
}
