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

pub struct RunInfo {
    pub file: File,
    args: Args,
}

pub fn init() -> anyhow::Result<RunInfo> {
    let args = Args::parse();

    let file = File::open(&args.input_file).context("open input file")?;
    Ok(RunInfo { file, args })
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
        c.bench_function("Part 1", |b| b.iter(|| part1(input)));
        c.bench_function("Part 2", |b| b.iter(|| part2(input)));
        c.final_summary();
    } else {
        println!("Part 1: {}", part1(input));
        println!("Part 2: {}", part2(input));
    }
}

pub fn todo<T>(_input: T) -> &'static str {
    "not yet implemented"
}
