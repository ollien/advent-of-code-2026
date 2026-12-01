use std::{fs::File, io, path::PathBuf};

use clap::Parser;
use clap_derive::Parser;

#[derive(Parser, Debug)]
struct Args {
    input_file: PathBuf,
}

pub fn init() -> io::Result<File> {
    let args = Args::parse();

    File::open(args.input_file)
}
