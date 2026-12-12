use std::{
    fmt::{self, Display, Formatter},
    io::{BufRead, BufReader, Read},
    ops::Index,
    slice::SliceIndex,
};

use anyhow::{Context, anyhow};
use fearless_simd::{Level, Simd, SimdBase, SimdMask, dispatch, u8x32};
use strum::EnumIter;

#[derive(Debug, Clone, Copy, PartialEq, Eq, EnumIter, strum::Display)]
#[repr(u8)]
enum Color {
    Red = 1 << 0,
    Orange = 1 << 1,
    Yellow = 1 << 2,
    Green = 1 << 3,
    Blue = 1 << 4,
    Violet = 1 << 5,
}

#[derive(Debug, Clone)]
struct Barcode(Vec<Option<Color>>);

impl Barcode {
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = &Option<Color>> + Clone {
        self.0.iter()
    }

    #[must_use]
    pub fn to_bytes(&self, default: u8) -> Vec<u8> {
        self.iter()
            .map(|item| item.map(|c| c as u8).unwrap_or(default))
            .collect()
    }
}

impl<I: SliceIndex<[Option<Color>]>> Index<I> for Barcode {
    type Output = I::Output;

    fn index(&self, index: I) -> &Self::Output {
        self.0.index(index)
    }
}

impl AsRef<[Option<Color>]> for Barcode {
    fn as_ref(&self) -> &[Option<Color>] {
        &self.0
    }
}

impl Display for Barcode {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        for maybe_color in self.0.iter() {
            match maybe_color {
                None => write!(f, "?")?,
                Some(Color::Red) => write!(f, "r")?,
                Some(Color::Orange) => write!(f, "o")?,
                Some(Color::Yellow) => write!(f, "y")?,
                Some(Color::Green) => write!(f, "g")?,
                Some(Color::Blue) => write!(f, "b")?,
                Some(Color::Violet) => write!(f, "v")?,
            }
        }

        Ok(())
    }
}

fn main() -> anyhow::Result<()> {
    let input_file = advent_of_code_2026::init().context("init")?;
    let input = read_input(input_file).context("read input")?;

    println!("Part 1: {}", part1(&input));
    println!("Part 2: {}", part2(&input));

    Ok(())
}

fn part1(input: &[Barcode]) -> usize {
    let counts = input
        .iter()
        .map(solve_barcode)
        .collect::<Result<Vec<_>, _>>();

    match counts {
        Ok(counts) => counts.into_iter().sum(),
        Err(err) => panic!("cannot solve: {err}"),
    }
}

fn part2(input: &[Barcode]) -> usize {
    let full_barcode_items = input
        .iter()
        .flat_map(|barcode| barcode.0.clone().into_iter())
        .collect();

    let full_barcode = Barcode(full_barcode_items);
    match solve_barcode(&full_barcode) {
        Ok(count) => count,
        Err(err) => panic!("cannot solve: {err}"),
    }
}

fn solve_barcode(barcode: &Barcode) -> anyhow::Result<usize> {
    dispatch!(Level::new(), simd => solve_barcode_simd(simd, barcode))
}

fn solve_barcode_simd<S: Simd>(simd: S, barcode: &Barcode) -> anyhow::Result<usize> {
    let barcode_bytes = barcode.to_bytes(0xFF);
    let mut res_vec_scratch = Vec::with_capacity(barcode.len().div_ceil(32));
    for chunk_size in 1..=barcode.len() {
        let chunk_bytes = &barcode_bytes[..chunk_size];

        res_vec_scratch.clear();
        res_vec_scratch.extend(
            chunk_bytes
                .chunks(32)
                .map(|chunk| padded_chunk_simd(simd, chunk)),
        );

        if chunk_matches_simd(simd, &barcode_bytes, chunk_size, &mut res_vec_scratch) {
            return Ok(chunk_size);
        }
    }

    Err(anyhow!("no solution found"))
}

fn chunk_matches_simd<S: Simd>(
    simd: S,
    barcode_bytes: &[u8],
    chunk_size: usize,
    res_vecs: &mut [u8x32<S>],
) -> bool {
    let zero_vec = u8x32::splat(simd, 0x00);
    // Don't need to compare with the already existing res_vecs, so skip the first one
    for items in barcode_bytes.chunks(chunk_size).skip(1) {
        for (vec_window, res_vec) in items.chunks(32).zip(res_vecs.iter_mut()) {
            let barcode_chunk_vec = padded_chunk_simd(simd, vec_window);
            *res_vec &= barcode_chunk_vec;

            if res_vec.simd_eq(zero_vec).to_bitmask() != 0 {
                return false;
            }
        }
    }

    true
}

fn padded_chunk_simd<S: Simd>(simd: S, chunk: &[u8]) -> u8x32<S> {
    if chunk.len() == 32 {
        return u8x32::from_slice(simd, chunk);
    }

    let mut padded_barcode_chunk: [u8; 32] = [0x7F; 32];
    padded_barcode_chunk[..chunk.len()].copy_from_slice(chunk);
    u8x32::from_slice(simd, &padded_barcode_chunk)
}

fn read_input<R: Read>(input: R) -> anyhow::Result<Vec<Barcode>> {
    let buf_reader = BufReader::new(input);
    buf_reader
        .lines()
        .map(|line_res| {
            let line = line_res.context("read line")?;
            parse_line(&line).context("parse")
        })
        .collect()
}

fn parse_line(line: &str) -> anyhow::Result<Barcode> {
    let items = line
        .chars()
        .map(|char| match char {
            'r' => Ok(Some(Color::Red)),
            'o' => Ok(Some(Color::Orange)),
            'y' => Ok(Some(Color::Yellow)),
            'g' => Ok(Some(Color::Green)),
            'b' => Ok(Some(Color::Blue)),
            'v' => Ok(Some(Color::Violet)),
            '?' => Ok(None),
            _ => Err(anyhow!("invalid color '{char}'")),
        })
        .collect::<Result<_, _>>()?;

    Ok(Barcode(items))
}
