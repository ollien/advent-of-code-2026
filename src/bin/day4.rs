use std::{
    collections::VecDeque,
    fmt::{self, Display, Formatter},
    io::{BufRead, BufReader, Read},
    ops::Index,
    slice::SliceIndex,
};

use anyhow::{Context, anyhow};
use strum::{EnumIter, IntoEnumIterator};

#[derive(Debug, Clone, Copy, PartialEq, Eq, EnumIter, strum::Display)]
#[repr(u8)]
enum Color {
    Red = 1,
    Orange = 2,
    Yellow = 3,
    Green = 4,
    Blue = 5,
    Violet = 6,
}

#[derive(Debug, Clone)]
struct Barcode(Vec<Option<Color>>);

impl Barcode {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = &Option<Color>> + Clone {
        self.0.iter()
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
    for chunk_size in 1..=barcode.len() {
        let chunk = barcode.iter().copied().take(chunk_size).collect::<Vec<_>>();
        if chunk_matches(barcode, chunk) {
            return Ok(chunk_size);
        }
    }

    Err(anyhow!("no solution found"))
}

fn chunk_matches(barcode: &Barcode, mut chunk: Vec<Option<Color>>) -> bool {
    for (barcode_idx, barcode_item) in barcode.iter().enumerate() {
        let chunk_idx = barcode_idx % chunk.len();
        let chunk_item = chunk[chunk_idx];
        let matches = match (chunk_item, *barcode_item) {
            (Some(a), Some(b)) => a == b,
            (Some(_a), None) => true,
            (None, None) => true,
            (None, Some(b)) => {
                chunk[chunk_idx] = Some(b);
                true
            }
        };
        if !matches {
            return false;
        }
    }

    true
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
