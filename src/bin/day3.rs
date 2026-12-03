use std::{
    collections::BTreeSet,
    io::{BufRead, BufReader, Read},
    ops::Sub,
};

use anyhow::{Context, anyhow};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Coordinate {
    row: u16,
    col: u16,
}

type Square = [Coordinate; 4];

#[derive(Debug, Clone, Copy)]
struct Offset {
    row: i32,
    col: i32,
}

impl Sub<Self> for Coordinate {
    type Output = Offset;

    fn sub(self, rhs: Self) -> Self::Output {
        Offset {
            row: i32::from(self.row) - i32::from(rhs.row),
            col: i32::from(self.col) - i32::from(rhs.col),
        }
    }
}

impl Coordinate {
    pub fn checked_add(self, rhs: Offset) -> Option<Coordinate> {
        let Ok(row_offset) = i16::try_from(rhs.row) else {
            return None;
        };

        let Ok(col_offset) = i16::try_from(rhs.col) else {
            return None;
        };

        let row = self.row.checked_add_signed(row_offset)?;
        let col = self.col.checked_add_signed(col_offset)?;

        Some(Coordinate { row, col })
    }
}

fn main() -> anyhow::Result<()> {
    let input = advent_of_code_2026::init().context("init")?;
    let coords = parse_input(input).context("parse input")?;

    println!("Part 1: {}", part1(&coords));
    println!("Part 2: {}", part2(&coords));

    Ok(())
}

fn part1(coords: &BTreeSet<Coordinate>) -> usize {
    let mut seen_squares = BTreeSet::new();
    for a in coords.iter().copied() {
        let b_iter = coords
            .iter()
            .copied()
            .filter(|coord| *coord != a && coord.row == a.row);

        for b in b_iter {
            let distance = a.col.abs_diff(b.col);
            let c = Coordinate {
                row: a.row + distance,
                ..a
            };

            let d = Coordinate {
                row: b.row + distance,
                ..b
            };

            let square = make_square(a, b, c, d);
            if coords.contains(&c) && coords.contains(&d) {
                seen_squares.insert(square);
            }
        }
    }

    seen_squares.len()
}

fn part2(coords: &BTreeSet<Coordinate>) -> usize {
    let mut seen_squares = BTreeSet::new();
    for a in coords.iter().copied() {
        for b in coords.iter().copied() {
            if a == b {
                continue;
            }

            let offset = b - a;
            let next_offset = Offset {
                row: offset.col,
                col: -offset.row,
            };

            let Some(c) = a.checked_add(next_offset) else {
                continue;
            };

            let Some(d) = b.checked_add(next_offset) else {
                continue;
            };

            let square = make_square(a, b, c, d);
            if coords.contains(&c) && coords.contains(&d) {
                seen_squares.insert(square);
            }
        }
    }

    seen_squares.len()
}

fn make_square(a: Coordinate, b: Coordinate, c: Coordinate, d: Coordinate) -> Square {
    let mut square = [a, b, c, d];
    square.sort();

    square
}

fn parse_input<R: Read>(input_file: R) -> anyhow::Result<BTreeSet<Coordinate>> {
    let reader = BufReader::new(input_file);
    let mut coords = BTreeSet::new();
    for (row, line_result) in reader.lines().enumerate() {
        let line = line_result?;
        for (col, char) in line.char_indices() {
            let row = row.try_into().context("too many rows")?;
            let col = col.try_into().context("too many rows")?;

            match char {
                '#' => {
                    coords.insert(Coordinate { row, col });
                }

                '.' | '\n' => { /* nop */ }

                _ => {
                    return Err(anyhow!("invalid char '{char}'"));
                }
            }
        }
    }

    Ok(coords)
}
