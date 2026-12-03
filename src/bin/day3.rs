use std::{
    collections::BTreeSet,
    io::{BufRead, BufReader, Read},
    ops::Sub,
};

use anyhow::{Context, anyhow};
use fearless_simd::{Level, Simd, SimdBase, SimdMask, dispatch};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Coordinate {
    row: i16,
    col: i16,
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

        let row = self.row.checked_add(row_offset)?;
        let col = self.col.checked_add(col_offset)?;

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
            let distance = if a > b { a.col - b.col } else { b.col - a.col }.abs();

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

            let Some((c, d)) = with_rotated_corners(a, b) else {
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

fn with_rotated_corners(a: Coordinate, b: Coordinate) -> Option<(Coordinate, Coordinate)> {
    let level = Level::new();

    dispatch!(level, simd => simd_with_rotated_corners(simd, a, b))
}

fn simd_with_rotated_corners<S: Simd>(
    simd: S,
    a: Coordinate,
    b: Coordinate,
) -> Option<(Coordinate, Coordinate)> {
    let offset = b - a;
    let next_offset = Offset {
        row: offset.col,
        col: -offset.row,
    };

    let Ok(row_offset) = i16::try_from(next_offset.row) else {
        return None;
    };

    let Ok(col_offset) = i16::try_from(next_offset.col) else {
        return None;
    };

    // There's no point in trying to do a chunked thing here if we don't support this SIMD
    const { assert!(S::i16s::LEN >= 4) };

    let mut points = S::i16s::splat(simd, 0);
    points.as_mut_slice()[0..4].copy_from_slice(&[a.row, b.row, a.col, b.col]);

    let mut offsets = S::i16s::splat(simd, 0);
    offsets.as_mut_slice()[0..4].copy_from_slice(&[row_offset, row_offset, col_offset, col_offset]);

    let added = points + offsets;
    let negative_mask = added.simd_lt(0).to_bitmask();

    if negative_mask > 0 {
        None
    } else {
        let added_slice = added.as_slice();
        let c = Coordinate {
            row: added_slice[0],
            col: added_slice[2],
        };

        let d = Coordinate {
            row: added_slice[1],
            col: added_slice[3],
        };

        Some((c, d))
    }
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
