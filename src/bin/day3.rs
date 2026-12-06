use std::{
    collections::{BTreeMap, BTreeSet},
    io::{BufRead, BufReader, Read},
    ops::Sub,
};

use anyhow::{Context, anyhow};
use fearless_simd::{Level, Simd, SimdBase, SimdInt, SimdMask, dispatch, u64x4};
use itertools::Itertools;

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

fn part1(coords: &BTreeSet<Coordinate>) -> u64 {
    let level = Level::new();
    dispatch!(level, simd => part1_simd(simd, coords))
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

fn part1_simd<S: Simd>(simd: S, coords: &BTreeSet<Coordinate>) -> u64 {
    let coords_by_row =
        coords
            .iter()
            .copied()
            .fold(BTreeMap::<_, BTreeSet<_>>::new(), |mut acc, coord| {
                acc.entry(coord.row)
                    .or_insert(BTreeSet::new())
                    .insert(coord);

                acc
            });

    let bitmasks = coords_by_row.into_iter().map(|(row, row_coords)| {
        let row_bitmasks = row_coords.into_iter().fold([0u64; 3], |mut acc, coord| {
            let idx = usize::from(coord.col.unsigned_abs() / 64);
            let shift = coord.col - 64 * (coord.col / 64);

            acc[idx] |= (1u64 << 63) >> shift;

            acc
        });

        (row, row_bitmasks)
    });

    let bitmask_vecs = bitmasks
        .map(|(row, row_bitmasks)| {
            (
                row,
                u64x4::from_slice(
                    simd,
                    &[row_bitmasks[0], row_bitmasks[1], row_bitmasks[2], 0],
                ),
            )
        })
        .array_combinations();

    let mut count_vec = u64x4::splat(simd, 0);
    for [(row1, bitmask1_vec), (row2, bitmask2_vec)] in bitmask_vecs {
        let combined_bitmasks = bitmask1_vec & bitmask2_vec;
        let num_ones = combined_bitmasks.count_ones().reduce_sum();
        if num_ones <= 1 {
            continue;
        }

        let distance = row1.abs_diff(row2);
        let mut check_mask = combined_bitmasks;
        shift_vec_left(simd, &mut check_mask, distance.into());

        let checked_vec = combined_bitmasks & check_mask;

        count_vec += checked_vec.count_ones();
    }

    count_vec.reduce_sum()
}

fn shift_vec_left<S: Simd>(simd: S, vec: &mut u64x4<S>, offset: usize) {
    if offset >= 64 * 4 {
        *vec = u64x4::splat(simd, 0);

        return;
    }

    let slice = vec.as_mut_slice();
    let mut out: [u64; 4] = slice.try_into().expect("exactly four long");
    for (idx, _item) in slice.iter().enumerate() {
        let mut remaining_offset = offset;
        for step_idx in (0..=idx).rev() {
            let step_offset = remaining_offset.min(64);
            remaining_offset -= step_offset;

            if step_idx > 0 {
                let lost_bit_mask = if step_offset == 64 {
                    !0
                } else {
                    !(!0 >> step_offset)
                };

                let lost_bits = out[step_idx] & lost_bit_mask;
                out[step_idx - 1] |= if step_offset == 0 {
                    lost_bits
                } else {
                    lost_bits >> (64 - step_offset)
                };
            }

            out[step_idx] = if step_offset == 64 {
                0
            } else {
                out[step_idx] << step_offset
            };
        }
    }

    slice.swap_with_slice(&mut out);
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

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! simd_test {
        ($simd:ident => $block:block) => {
            fn inner<S: Simd>($simd: S) $block

            dispatch!(Level::new(), simd => inner(simd));
        };
    }

    #[test]
    fn test_shift_u64x4() {
        simd_test!(simd => {
            let mut vec = u64x4::from_slice(
                simd,
                &[
                    0xFF_FF_FF_FF_FF_FF_FF_F0,
                    0xBA_00_00_00_00_00_00_B0,
                    0xAB_00_00_00_00_00_00_A0,
                    0x90_00_00_00_00_00_00_00,
                ],
            );

            shift_vec_left(simd, &mut vec, 4);

            let expected = [
                0xFF_FF_FF_FF_FF_FF_FF_0B,
                0xA0_00_00_00_00_00_0B_0A,
                0xB0_00_00_00_00_00_0A_09,
                0x00_00_00_00_00_00_00_00,
            ];
            assert_eq!(
                vec.as_slice(),
                expected,
                "\n  left: {:#018x?}\n right: {:#018x?}",
                vec.as_slice(),
                expected,
            );
        });
    }

    #[test]
    fn test_shift_u64x4_64() {
        simd_test!(simd => {
            let mut vec = u64x4::from_slice(
                simd,
                &[
                    0xFF_FF_FF_FF_FF_FF_FF_F0,
                    0xBA_00_00_00_00_00_00_B0,
                    0xAB_00_00_00_00_00_00_A0,
                    0x90_00_00_00_00_00_00_00,
                ],
            );

            shift_vec_left(simd, &mut vec, 64);

            let expected = [
                0xBA_00_00_00_00_00_00_B0,
                0xAB_00_00_00_00_00_00_A0,
                0x90_00_00_00_00_00_00_00,
                0x00_00_00_00_00_00_00_00,
            ];
            assert_eq!(
                vec.as_slice(),
                expected,
                "\n  left: {:#018x?}\n right: {:#018x?}",
                vec.as_slice(),
                expected,
            );
        });
    }

    #[test]
    fn test_shift_u64x4_72() {
        simd_test!(simd => {
            let mut vec = u64x4::from_slice(
                simd,
                &[
                    0xFF_FF_FF_FF_FF_FF_FF_F0,
                    0xBA_00_00_00_00_00_00_B0,
                    0xAB_00_00_00_00_00_00_A0,
                    0x90_00_00_00_00_00_00_00,
                ],
            );

            shift_vec_left(simd, &mut vec, 72);

            let expected = [
                0x00_00_00_00_00_00_B0_AB,
                0x00_00_00_00_00_00_A0_90,
                0x00_00_00_00_00_00_00_00,
                0x00_00_00_00_00_00_00_00,
            ];
            assert_eq!(
                vec.as_slice(),
                expected,
                "\n  left: {:#018x?}\n right: {:#018x?}",
                vec.as_slice(),
                expected,
            );
        });
    }

    #[test]
    fn test_shift_u64x4_128() {
        simd_test!(simd => {
            let mut vec = u64x4::from_slice(
                simd,
                &[
                    0xFF_FF_FF_FF_FF_FF_FF_F0,
                    0xBA_00_00_00_00_00_00_B0,
                    0xAB_00_00_00_00_00_00_A0,
                    0x90_00_00_00_00_00_00_00,
                ],
            );

            shift_vec_left(simd, &mut vec, 128);

            let expected = [
                0xAB_00_00_00_00_00_00_A0,
                0x90_00_00_00_00_00_00_00,
                0x00_00_00_00_00_00_00_00,
                0x00_00_00_00_00_00_00_00,
            ];
            assert_eq!(
                vec.as_slice(),
                expected,
                "\n  left: {:#018x?}\n right: {:#018x?}",
                vec.as_slice(),
                expected,
            );
        });
    }

    #[test]
    fn test_shift_u64x4_136() {
        simd_test!(simd => {
            let mut vec = u64x4::from_slice(
                simd,
                &[
                    0xFF_FF_FF_FF_FF_FF_FF_F0,
                    0xBA_00_00_00_00_00_00_B0,
                    0xAB_00_00_00_00_00_00_A0,
                    0x90_00_00_00_00_00_00_00,
                ],
            );

            shift_vec_left(simd, &mut vec, 136);

            let expected = [
                0x00_00_00_00_00_00_A0_90,
                0x00_00_00_00_00_00_00_00,
                0x00_00_00_00_00_00_00_00,
                0x00_00_00_00_00_00_00_00,
            ];
            assert_eq!(
                vec.as_slice(),
                expected,
                "\n  left: {:#018x?}\n right: {:#018x?}",
                vec.as_slice(),
                expected,
            );
        });
    }
}
