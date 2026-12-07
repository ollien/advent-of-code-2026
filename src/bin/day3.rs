use std::{
    collections::{BTreeMap, BTreeSet},
    io::{BufRead, BufReader, Read},
};

use anyhow::{Context, anyhow};
use fearless_simd::{Level, Simd, SimdBase, SimdInt, dispatch, u64x4};
use itertools::Itertools;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Coordinate {
    row: u16,
    col: u16,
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

fn part2(coords: &BTreeSet<Coordinate>) -> u64 {
    let level = Level::new();
    dispatch!(level, simd => part2_simd(simd, coords))
}

fn part1_simd<S: Simd>(simd: S, coords: &BTreeSet<Coordinate>) -> u64 {
    let bitmask_vec_combos = row_bitmask_vecs(simd, coords).array_combinations();

    let mut count_vec = u64x4::splat(simd, 0);
    for [(row1, bitmask1_vec), (row2, bitmask2_vec)] in bitmask_vec_combos {
        count_vec += count_squares_in(simd, (row1, bitmask1_vec), (row2, bitmask2_vec));
    }

    count_vec.reduce_sum()
}

fn part2_simd<S: Simd>(simd: S, coords: &BTreeSet<Coordinate>) -> u64 {
    let bitmask_vecs = row_bitmask_vecs(simd, coords).collect::<BTreeMap<_, _>>();
    let bitmask_vec_combos = bitmask_vecs.iter().array_combinations();

    let mut count_vec = u64x4::splat(simd, 0);
    for [(row1, bitmask1_vec), (row2, bitmask2_vec)] in bitmask_vec_combos {
        let distance = row1.abs_diff(*row2);

        let part1_diff = count_squares_in(simd, (*row1, *bitmask1_vec), (*row2, *bitmask2_vec));
        count_vec += part1_diff;

        for step in 1..distance {
            let stride = distance - step;

            let row3 = row1 + step;
            let row4 = row2 - step;

            let Some(bitmask3_vec) = bitmask_vecs.get(&row3) else {
                continue;
            };

            let Some(bitmask4_vec) = bitmask_vecs.get(&row4) else {
                continue;
            };

            let mut adjusted_bitmask1_vec = *bitmask1_vec;
            shift_vec_right(simd, &mut adjusted_bitmask1_vec, stride.into());

            let mut adjusted_bitmask2_vec = *bitmask2_vec;
            shift_vec_left(simd, &mut adjusted_bitmask2_vec, stride.into());

            let check_bitmask1_vec = adjusted_bitmask1_vec & *bitmask3_vec;
            let check_bitmask2_vec = adjusted_bitmask2_vec & *bitmask4_vec;

            let mut res = check_bitmask2_vec;
            shift_vec_right(simd, &mut res, distance.into());
            res &= check_bitmask1_vec;

            count_vec += res.count_ones();
        }
    }

    count_vec.reduce_sum()
}

fn count_squares_in<S: Simd>(
    simd: S,
    (row1, bitmask1_vec): (u16, u64x4<S>),
    (row2, bitmask2_vec): (u16, u64x4<S>),
) -> u64x4<S> {
    let combined_bitmasks = bitmask1_vec & bitmask2_vec;
    let num_ones = combined_bitmasks.count_ones().reduce_sum();
    if num_ones <= 1 {
        return u64x4::splat(simd, 0);
    }

    let distance = row1.abs_diff(row2);
    let mut check_mask = combined_bitmasks;
    shift_vec_left(simd, &mut check_mask, distance.into());

    let checked_vec = combined_bitmasks & check_mask;

    checked_vec.count_ones()
}

fn row_bitmask_vecs<S: Simd>(
    simd: S,
    coords: &BTreeSet<Coordinate>,
) -> impl Iterator<Item = (u16, u64x4<S>)> {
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

    coords_by_row.into_iter().map(move |(row, row_coords)| {
        let row_bitmasks = row_coords.into_iter().fold([0u64; 4], |mut acc, coord| {
            let idx = usize::from(coord.col / 64);
            let shift = coord.col - 64 * (coord.col / 64);

            acc[idx] |= (1u64 << 63) >> shift;

            acc
        });

        (row, u64x4::from_slice(simd, &row_bitmasks))
    })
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

fn shift_vec_right<S: Simd>(simd: S, vec: &mut u64x4<S>, offset: usize) {
    if offset >= 64 * 4 {
        *vec = u64x4::splat(simd, 0);

        return;
    }

    let slice = vec.as_mut_slice();
    let mut out: [u64; 4] = slice.try_into().expect("exactly four long");
    for (idx, _item) in slice.iter().enumerate().rev() {
        let mut remaining_offset = offset;
        for step_idx in idx..4 {
            let step_offset = remaining_offset.min(64);
            remaining_offset -= step_offset;

            if step_idx < 3 {
                let lost_bit_mask = if step_offset == 64 {
                    !0
                } else {
                    !(!0 << step_offset)
                };

                let lost_bits = out[step_idx] & lost_bit_mask;
                out[step_idx + 1] |= if step_offset == 0 {
                    lost_bits
                } else {
                    lost_bits << (64 - step_offset)
                };
            }

            out[step_idx] = if step_offset == 64 {
                0
            } else {
                out[step_idx] >> step_offset
            };
        }
    }

    slice.swap_with_slice(&mut out);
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
    fn test_shift_left_u64x4() {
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
    fn test_shift_left_u64x4_64() {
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
    fn test_shift_left_u64x4_72() {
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
    fn test_shift_left_u64x4_128() {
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
    fn test_shift_left_u64x4_136() {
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

    #[test]
    fn test_shift_right_u64x4() {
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

            shift_vec_right(simd, &mut vec, 8);

            let expected = [
                0x00_FF_FF_FF_FF_FF_FF_FF,
                0xF0_BA_00_00_00_00_00_00,
                0xB0_AB_00_00_00_00_00_00,
                0xA0_90_00_00_00_00_00_00,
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
    fn test_shift_right_u64x4_64() {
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

            shift_vec_right(simd, &mut vec, 64);

            let expected = [
                0x00_00_00_00_00_00_00_00,
                0xFF_FF_FF_FF_FF_FF_FF_F0,
                0xBA_00_00_00_00_00_00_B0,
                0xAB_00_00_00_00_00_00_A0,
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
    fn test_shift_right_u64x4_72() {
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

            shift_vec_right(simd, &mut vec, 72);

            let expected = [
                0x00_00_00_00_00_00_00_00,
                0x00_FF_FF_FF_FF_FF_FF_FF,
                0xF0_BA_00_00_00_00_00_00,
                0xB0_AB_00_00_00_00_00_00,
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
    fn test_shift_right_u64x4_128() {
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

            shift_vec_right(simd, &mut vec, 128);

            let expected = [
                0x00_00_00_00_00_00_00_00,
                0x00_00_00_00_00_00_00_00,
                0xFF_FF_FF_FF_FF_FF_FF_F0,
                0xBA_00_00_00_00_00_00_B0,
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
    fn test_shift_right_u64x4_136() {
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

            shift_vec_right(simd, &mut vec, 136);

            let expected = [
                0x00_00_00_00_00_00_00_00,
                0x00_00_00_00_00_00_00_00,
                0x00_FF_FF_FF_FF_FF_FF_FF,
                0xF0_BA_00_00_00_00_00_00,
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
