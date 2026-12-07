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
    let indexed_bitmask_vecs = row_bitmask_vecs(simd, coords).collect::<Vec<_>>();
    let Some(&max_row) = indexed_bitmask_vecs.iter().map(|(row, _bitmask)| row).max() else {
        // If there are no rows, then there are no squares!
        return 0;
    };

    let bitmask_vecs = indexed_bitmask_vecs.into_iter().fold(
        vec![None; usize::from(max_row) + 1],
        |mut acc, (row, bitmask)| {
            acc[usize::from(row)] = Some(bitmask);
            acc
        },
    );

    let bitmask_vec_combos = bitmask_vecs
        .iter()
        .enumerate()
        .filter_map(|(idx, maybe_bitmask)| {
            maybe_bitmask.map(|bitmask| {
                (
                    // Technically there's an off by one here but if someone has u16+1 elements, oh
                    // well :)
                    u16::try_from(idx).expect("guaranteed by max_row being u16"),
                    bitmask,
                )
            })
        })
        .array_combinations();

    let mut count_vec = u64x4::splat(simd, 0);
    for [(row1, bitmask1_vec), (row2, bitmask2_vec)] in bitmask_vec_combos {
        let distance = row1.abs_diff(row2);

        let part1_diff = count_squares_in(simd, (row1, bitmask1_vec), (row2, bitmask2_vec));
        count_vec += part1_diff;

        for step in 1..distance {
            let stride = distance - step;

            let row3 = row1 + step;
            let row4 = row2 - step;

            let Some(bitmask3_vec) = bitmask_vecs[usize::from(row3)] else {
                continue;
            };

            let Some(bitmask4_vec) = bitmask_vecs[usize::from(row4)] else {
                continue;
            };

            let mut adjusted_bitmask1_vec = bitmask1_vec;
            shift_vec_right(simd, &mut adjusted_bitmask1_vec, stride.into());

            let mut adjusted_bitmask2_vec = bitmask2_vec;
            shift_vec_left(simd, &mut adjusted_bitmask2_vec, stride.into());

            let check_bitmask1_vec = adjusted_bitmask1_vec & bitmask3_vec;
            let check_bitmask2_vec = adjusted_bitmask2_vec & bitmask4_vec;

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

#[inline(always)]
fn shift_vec_left<S: Simd>(simd: S, vec: &mut u64x4<S>, offset: u32) {
    if offset >= 64 * 4 {
        *vec = u64x4::splat(simd, 0);

        return;
    }

    *vec = match offset / 64 {
        0 => *vec,
        1 => vec.slide::<1>(u64x4::splat(simd, 0)),
        2 => vec.slide::<2>(u64x4::splat(simd, 0)),
        3 => vec.slide::<3>(u64x4::splat(simd, 0)),
        _ => unreachable!(),
    };

    let offset = offset % 64;
    // Stupid trick: shifting by 64 is architecture defined (when offset == 0), so we break it into
    // two shifts.
    let lost_candidate_bits_vec = (*vec >> 1) >> (63 - offset);
    let lost_bits_vec = lost_candidate_bits_vec.slide::<1>(u64x4::splat(simd, 0));
    *vec = (*vec << offset) | lost_bits_vec;
}

#[inline(always)]
fn shift_vec_right<S: Simd>(simd: S, vec: &mut u64x4<S>, offset: u32) {
    if offset >= 64 * 4 {
        *vec = u64x4::splat(simd, 0);

        return;
    }

    *vec = match offset / 64 {
        0 => *vec,
        1 => u64x4::splat(simd, 0).slide::<3>(*vec),
        2 => u64x4::splat(simd, 0).slide::<2>(*vec),
        3 => u64x4::splat(simd, 0).slide::<1>(*vec),
        _ => unreachable!(),
    };

    let offset = offset % 64;
    // Stupid trick: shifting by 64 is architecture defined (when offset == 0), so we break it into
    // two shifts.
    let lost_candidate_bits_vec = (*vec << 1) << (63 - offset);
    let lost_bits_vec = u64x4::splat(simd, 0).slide::<3>(lost_candidate_bits_vec);
    *vec = (*vec >> offset) | lost_bits_vec;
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
