use std::io::{self, Read};

use anyhow::{Context, anyhow};
use bytemuck::NoUninit;
use fearless_simd::{Level, Select, Simd, SimdBase, SimdWiden, dispatch};

#[derive(Debug, Clone, Copy, Eq, PartialEq, PartialOrd, Ord, NoUninit)]
#[repr(i8)]
enum Waypoint {
    Red = 0,
    Orange = 1,
    Yellow = 2,
    Green = 3,
    Blue = 4,
    Violet = 5,
}

impl Waypoint {
    pub fn parse_char(s: char) -> anyhow::Result<Self> {
        match s {
            'r' => Ok(Self::Red),
            'o' => Ok(Self::Orange),
            'y' => Ok(Self::Yellow),
            'g' => Ok(Self::Green),
            'b' => Ok(Self::Blue),
            'v' => Ok(Self::Violet),
            _ => Err(anyhow!("invalid waypoint '{s}'")),
        }
    }

    pub const fn count() -> u32 {
        6
    }

    pub fn distance_to(self, other: Self) -> u32 {
        const { assert!(Self::count() < i32::MAX.cast_unsigned()) };

        let hop_rel_distance = (other as i32) - (self as i32);
        let signed_count = i32::try_from(Self::count()).expect("asserted const");

        if hop_rel_distance == 0 {
            Self::count()
        } else {
            hop_rel_distance
                .rem_euclid(signed_count)
                .try_into()
                .expect("asserted to be less than max by const assert")
        }
    }
}

fn main() -> anyhow::Result<()> {
    let input_file = advent_of_code_2026::init().context("open input")?;
    let input = read_input(&input_file).context("read input")?;

    println!("Part 1: {}", part1(&input));
    println!("Part 2: {}", part2(&input));

    Ok(())
}

fn part1(input: &[Waypoint]) -> u32 {
    let level = Level::new();

    dispatch!(level, simd => simd_part1(simd, input))
}

fn part2(input: &[Waypoint]) -> u32 {
    let level = Level::new();

    dispatch!(level, simd => simd_part2(simd, input))
}

fn simd_part1<S: Simd>(simd: S, input: &[Waypoint]) -> u32 {
    const { assert!(Waypoint::count() < i8::MAX.cast_unsigned() as u32) };

    if input.is_empty() {
        return 0;
    }

    let mut distance = Waypoint::Red.distance_to(input[0]);
    let mut prev_chunks = input[..input.len() - 1].chunks_exact(S::i8s::LEN);
    let mut chunks = input[1..].chunks_exact(S::i8s::LEN);

    let totals = prev_chunks.by_ref().zip(chunks.by_ref()).fold(
        S::i16s::splat(simd, 0),
        |acc, (prev, chunk)| {
            let chunk_vec = S::i8s::from_slice(simd, bytemuck::cast_slice(chunk));
            let prev_vec = S::i8s::from_slice(simd, bytemuck::cast_slice(prev));
            let rel_distances = chunk_vec - prev_vec;

            let zero_mask = rel_distances.simd_le(0);
            let added = rel_distances
                + S::i8s::splat(
                    simd,
                    Waypoint::count()
                        .try_into()
                        .expect("const assertion says this fits"),
                );
            let distances = zero_mask.select(added, rel_distances);
            let (distances1, distances2) = distances.widen();

            acc + distances1 + distances2
        },
    );

    distance += u32::try_from(totals.reduce_sum()).expect("must be positive");
    prev_chunks
        .remainder()
        .iter()
        .zip(chunks.remainder())
        .fold(distance, |acc, (&prev, &next)| acc + prev.distance_to(next))
}

fn simd_part2<S: Simd>(simd: S, input: &[Waypoint]) -> u32 {
    const { assert!(Waypoint::count() < u8::MAX as u32) };

    // Uses a closed form solution. We only ever stay at the same position or walk backwards.
    // Staying in one place gets us 6, and going backwards gets us 6 - backwards_distance, so
    // this becomes
    //
    // (6 - backwards_distance_1) + (6 - backwards_distance_2) + ... = 6 * n - backwards_distance
    //
    // backwards_distance will always be 6 - forwards_distance, and overall we want to get to the last
    // position. This is the non-zero minimum of the list (i.e. not Red), so the final form is
    //
    // 6 * n - (6 - non_zero_min)

    let mut chunks = input.chunks_exact(S::u8s::LEN);
    let min_vec = chunks
        .by_ref()
        .fold(S::u8s::splat(simd, u8::MAX), |acc, chunk| {
            let chunk_vec = S::u8s::from_slice(simd, bytemuck::cast_slice(chunk));
            let zero_mask = chunk_vec.simd_eq(Waypoint::Red as u8);
            let u8_max_vec = S::u8s::splat(simd, u8::MAX);
            let chunk_min_vec = zero_mask.select(u8_max_vec, chunk_vec);

            acc.min(chunk_min_vec)
        });

    let last_position = chunks
        .remainder()
        .iter()
        .copied()
        .filter(|&x| x != Waypoint::Red)
        .min()
        .map(|remainder_min| (remainder_min as u8).min(min_vec.reduce_min()))
        .unwrap_or_else(|| min_vec.reduce_min());

    let input_len =
        u32::try_from(input.len()).expect("input does not have more than 2**32 elements");
    if last_position == u8::MAX {
        6 * input_len
    } else {
        6 * input_len - (6 - u32::from(last_position))
    }
}

fn read_input<R: Read>(file: R) -> anyhow::Result<Vec<Waypoint>> {
    let input = io::read_to_string(file).context("file read")?;

    input
        .trim_end()
        .chars()
        .map(Waypoint::parse_char)
        .collect::<Result<Vec<_>, _>>()
        .context("parse")
}
