use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    convert,
    io::{self, Read},
    iter,
};

use anyhow::Context;
use fearless_simd::{Level, Simd, SimdBase, SimdMask, dispatch};

fn main() -> anyhow::Result<()> {
    let input_file = advent_of_code_2026::init().context("init")?;
    let input = read_input(input_file).context("read input")?;
    part1(&input);
    part2(&input);

    Ok(())
}

fn part1(numbers: &[u32]) {
    let mut freqs = build_heap(numbers, convert::identity);
    let iter = iter::from_fn(|| freqs.pop()).map(|pair| pair.1);
    let res = top_3(iter);

    println!("Part 1: {res}");
}

fn part2(numbers: &[u32]) {
    let mut freqs = build_heap(numbers, Reverse);
    let iter = iter::from_fn(|| freqs.pop()).map(|pair| pair.1);
    let res = top_3(iter);

    println!("Part 2: {res}");
}

fn simd_count<S: Simd>(simd: S, numbers: &[u32], compare_to: u32) -> u32 {
    let compare_vec = S::u32s::splat(simd, compare_to);
    let mut iter = numbers.chunks_exact(S::u32s::LEN);
    let count = iter.by_ref().fold(0, |count, chunk| {
        let vec = S::u32s::from_slice(simd, chunk);

        count + compare_vec.simd_eq(vec).to_bitmask().count_ones()
    });

    let remainder_count = iter
        .remainder()
        .iter()
        .copied()
        .filter(|&x| x == compare_to)
        .count();

    count + u32::try_from(remainder_count).expect("there are fewer than u32 items")
}

fn top_3<I: IntoIterator<Item = u32>>(into_iter: I) -> u32 {
    let level = Level::new();

    dispatch!(level, simd => simd_top3(simd, into_iter))
}

fn simd_top3<S: Simd, I: IntoIterator<Item = u32>>(simd: S, into_iter: I) -> u32 {
    let values = into_iter
        .into_iter()
        .take(3)
        .chain(iter::repeat_n(1, S::u32s::LEN - 3))
        .collect::<Vec<_>>();

    let vec = S::u32s::from_slice(simd, &values);
    vec.reduce_product()
}

fn build_heap<F: Fn(u32) -> O, O: Ord>(numbers: &[u32], map: F) -> BinaryHeap<(O, u32)> {
    let level = Level::new();

    dispatch!(level, simd => simd_build_heap(simd, numbers, map))
}

fn simd_build_heap<S: Simd, O: Ord, F: Fn(u32) -> O>(
    simd: S,
    numbers: &[u32],
    map: F,
) -> BinaryHeap<(O, u32)> {
    let mut iter = numbers.chunks_exact(S::u32s::LEN);

    let (maxes, mins) = iter.by_ref().fold(
        (S::u32s::splat(simd, 0), S::u32s::splat(simd, u32::MAX)),
        |(maxes, mins), chunk| {
            let vec = S::u32s::from_slice(simd, chunk);
            (vec.max(maxes), vec.min(mins))
        },
    );

    let (max, min) = iter
        .remainder()
        .iter()
        .copied()
        .fold((maxes.reduce_max(), mins.reduce_min()), |(max, min), n| {
            (max.max(n), min.min(n))
        });

    (min..=max)
        .filter_map(|n| {
            let count = simd_count(simd, numbers, n);
            (count > 0).then_some((map(count), n))
        })
        .collect()
}

fn read_input<R: Read>(read: R) -> anyhow::Result<Vec<u32>> {
    let raw_input = io::read_to_string(read)?;
    let parsed = raw_input
        .trim_end()
        .lines()
        .map(str::parse)
        .collect::<Result<_, _>>()
        .context("parse lines")?;

    Ok(parsed)
}
