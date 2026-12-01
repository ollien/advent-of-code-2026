use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap},
    convert,
    io::{self, Read},
    iter,
};

use anyhow::Context;
use fearless_simd::{Level, Simd, SimdBase, dispatch};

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
    numbers
        .iter()
        .fold(BTreeMap::new(), |mut acc, &n| {
            *acc.entry(n).or_insert(0) += 1;

            acc
        })
        .into_iter()
        .map(|(n, count)| (map(count), n))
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
