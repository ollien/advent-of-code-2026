use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap},
    convert,
    io::{self, Read},
    iter,
};

use anyhow::Context;

fn main() -> anyhow::Result<()> {
    let input_file = advent_of_code_2026::init().context("init")?;
    let input = read_input(input_file).context("read input")?;
    part1(&input);
    part2(&input);

    Ok(())
}

fn part1(numbers: &[u32]) {
    let mut freqs = build_heap(numbers, convert::identity);
    let res = iter::from_fn(|| freqs.pop())
        .take(3)
        .map(|pair| pair.1)
        .product::<u32>();

    println!("Part 1: {res}");
}

fn part2(numbers: &[u32]) {
    let mut freqs = build_heap(numbers, Reverse);
    let res = iter::from_fn(|| freqs.pop())
        .take(3)
        .map(|pair| pair.1)
        .product::<u32>();

    println!("Part 2: {res}");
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
