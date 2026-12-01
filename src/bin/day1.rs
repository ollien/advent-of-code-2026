use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap},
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
    let mut sorted = numbers.to_vec();
    sorted.sort();
    let mut shifted = sorted[1..].to_vec();
    shifted.push(shifted.last().unwrap() + 1);

    let mut iter = sorted.chunks_exact(S::u32s::LEN);
    let mut shifted_iter = shifted.chunks_exact(S::u32s::LEN);
    let mut heap = BinaryHeap::new();
    let mut last_run = None;
    for (chunk, shifted_chunk) in iter.by_ref().zip(shifted_iter.by_ref()) {
        let vec = S::u32s::from_slice(simd, chunk);
        let shifted_vec = S::u32s::from_slice(simd, shifted_chunk);
        // Build up a mask of all the runs of bits
        //
        // By shifting by one, we generate a mask where a string of 1s means that item appears
        // consecutively
        //
        // If there's only one item, it will be a zero.
        let mut eq_mask = vec.simd_eq(shifted_vec).to_bitmask();
        let mut offset = 0;

        while offset < S::u32s::LEN {
            let count = eq_mask.trailing_ones();
            if count == u32::try_from(S::u32s::LEN - offset).expect("no cpu has a u32 wort of bits")
            {
                last_run = Some(last_run.unwrap_or(0) + count);
            } else if count > 0 {
                let n = chunk[offset];
                let count = last_run.unwrap_or(0) + count + 1;

                heap.push((map(count), n));
                last_run = None;
            } else {
                let count = last_run.unwrap_or(0) + 1;
                heap.push((map(count), vec[offset]));
                last_run = None;
            }

            eq_mask = (eq_mask >> (count + 1)) & 0xFFFF;
            offset += count as usize + 1;
        }
    }

    let remainder = iter.remainder().to_vec();
    if !remainder.is_empty() {
        let first = remainder[0];
        let mut counts = remainder.into_iter().fold(BTreeMap::new(), |mut acc, n| {
            *acc.entry(n).or_insert(0) += 1;

            acc
        });

        if let Some(last_run_count) = last_run {
            *counts.entry(first).or_insert(0) += last_run_count;
        }

        for (n, count) in counts.into_iter() {
            heap.push((map(count), n));
        }
    }

    heap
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
