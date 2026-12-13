use fearless_simd::{
    Level, Select, Simd, SimdBase, SimdNarrow, SimdWiden, dispatch, u8x64, u16x32,
};
use itertools::Itertools;
use regex::regex;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{BufRead, BufReader, Read},
};

use anyhow::{Context, anyhow};

type VecMatrix<T> = Vec<Vec<T>>;

#[derive(Debug, Clone)]
struct GraphDistances {
    keys: Vec<u16>,
    distance_matrix: VecMatrix<u8>,
}

impl GraphDistances {
    pub fn calculate(graph: &BTreeMap<u16, BTreeSet<u16>>) -> anyhow::Result<Self> {
        let keys = graph.keys().copied().collect::<Vec<_>>();
        let distance_matrix = Self::build_matrix(&keys, graph).context("build matrix")?;

        Ok(Self {
            keys,
            distance_matrix,
        })
    }

    pub fn between(&self, from: u16, to: u16) -> Option<u8> {
        let Ok(from_idx) = self.keys.binary_search(&from) else {
            return None;
        };

        let Ok(to_idx) = self.keys.binary_search(&to) else {
            return None;
        };

        let distance = self.distance_matrix[from_idx][to_idx];
        if distance == u8::MAX {
            None
        } else {
            Some(distance)
        }
    }

    pub fn keys(&self) -> impl Iterator<Item = u16> {
        self.keys.iter().copied()
    }

    fn build_matrix(
        keys: &[u16],
        graph: &BTreeMap<u16, BTreeSet<u16>>,
    ) -> anyhow::Result<VecMatrix<u8>> {
        let mut distance_matrix = Self::init_matrix(keys, graph).context("init matrix")?;
        dispatch!(Level::new(), simd => Self::floyd_warshall_simd(simd, keys, &mut distance_matrix));

        Ok(distance_matrix)
    }

    // TODO: In retrospect, since the only source is a few points, we can probably change this to
    // multiple single-source BFSs
    fn floyd_warshall_simd<S: Simd>(simd: S, keys: &[u16], distance_matrix: &mut VecMatrix<u8>) {
        for (via, _) in keys.iter().enumerate() {
            let via_row = distance_matrix[via].clone();
            let (via_chunks, via_remainder_chunk) = via_row.as_chunks::<64>();

            for (source, _) in keys.iter().enumerate() {
                let source_distance = via_row[source];
                let (source_chunks, source_remainder_chunk) =
                    distance_matrix[source].as_chunks_mut::<64>();

                for (via_chunk, source_chunk) in via_chunks.iter().zip(source_chunks.iter_mut()) {
                    let (via_chunk_vec1, via_chunk_vec2) =
                        Self::widened_chunk_lanes(simd, via_chunk);

                    let (source_chunk_vec1, source_chunk_vec2) =
                        Self::widened_chunk_lanes(simd, source_chunk);

                    let upd_source_chunk_1 = Self::floyd_warshall_row_simd(
                        simd,
                        source_distance,
                        via_chunk_vec1,
                        source_chunk_vec1,
                    );

                    let upd_source_chunk_2 = Self::floyd_warshall_row_simd(
                        simd,
                        source_distance,
                        via_chunk_vec2,
                        source_chunk_vec2,
                    );

                    let narrowed = upd_source_chunk_1.narrow(upd_source_chunk_2);

                    source_chunk.copy_from_slice(narrowed.as_slice());
                }

                let (via_remainder_chunk_vec1, via_remainder_chunk_vec2) =
                    Self::widened_chunk_lanes(simd, via_remainder_chunk);

                let (source_remaidner_chunk_vec1, source_remaidner_chunk_vec2) =
                    Self::widened_chunk_lanes(simd, source_remainder_chunk);

                let upd_remainder_chunk1 = Self::floyd_warshall_row_simd(
                    simd,
                    source_distance,
                    via_remainder_chunk_vec1,
                    source_remaidner_chunk_vec1,
                );

                let upd_remainder_chunk2 = Self::floyd_warshall_row_simd(
                    simd,
                    source_distance,
                    via_remainder_chunk_vec2,
                    source_remaidner_chunk_vec2,
                );

                let narrowed = upd_remainder_chunk1.narrow(upd_remainder_chunk2);

                let source_remainder_chunk_len = source_remainder_chunk.len();
                source_remainder_chunk
                    .copy_from_slice(&narrowed.as_slice()[..source_remainder_chunk_len]);
            }
        }
    }

    fn floyd_warshall_row_simd<S: Simd>(
        simd: S,
        source_distance: u8,
        via_chunk: u16x32<S>,
        source_chunk: u16x32<S>,
    ) -> u16x32<S> {
        let candidate_distances_vec = via_chunk + u16x32::splat(simd, source_distance.into());
        let compare_mask = candidate_distances_vec.simd_lt(source_chunk);

        compare_mask.select(candidate_distances_vec, source_chunk)
    }

    fn widened_chunk_lanes<S: Simd>(simd: S, chunk: &[u8]) -> (u16x32<S>, u16x32<S>) {
        if chunk.len() == 64 {
            let chunk_vec = u8x64::from_slice(simd, chunk);
            chunk_vec.widen()
        } else {
            let padded_chunk: [u8; 64] = Self::pad_chunk(chunk, u8::MAX);
            let chunk_vec = u8x64::from_slice(simd, &padded_chunk);
            chunk_vec.widen()
        }
    }

    fn pad_chunk<T: Copy, const N: usize>(source: &[T], default: T) -> [T; N] {
        let mut res = [default; N];
        res[..source.len()].copy_from_slice(source);

        res
    }

    fn init_matrix(
        keys: &[u16],
        graph: &BTreeMap<u16, BTreeSet<u16>>,
    ) -> anyhow::Result<VecMatrix<u8>> {
        let mut matrix = graph
            .values()
            .map(|neighbors| {
                neighbors
                    .iter()
                    .try_fold(vec![u8::MAX; graph.len()], |mut acc, neighbor| {
                        let idx = keys.binary_search(neighbor).map_err(|_| {
                            anyhow!("malformed graph, neighbor '{}' not in graph", neighbor)
                        })?;

                        acc[idx] = 1;

                        Ok(acc)
                    })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        for (i, row) in matrix.iter_mut().enumerate() {
            row[i] = 0;
        }

        Ok(matrix)
    }
}

fn main() -> anyhow::Result<()> {
    let run_info = advent_of_code_2026::init().context("init")?;
    let input = parse_input(&run_info.file).context("parse input")?;

    advent_of_code_2026::run(&run_info, &input, part1, advent_of_code_2026::todo);

    Ok(())
}

fn part1(input: &BTreeMap<u16, BTreeSet<u16>>) -> u16 {
    let distances = GraphDistances::calculate(input).expect("could not calculate distances");
    let corners = find_corners(input);
    let res = distances
        .keys()
        .filter_map(|key| {
            let corner_distances = corners
                .iter()
                .map(|corner| {
                    distances
                        .between(*corner, key)
                        .expect("known to be in graph")
                })
                .collect::<Vec<_>>();

            (corner_distances.iter().all_equal()).then_some((key, corner_distances[0]))
        })
        .max_by_key(|(_key, distance)| *distance);

    match res {
        Some((middle_key, _distance)) => middle_key,
        None => panic!("no solution found"),
    }
}

fn find_corners(graph: &BTreeMap<u16, BTreeSet<u16>>) -> Vec<u16> {
    graph
        .iter()
        .filter_map(|(key, neighbors)| (neighbors.len() == 2).then_some(*key))
        .collect()
}

fn parse_input<R: Read>(file: R) -> anyhow::Result<BTreeMap<u16, BTreeSet<u16>>> {
    let buf_reader = BufReader::new(file);
    let input_graph = buf_reader
        .lines()
        .map(|line_res| {
            let line = line_res.context("read line")?;
            parse_line(&line).context("parse line")
        })
        .collect::<Result<BTreeMap<_, _>, _>>()
        .context("build input graph")?;

    Ok(complete_graph(&input_graph))
}

fn parse_line(line: &str) -> anyhow::Result<(u16, BTreeSet<u16>)> {
    let pattern = regex!(r#"^([0-9]+)-((?:[0-9]+,)*[0-9]+)$"#);
    let Some(captures) = pattern.captures(line) else {
        return Err(anyhow!("Malformed line: '{}'", line));
    };

    let key = captures[1].parse().expect("guaranteed by pattern");
    let values = captures[2]
        .split(",")
        .map(str::parse)
        .collect::<Result<_, _>>()
        .expect("guaranteed by pattern");

    Ok((key, values))
}

fn complete_graph(graph: &BTreeMap<u16, BTreeSet<u16>>) -> BTreeMap<u16, BTreeSet<u16>> {
    let mut res = graph.clone();
    for (&key, values) in graph.iter() {
        for &value in values {
            res.entry(value)
                .and_modify(|entry| {
                    entry.insert(key);
                })
                .or_insert_with(|| BTreeSet::from([key]));
        }
    }

    res
}
