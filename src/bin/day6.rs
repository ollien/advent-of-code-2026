use core::fmt;
use fearless_simd::{Level, Simd, SimdBase, dispatch, u16x32};
use regex::regex;
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt::Display,
    io::{BufRead, BufReader, Read},
};
use strum::IntoEnumIterator;

use anyhow::{Context, anyhow};

const NODE_1_LOCATION: (i64, i64) = (47, 30);
const NODE_2_LOCATION: (i64, i64) = (29, 59);
const NODE_3_LOCATION: (i64, i64) = (56, 35);

// A direction is arbitrary; we don't technically know which is which, but we do know when we turn
// 90 degrees
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Direction {
    APositive,
    ANegative,
    BPositive,
    BNegative,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Node {
    id: u16,
    row: usize,
    col: usize,
}

#[derive(Debug, Clone, Default)]
struct DirectedGraph {
    nodes: Vec<Vec<Node>>,
}

#[derive(Debug, Clone, Default)]
struct DirectedEdges {
    a_positive: Option<Node>,
    a_negative: Option<Node>,
    b_positive: Option<Node>,
    b_negative: Option<Node>,
}

#[derive(Debug, Clone, Copy, strum::EnumIter)]
enum Transformation {
    Identity,
    FlipAlongA,
    FlipAlongB,
    Rotate90,
    Rotate180,
    Rotate270,
    FlipDiagonal,
    FlipAntiDiagonal,
}

impl Direction {
    pub fn switch_axis(self) -> Self {
        match self {
            Direction::APositive => Direction::BPositive,
            Direction::BPositive => Direction::APositive,
            Direction::ANegative => Direction::BNegative,
            Direction::BNegative => Direction::ANegative,
        }
    }
}

impl Display for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::APositive => write!(f, "A+"),
            Self::ANegative => write!(f, "A-"),
            Self::BPositive => write!(f, "B+"),
            Self::BNegative => write!(f, "B-"),
        }
    }
}

impl DirectedEdges {
    pub fn in_direction(&self, direction: Direction) -> Option<Node> {
        match direction {
            Direction::APositive => self.a_positive,
            Direction::ANegative => self.a_negative,
            Direction::BPositive => self.b_positive,
            Direction::BNegative => self.b_negative,
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (Direction, Node)> {
        [
            (Direction::APositive, self.a_positive),
            (Direction::ANegative, self.a_negative),
            (Direction::BPositive, self.b_positive),
            (Direction::BNegative, self.b_negative),
        ]
        .into_iter()
        .filter_map(|(direction, maybe_node)| maybe_node.map(|node| (direction, node)))
    }
}

impl DirectedGraph {
    pub fn new(rows: &[Vec<u16>]) -> anyhow::Result<Self> {
        if rows.iter().any(|row| row.len() != rows.len()) {
            return Err(anyhow!("Graph must be square"));
        }

        let nodes = rows
            .iter()
            .enumerate()
            .map(|(row_idx, row)| {
                row.iter()
                    .enumerate()
                    .map(|(col_idx, id)| Node {
                        id: *id,
                        row: row_idx,
                        col: col_idx,
                    })
                    .collect()
            })
            .collect();

        Ok(Self { nodes })
    }
    pub fn get(&self, node: Node) -> DirectedEdges {
        let above = if node.row == 0 {
            None
        } else {
            self.nodes
                .get(node.row - 1)
                .and_then(|row| row.get(node.col))
        };

        let below = self
            .nodes
            .get(node.row + 1)
            .and_then(|row| row.get(node.col));

        let left = if node.col == 0 {
            None
        } else {
            self.nodes
                .get(node.row)
                .and_then(|row| row.get(node.col - 1))
        };

        let right = self
            .nodes
            .get(node.row)
            .and_then(|row| row.get(node.col + 1));

        DirectedEdges {
            a_positive: right.copied(),
            a_negative: left.copied(),
            b_positive: below.copied(),
            b_negative: above.copied(),
        }
    }

    pub fn node_for_id(&self, id: u16) -> Option<Node> {
        self.nodes
            .iter()
            .find_map(|row| row.iter().copied().find(|node| node.id == id))
    }
}

impl Transformation {
    pub fn transform(self, (a, b): (i64, i64)) -> (i64, i64) {
        match self {
            Self::Identity => (a, b),
            Self::FlipAlongA => (a, -b),
            Self::FlipAlongB => (-a, b),
            Self::Rotate90 => (-b, a),
            Self::Rotate180 => (-a, -b),
            Self::Rotate270 => (b, -a),
            Self::FlipDiagonal => (b, a),
            Self::FlipAntiDiagonal => (-b, -a),
        }
    }
}

fn main() -> anyhow::Result<()> {
    let run_info = advent_of_code_2026::init().context("init")?;
    let input = parse_input(&run_info.file).context("parse input")?;

    advent_of_code_2026::run(&run_info, &input, part1, part2);

    Ok(())
}

fn part1(input: &BTreeMap<u16, BTreeSet<u16>>) -> u16 {
    let start = input
        .iter()
        .find_map(|(key, neighbors)| (neighbors.len() == 2).then_some(key))
        .expect("input must have at least one corner");

    let graph = build_directed_graph(input, *start).expect("should be able to build graph");

    let start_node = graph
        .node_for_id(*start)
        .expect("start node should be in graph");

    let middle_node = find_middle(&graph, start_node).expect("should be able to find middle");

    middle_node.id
}

fn part2(input: &BTreeMap<u16, BTreeSet<u16>>) -> String {
    let start = input
        .iter()
        .find_map(|(key, neighbors)| (neighbors.len() == 2).then_some(key))
        .expect("input must have at least one corner");

    let graph = build_directed_graph(input, *start).expect("should be able to build graph");

    let transform = determine_part2_transform(&graph)
        .expect("input must have valid tranformation to coordinates");

    let node1 = graph.node_for_id(1).expect("2026 must be in input");
    let node2026 = graph.node_for_id(2026).expect("2026 must be in input");
    let displacement = shortest_displacement_between(&graph, node1, node2026)
        .expect("path must exist between 1 and 2026");

    let transformed_displacement = transform.transform(displacement);
    let position2026 = (
        NODE_1_LOCATION.0 + transformed_displacement.0,
        NODE_1_LOCATION.1 + transformed_displacement.1,
    );

    format!("{},{}", position2026.0, position2026.1)
}

fn build_directed_graph(
    graph: &BTreeMap<u16, BTreeSet<u16>>,
    start: u16,
) -> anyhow::Result<DirectedGraph> {
    let level = Level::new();
    dispatch!(level, simd => build_directed_graph_simd(simd, graph, start))
}

fn build_directed_graph_simd<S: Simd>(
    simd: S,
    graph: &BTreeMap<u16, BTreeSet<u16>>,
    start: u16,
) -> anyhow::Result<DirectedGraph> {
    let edge = trace_edge(graph, start).context("trace edge")?;
    debug_assert!(edge.len() < 64, "solution assumes we can use two u16x32s");

    let edge_len = edge.len();

    let mut rows = vec![vec![0; edge_len]; edge_len.strict_add(1)];

    // Zero row is used for convenience when we xor rows
    rows[0] = vec![0; edge_len];
    rows[1] = edge;

    // Poor man's .windows(3) so we can mutate
    for chunk_idx in 0..edge_len.strict_add(1).saturating_sub(2) {
        let [row1, row2, out_row] = rows
            .get_disjoint_mut([chunk_idx, chunk_idx + 1, chunk_idx + 2])
            .expect("iterating in windows of 3 must have 3 elements");

        let mut known_neighbors = vec![0; edge_len];
        let mut all_neighbors = vec![0; edge_len];
        for (i, (row1_item, row2_item)) in row1.iter().zip(row2.iter()).enumerate() {
            for neighbor in &graph[row2_item] {
                all_neighbors[i] ^= neighbor;
            }

            known_neighbors[i] = *row1_item;
            if i > 0
                && let Some(neighbor_before) = row2.get(i - 1)
            {
                known_neighbors[i] ^= neighbor_before;
            }

            if let Some(neighbor_after) = row2.get(i + 1) {
                known_neighbors[i] ^= neighbor_after;
            }
        }

        let resolve_neighbors_iter = all_neighbors
            .chunks(32)
            .zip(known_neighbors.chunks(32))
            .enumerate();

        for (i, (all_neighbors_chunk, known_neighbors_chunk)) in resolve_neighbors_iter {
            let all_neighbors_chunk_vec = build_chunk_vec(simd, all_neighbors_chunk);
            let known_neighbors_chunk_vec = build_chunk_vec(simd, known_neighbors_chunk);

            // After finding all the "known" neighbors, and all the neighbors total, whichever is
            // missing must be the neighbor we don't have yet.
            let resolved = all_neighbors_chunk_vec ^ known_neighbors_chunk_vec;
            for (resolved_idx, resolved) in resolved.iter().enumerate() {
                let out_idx = (i * 32) + resolved_idx;
                if out_idx >= edge_len {
                    break;
                }

                out_row[out_idx] = *resolved;
            }
        }
    }

    DirectedGraph::new(&rows[1..]).context("complete graph")
}

fn build_chunk_vec<S: Simd>(simd: S, chunk: &[u16]) -> u16x32<S> {
    let mut vec = u16x32::splat(simd, 0);
    vec.as_mut_slice()[..chunk.len()].copy_from_slice(chunk);

    vec
}

fn trace_edge(graph: &BTreeMap<u16, BTreeSet<u16>>, start: u16) -> anyhow::Result<Vec<u16>> {
    let Some(start_neighbors) = graph.get(&start) else {
        return Err(anyhow!("Starting node must be in graph"));
    };

    if start_neighbors.len() != 2 {
        return Err(anyhow!("Starting node must be corner"));
    }

    let mut cursor = start;
    let mut res = Vec::new();
    let mut visited = BTreeSet::new();
    loop {
        res.push(cursor);
        visited.insert(cursor);

        let neighbors = &graph[&cursor];
        if cursor != start && neighbors.len() == 2 {
            return Ok(res);
        }

        cursor = neighbors
            .iter()
            .find(|neighbor| graph[neighbor].len() < 4 && !visited.contains(neighbor))
            .copied()
            .expect("must have neighbor with < 4 entries when walking edge");
    }
}

fn find_middle(graph: &DirectedGraph, start: Node) -> anyhow::Result<Node> {
    let start_edges = graph.get(start);

    let Some((direction, _neighbor)) = start_edges.iter().next() else {
        return Err(anyhow!("Start node '{}' has no edges'", start.id));
    };

    let size = count_steps_to_end(graph, start, direction).context("count steps")?;
    let mut cursor = start;
    for walk_direction in [direction, direction.switch_axis()] {
        for _ in 0..size / 2 {
            let Some(next) = graph.get(cursor).in_direction(walk_direction) else {
                return Err(anyhow!(
                    "Could not resolve middle before hitting size/2 ({})",
                    size / 2
                ));
            };

            cursor = next;
        }
    }

    Ok(cursor)
}

fn count_steps_to_end(
    graph: &DirectedGraph,
    start: Node,
    direction: Direction,
) -> anyhow::Result<usize> {
    let mut cursor = start;
    let mut size = 0;
    loop {
        let Some(next) = graph.get(cursor).in_direction(direction) else {
            return Ok(size);
        };

        size += 1;

        cursor = next;
    }
}

fn determine_part2_transform(graph: &DirectedGraph) -> anyhow::Result<Transformation> {
    let node1 = graph.node_for_id(1).expect("node 1 must be in input");
    let node2 = graph.node_for_id(2).expect("node 2 must be in input");
    let node3 = graph.node_for_id(3).expect("node 3 must be in input");

    let node1_node2_displacement = shortest_displacement_between(graph, node1, node2)
        .expect("nodes 1 and 2 must be connected");

    let node1_node3_displacement = shortest_displacement_between(graph, node1, node3)
        .expect("nodes 1 and 3 must be connected");

    let node2_node3_displacement = shortest_displacement_between(graph, node2, node3)
        .expect("nodes 2 and 3 must be connected");

    let expected_node1_node2_displacement = displacement(NODE_1_LOCATION, NODE_2_LOCATION);
    let expected_node1_node3_displacement = displacement(NODE_1_LOCATION, NODE_3_LOCATION);
    let expected_node2_node3_displacement = displacement(NODE_2_LOCATION, NODE_3_LOCATION);

    for transformation in Transformation::iter() {
        let transformed_1_to_2 = transformation.transform(node1_node2_displacement);
        let transformed_1_to_3 = transformation.transform(node1_node3_displacement);
        let transformed_2_to_3 = transformation.transform(node2_node3_displacement);

        if transformed_1_to_2 == expected_node1_node2_displacement
            && transformed_1_to_3 == expected_node1_node3_displacement
            && transformed_2_to_3 == expected_node2_node3_displacement
        {
            return Ok(transformation);
        }
    }

    Err(anyhow!("no possible transformation"))
}

fn shortest_displacement_between(
    graph: &DirectedGraph,
    start: Node,
    end: Node,
) -> Option<(i64, i64)> {
    let mut to_visit = VecDeque::from([(start, (0, 0))]);
    let mut visited = BTreeSet::new();
    while let Some((visiting, (a_distance, b_distance))) = to_visit.pop_front() {
        if visiting == end {
            return Some((a_distance, b_distance));
        }

        for (direction, neighbor) in graph.get(visiting).iter() {
            if !visited.insert(neighbor) {
                continue;
            }

            let new_distance = match direction {
                Direction::APositive => (a_distance + 1, b_distance),
                Direction::ANegative => (a_distance - 1, b_distance),
                Direction::BPositive => (a_distance, b_distance + 1),
                Direction::BNegative => (a_distance, b_distance - 1),
            };

            to_visit.push_back((neighbor, new_distance));
        }
    }

    None
}

fn displacement(coords1: (i64, i64), coords2: (i64, i64)) -> (i64, i64) {
    (coords2.0 - coords1.0, coords2.1 - coords1.1)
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
