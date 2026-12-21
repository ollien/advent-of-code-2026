use core::fmt;
use regex::regex;
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt::Display,
    io::{BufRead, BufReader, Read},
};

use anyhow::{Context, anyhow};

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
enum Node {
    Edge(u16),
    Corner(u16),
    Interior(u16),
}

#[derive(Debug, Clone, Default)]
struct DirectedGraph {
    nodes: BTreeMap<Node, DirectedEdges>,
}

#[derive(Debug, Clone, Default)]
struct DirectedEdges(BTreeMap<Direction, Node>);

#[derive(Debug, Clone)]
struct DirectedGraphBuilder<'a> {
    undirected_adjacencies: &'a BTreeMap<u16, BTreeSet<u16>>,
    building: DirectedGraph,
}

#[derive(Debug, Clone, Copy)]
struct VisitingPair {
    parent: Node,
    a: Visiting,
    b: Visiting,
}

#[derive(Debug, Clone, Copy)]
struct Visiting {
    node: Node,
    from_direction: Direction,
}

impl Direction {
    pub fn opposite(self) -> Self {
        match self {
            Direction::APositive => Direction::ANegative,
            Direction::ANegative => Direction::APositive,
            Direction::BPositive => Direction::BNegative,
            Direction::BNegative => Direction::BPositive,
        }
    }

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

impl Node {
    pub fn new(id: u16, neighbor_count: usize) -> anyhow::Result<Self> {
        match neighbor_count {
            3 => Ok(Self::Edge(id)),
            2 => Ok(Self::Corner(id)),
            4 => Ok(Self::Interior(id)),
            _ => Err(anyhow!("Node cannot have {neighbor_count} neighbors")),
        }
    }

    pub fn num_neighbors(self) -> usize {
        match self {
            Self::Edge(_id) => 3,
            Self::Corner(_iad) => 2,
            Self::Interior(_id) => 4,
        }
    }

    pub fn id(self) -> u16 {
        match self {
            Self::Edge(id) => id,
            Self::Corner(id) => id,
            Self::Interior(id) => id,
        }
    }
}

impl<'a> DirectedGraphBuilder<'a> {
    pub fn new(graph: &'a BTreeMap<u16, BTreeSet<u16>>) -> Self {
        Self {
            undirected_adjacencies: graph,
            building: DirectedGraph {
                nodes: BTreeMap::new(),
            },
        }
    }

    pub fn base_graph(&self) -> &'a BTreeMap<u16, BTreeSet<u16>> {
        self.undirected_adjacencies
    }

    pub fn add_node(&mut self, id: u16) -> anyhow::Result<Node> {
        let neighbors = self
            .undirected_adjacencies
            .get(&id)
            .ok_or_else(|| anyhow!("Node '{id}' is not known"))?;

        let node = Node::new(id, neighbors.len())?;
        self.building.nodes.entry(node).or_default();

        Ok(node)
    }

    pub fn add_edge(
        &mut self,
        node1: Node,
        node2: Node,
        direction: Direction,
    ) -> anyhow::Result<()> {
        self.ensure_adjacent(node1, node2)?;

        let Some(node1_slot) = self.building.nodes.get_mut(&node1) else {
            return Err(anyhow!("unknown 'from' node {}", node1.id()));
        };

        node1_slot.insert(node2, direction)?;

        let Some(node2_slot) = self.building.nodes.get_mut(&node2) else {
            self.building.nodes.remove(&node1);

            return Err(anyhow!("unknown 'to' node {}", node2.id()));
        };

        node2_slot.insert(node1, direction.opposite())?;

        Ok(())
    }

    pub fn complete(self) -> anyhow::Result<DirectedGraph> {
        for (node, edges) in self.building.nodes.iter() {
            if node.num_neighbors() != edges.len() {
                return Err(anyhow!(
                    "Node {} should have {} neighbors, but {} are resolved",
                    node.id(),
                    node.num_neighbors(),
                    edges.len()
                ));
            }
        }

        Ok(self.building)
    }

    fn ensure_adjacent(&self, node1: Node, node2: Node) -> anyhow::Result<()> {
        let Some(node1_neighbors) = self.undirected_adjacencies.get(&node1.id()) else {
            return Err(anyhow!("'from' node {} is not known", node1.id()));
        };

        node1_neighbors
            .iter()
            .find(|id| **id == node2.id())
            .ok_or_else(|| anyhow!("nodes {} and {} are not neighbors", node1.id(), node2.id()))
            .map(|_id| ())
    }
}

impl DirectedEdges {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn insert(&mut self, neighbor: Node, direction: Direction) -> anyhow::Result<()> {
        self.0
            .insert(direction, neighbor)
            .filter(|replacement| *replacement != neighbor)
            .map_or(Ok(()), |replacement| {
                Err(anyhow!(
                    "Adding an edge to {} in {} replaced {}",
                    neighbor.id(),
                    direction,
                    replacement.id()
                ))
            })
    }

    pub fn in_direction(&self, direction: Direction) -> Option<Node> {
        self.0.get(&direction).copied()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&Direction, &Node)> {
        self.0.iter()
    }
}

impl DirectedGraph {
    pub fn get(&self, node: Node) -> Option<&DirectedEdges> {
        self.nodes.get(&node)
    }

    pub fn print_dot(&self) {
        println!("digraph G {{");
        for (node, edges) in self.nodes.iter() {
            for (direction, end) in edges.iter() {
                println!(r#"{} -> {} [label="{}"]"#, node.id(), end.id(), direction);
            }
        }
        println!("}}");
    }
}

fn main() -> anyhow::Result<()> {
    let run_info = advent_of_code_2026::init().context("init")?;
    let input = parse_input(&run_info.file).context("parse input")?;

    advent_of_code_2026::run(&run_info, &input, part1, advent_of_code_2026::todo);

    Ok(())
}

fn part1(input: &BTreeMap<u16, BTreeSet<u16>>) -> u16 {
    let start = input
        .iter()
        .find_map(|(key, neighbors)| (neighbors.len() == 2).then_some(key))
        .expect("input must have at least one corner");

    let mut graph_builder = DirectedGraphBuilder::new(input);
    let start_node = graph_builder
        .add_node(*start)
        .expect("start edge is be known");

    let graph =
        build_directed_graph(start_node, graph_builder).expect("should be able to build graph");
    let middle_node = find_middle(&graph, start_node).expect("should be able to find middle");

    graph.print_dot();

    middle_node.id()
}

fn build_directed_graph<'a>(
    start: Node,
    mut builder: DirectedGraphBuilder<'a>,
) -> anyhow::Result<DirectedGraph> {
    let Node::Corner(_start_id) = start else {
        return Err(anyhow!("Starting node must be corner"));
    };

    let mut start_neighbors = builder
        .base_graph()
        .get(&start.id())
        .ok_or_else(|| anyhow!("Starting node '{} has no known neighbors'", start.id()))
        .context("fetch start neighbors")?
        .iter();

    let start_neighbor1_id = start_neighbors
        .next()
        .expect("start node is corner and must have two neighbors");

    let start_neighbor1 = builder
        .add_node(*start_neighbor1_id)
        .context("add start neighbor 1")?;

    let start_neighbor2_id = start_neighbors
        .next()
        .expect("start node is corner and must have two neighbors");

    let start_neighbor2 = builder
        .add_node(*start_neighbor2_id)
        .context("add start neighbor 2")?;

    // Directions are arbitrary, they just must be perpendicular
    builder
        .add_edge(start, start_neighbor1, Direction::APositive)
        .context("add start neighbor 1 edge")?;
    builder
        .add_edge(start, start_neighbor2, Direction::BPositive)
        .context("add start neighbor 2 edge")?;

    // Same as above, directions must match
    let mut to_visit = VecDeque::from([VisitingPair {
        parent: start,
        a: Visiting {
            node: start_neighbor1,
            from_direction: Direction::APositive,
        },
        b: Visiting {
            node: start_neighbor2,
            from_direction: Direction::BPositive,
        },
    }]);

    let mut visited = BTreeSet::from([start.id(), start_neighbor1.id(), start_neighbor2.id()]);
    while let Some(visiting) = to_visit.pop_front() {
        let visiting1 = visiting.a;
        let visiting2 = visiting.b;

        let visiting1_neighbors = builder
            .base_graph()
            .get(&visiting1.node.id())
            .ok_or_else(|| anyhow!("No known neighbors for node '{}'", visiting1.node.id()))
            .context("visiting1 neighbors")?;

        let visiting2_neighbors = builder
            .base_graph()
            .get(&visiting2.node.id())
            .ok_or_else(|| anyhow!("No known neighbors for node '{}'", visiting2.node.id()))
            .context("visiting2 neighbors")?;

        let common_neighbor_id = {
            let mut common_neighbor_iter = visiting1_neighbors
                .intersection(visiting2_neighbors)
                .filter(|id| **id != visiting.parent.id());

            let common_neighbor_id = common_neighbor_iter
                .next()
                .expect("must have a common neighbor");

            debug_assert!(
                common_neighbor_iter.next().is_none(),
                "must have exactly one common neighbor"
            );

            common_neighbor_id
        };

        let common_neighbor = builder
            .add_node(*common_neighbor_id)
            .context("add common neighbor node")?;

        visited.insert(*common_neighbor_id);

        for (visiting, visiting_neighbors) in [
            (visiting1, visiting1_neighbors),
            (visiting2, visiting2_neighbors),
        ] {
            let common_neighbor_direction = visiting.from_direction.switch_axis();

            builder
                .add_edge(visiting.node, common_neighbor, common_neighbor_direction)
                .context("add visiting edge")?;

            for neighbor_id in visiting_neighbors {
                if !visited.insert(*neighbor_id) {
                    continue;
                }

                let neighbor = builder.add_node(*neighbor_id).context("add neighbor")?;
                builder
                    .add_edge(visiting.node, neighbor, visiting.from_direction)
                    .context("add neighbor edge")?;

                to_visit.push_back(VisitingPair {
                    parent: visiting.node,
                    a: Visiting {
                        node: neighbor,
                        from_direction: visiting.from_direction,
                    },
                    b: Visiting {
                        node: common_neighbor,
                        from_direction: common_neighbor_direction,
                    },
                });
            }
        }
    }

    builder.complete()
}

fn find_middle(graph: &DirectedGraph, start: Node) -> anyhow::Result<Node> {
    let Some(start_edges) = graph.get(start) else {
        return Err(anyhow!("Unknown start node '{}''", start.id()));
    };

    let Some(direction) = start_edges.0.keys().next() else {
        return Err(anyhow!("Start node '{}' has no edges'", start.id()));
    };

    let size = count_steps_to_end(graph, start, *direction).context("count steps")?;
    let mut cursor = start;
    for walk_direction in [*direction, direction.switch_axis()] {
        for _ in 0..size / 2 {
            let edges = graph
                .get(cursor)
                .expect("node must be in graph when we walk");

            let Some(next) = edges.in_direction(walk_direction) else {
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
        let edges = graph
            .get(cursor)
            .expect("node must be in graph when we walk");
        let Some(next) = edges.in_direction(direction) else {
            return Ok(size);
        };

        size += 1;

        cursor = next;
    }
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
