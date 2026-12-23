use core::fmt;
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
    fmt::Display,
    io::{BufRead, BufReader, Read},
    ops::Add,
};

use anyhow::{Context, anyhow};
use fearless_simd::{Level, Simd, SimdBase, dispatch, f64x8};
use regex::regex;

#[derive(Debug, Clone, Copy)]
struct Coordinate {
    row: u32,
    col: u32,
}

#[derive(Debug, Clone, Copy)]
struct Offset {
    row: i32,
    col: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Location(String);

#[derive(Debug, Clone)]
enum Instruction {
    Absolute(Coordinate),
    RelativeTo(Location, Offset),
    Between(Location, Location),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatrixVariable<'a> {
    Dependency(&'a Location),
    Target(&'a Location),
}

#[derive(Debug, Clone)]
struct SolutionMatrixBuilder<K, const N: usize> {
    equations: Vec<(BTreeMap<K, f64>, [f64; N])>,
}

#[derive(Debug, Clone)]
struct SIMDMatrix<S: Simd> {
    rows: Vec<Vec<f64x8<S>>>,
}

impl Location {
    pub fn name(&self) -> &str {
        &self.0
    }
}

impl Display for Location {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl Instruction {
    pub fn children(&self) -> impl Iterator<Item = &Location> {
        let (child1, child2) = match self {
            Self::Absolute(_coordinate) => (None, None),
            Self::RelativeTo(other, _offset) => (Some(other), None),
            Self::Between(a, b) => (Some(a), Some(b)),
        };

        child1.into_iter().chain(child2)
    }
}

impl Add<Offset> for Coordinate {
    type Output = Coordinate;

    fn add(self, rhs: Offset) -> Self::Output {
        Coordinate {
            row: self.row.strict_add_signed(rhs.row),
            col: self.col.strict_add_signed(rhs.col),
        }
    }
}

impl<'a> MatrixVariable<'a> {
    pub fn new(location: &'a Location, target: &str) -> Self {
        if location.name() == target {
            Self::Target(location)
        } else {
            Self::Dependency(location)
        }
    }
}

impl PartialOrd for MatrixVariable<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MatrixVariable<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Target(_target1), Self::Target(_target2)) => Ordering::Equal,
            (Self::Target(_target), _other) => Ordering::Greater,
            (_other, Self::Target(_target)) => Ordering::Less,
            (Self::Dependency(a), Self::Dependency(b)) => a.name().cmp(b.name()),
        }
    }
}

impl<K: Clone + Ord, const N: usize> SolutionMatrixBuilder<K, N> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, coefficients: BTreeMap<K, f64>, solutions: [f64; N]) {
        self.equations.push((coefficients, solutions))
    }

    pub fn build(self) -> Vec<Vec<f64>> {
        let all_variables = self.all_variables();
        let variable_indexes = all_variables
            .iter()
            .enumerate()
            .map(|(i, var)| (var, i))
            .collect::<BTreeMap<_, _>>();

        self.equations
            .into_iter()
            .map(|(coefficients, solutions)| {
                // We could do this more idiomatically by just looping over all the variables and
                // doing coefficients.get(variable).unwrap_or(0.0), but this is significantly
                // faster, since we limit our map lookups.
                let mut row = vec![0.0; all_variables.len() + N];
                row[all_variables.len()..all_variables.len() + N].copy_from_slice(&solutions);

                for (coefficient_name, coefficient_value) in &coefficients {
                    let idx = variable_indexes[&coefficient_name];
                    row[idx] = *coefficient_value;
                }

                row
            })
            .collect()
    }

    fn all_variables(&self) -> BTreeSet<K> {
        self.equations
            .iter()
            .flat_map(|(coefficients, _solutions)| coefficients.keys().cloned())
            .collect()
    }
}

impl<K, const N: usize> Default for SolutionMatrixBuilder<K, N> {
    fn default() -> Self {
        Self {
            equations: Vec::default(),
        }
    }
}

impl<S: Simd> SIMDMatrix<S> {
    pub fn new(simd: S, matrix: &[Vec<f64>]) -> anyhow::Result<Self> {
        if let Some(first_row) = matrix.first()
            && matrix.iter().any(|row| row.len() != first_row.len())
        {
            return Err(anyhow!("All matrix rows must be the same length"));
        }

        let rows = matrix
            .iter()
            .map(|row| {
                row.chunks(8)
                    .map(|chunk| {
                        let mut vec = f64x8::splat(simd, f64::MAX);
                        vec.as_mut_slice()[..chunk.len()].copy_from_slice(chunk);

                        vec
                    })
                    .collect()
            })
            .collect();

        Ok(Self { rows })
    }

    pub fn size(&self) -> (usize, usize) {
        (
            self.rows.len(),
            self.rows
                .first()
                .map(|row| {
                    row.iter()
                        .map(|chunk| {
                            chunk
                                .iter()
                                .filter(|x| x.to_bits() != f64::MAX.to_bits())
                                .count()
                        })
                        .sum()
                })
                .unwrap_or(0),
        )
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        let row = &self.rows[i];
        let chunk_idx = j / 8;
        let chunk = &row[chunk_idx];

        chunk[j % 8]
    }

    pub fn set(&mut self, i: usize, j: usize, n: f64) {
        let row = &mut self.rows[i];
        let chunk_idx = j / 8;
        let chunk = &mut row[chunk_idx];

        chunk[j % 8] = n;
    }

    pub fn swap_rows(&mut self, i: usize, j: usize) {
        self.rows.swap(i, j);
    }

    pub fn add_rows_and_multiply_by_constant(&mut self, simd: S, src: usize, dst: usize, n: f64) {
        let multiply_vec = f64x8::splat(simd, n);
        let [src_row, dst_row] = self
            .rows
            .get_disjoint_mut([src, dst])
            .expect("src and dst must be different and in bounds");

        for (src_chunk, dst_chunk) in src_row.iter().zip(dst_row.iter_mut()) {
            *dst_chunk += *src_chunk * multiply_vec;
        }
    }
}

pub fn main() -> anyhow::Result<()> {
    let info = advent_of_code_2026::init!().context("init")?;
    let input = parse_input(&info.file).context("parse input")?;

    advent_of_code_2026::run(&info, &input, part1, part2);

    Ok(())
}

fn part1(instructions: &BTreeMap<Location, Vec<Instruction>>) -> String {
    let target = Location("SHOVEL".to_string());
    let target_pos = locate(instructions, &target).expect("should be able to locate");

    format!("{},{}", target_pos.row, target_pos.col)
}

fn part2(instructions: &BTreeMap<Location, Vec<Instruction>>) -> String {
    let start = Location("X".to_string());
    let subtree_instructions = all_connected_nodes(instructions, &start);

    let instructions_iter = subtree_instructions
        .iter()
        .flat_map(|(location, instructions)| {
            instructions
                .iter()
                .map(move |instruction| (location, instruction))
        });

    let mut matrix_builder = SolutionMatrixBuilder::new();
    for (location, instruction) in instructions_iter {
        let location_key = MatrixVariable::new(location, start.name());

        match instruction {
            Instruction::Absolute(coordinate) => {
                matrix_builder.add(
                    BTreeMap::from([(location_key, 1.0)]),
                    [coordinate.row.into(), coordinate.col.into()],
                );
            }

            Instruction::RelativeTo(other, offset) => {
                debug_assert!(*location != other);
                let other_key = MatrixVariable::new(other, start.name());

                matrix_builder.add(
                    BTreeMap::from([(location_key, 1.0), (other_key, -1.0)]),
                    [offset.row.into(), offset.col.into()],
                );
            }

            Instruction::Between(a, b) => {
                debug_assert!(*location != a);
                debug_assert!(*location != b);
                debug_assert!(a != b);

                let a_key = MatrixVariable::new(a, start.name());
                let b_key = MatrixVariable::new(b, start.name());

                matrix_builder.add(
                    BTreeMap::from([(location_key, 2.0), (a_key, -1.0), (b_key, -1.0)]),
                    [0.0, 0.0],
                );
            }
        }
    }

    let matrix = matrix_builder.build();
    let (row, col) = solve_last_var(matrix).expect("solution must be available");

    format!("{},{}", row, col)
}

fn locate(
    instructions: &BTreeMap<Location, Vec<Instruction>>,
    target: &Location,
) -> anyhow::Result<Coordinate> {
    let location_instructions = instructions
        .get(target)
        .ok_or_else(|| anyhow!("No known instruction for '{target}'"))
        .context("lookup target")?;

    let [instruction] = location_instructions.as_slice() else {
        return Err(anyhow!(
            "locating by recursion requires exactly one instruction per location"
        ));
    };

    match instruction {
        Instruction::Absolute(coordinate) => Ok(*coordinate),
        Instruction::RelativeTo(other, offset) => {
            let other_coordinate = locate(instructions, other).context("locate other")?;

            Ok(other_coordinate + *offset)
        }
        Instruction::Between(a, b) => {
            let a_coordinate = locate(instructions, a).context("locate a")?;
            let b_coordinate = locate(instructions, b).context("locate b")?;
            let midpoint = midpoint(a_coordinate, b_coordinate);

            Ok(midpoint)
        }
    }
}

fn midpoint(a: Coordinate, b: Coordinate) -> Coordinate {
    let row = a.row.strict_add(b.row) / 2;
    let col = a.col.strict_add(b.col) / 2;

    Coordinate { row, col }
}

fn all_connected_nodes<'a>(
    instructions: &'a BTreeMap<Location, Vec<Instruction>>,
    start: &'a Location,
) -> BTreeMap<&'a Location, &'a [Instruction]> {
    let reverse_index = reverse_index(instructions);

    let mut to_visit = Vec::from([start]);
    let mut visited = BTreeSet::new();
    let mut res = BTreeMap::new();

    while let Some(visiting) = to_visit.pop() {
        if !visited.insert(visiting) {
            continue;
        }

        // Walk the reverse index even if we don't know about this item.
        // We still want its parents.
        if let Some(neighbors) = reverse_index.get(visiting) {
            to_visit.extend(neighbors);
        }

        let Some(entry) = instructions.get(visiting) else {
            continue;
        };

        res.insert(visiting, entry.as_slice());
        for instruction in entry {
            to_visit.extend(instruction.children());
        }
    }

    res
}

fn reverse_index(
    instructions: &BTreeMap<Location, Vec<Instruction>>,
) -> BTreeMap<&Location, Vec<&Location>> {
    let mut res = BTreeMap::new();
    let instructions_iter = instructions.iter().flat_map(|(location, instructions)| {
        instructions
            .iter()
            .map(move |instruction| (location, instruction))
    });

    for (location, instruction) in instructions_iter {
        for child in instruction.children() {
            res.entry(child)
                .and_modify(|locations: &mut Vec<&Location>| locations.push(location))
                .or_insert_with(|| vec![location]);
        }
    }

    res
}

fn solve_last_var(matrix: Vec<Vec<f64>>) -> anyhow::Result<(f64, f64)> {
    dispatch!(Level::new(), simd => solve_last_var_simd(simd, matrix))
}

// Adapted version of https://en.wikipedia.org/wiki/Gaussian_elimination#Pseudocode
fn solve_last_var_simd<S: Simd>(simd: S, raw_matrix: Vec<Vec<f64>>) -> anyhow::Result<(f64, f64)> {
    let mut pivot_row = 0;
    let mut pivot_col = 0;

    let mut matrix = SIMDMatrix::new(simd, &raw_matrix).context("convert matrix")?;
    let (rows, cols) = matrix.size();

    while pivot_row < rows && pivot_col < cols.strict_sub(2) {
        let i_max = (pivot_row..rows)
            .max_by_key(|i| {
                // Stupid dumb hack: we're taking the absolute value so comparing the bits here actually
                // sorts properly
                matrix.get(*i, pivot_col).abs().to_bits()
            })
            .expect("pivot row must be less than rows, so we will iterate at least once");

        if matrix.get(i_max, pivot_col).abs() < 0.0001 {
            pivot_col += 1;
            continue;
        }

        matrix.swap_rows(pivot_row, i_max);
        for i in pivot_row + 1..rows {
            let f = matrix.get(i, pivot_col) / matrix.get(pivot_row, pivot_col);

            // if f is zero (and we have _a lot_ of zeroes in our matrix), we can skip all the multiplication
            // we don't use a threshold to make sure we don't lose out on some floating point
            // adjustment
            if f != 0.0 {
                matrix.add_rows_and_multiply_by_constant(simd, pivot_row, i, -f);
                matrix.set(i, pivot_col, 0.0);
            }
        }

        pivot_row += 1;
        pivot_col += 1;
    }

    let x = matrix.get(rows - 1, cols - 3);
    if x.abs() < 0.0001 {
        return Err(anyhow!("No solution found"));
    }

    let x_row = matrix.get(rows - 1, cols - 2);
    let x_col = matrix.get(rows - 1, cols - 1);

    Ok((x_row / x, x_col / x))
}

fn parse_input<R: Read>(file: R) -> anyhow::Result<BTreeMap<Location, Vec<Instruction>>> {
    let buf_read = BufReader::new(file);
    buf_read.lines().try_fold(
        BTreeMap::new(),
        |mut acc, line_res| -> anyhow::Result<BTreeMap<Location, Vec<Instruction>>> {
            let line = line_res?;
            let (location, instruction) = parse_line(&line)?;

            acc.entry(location).or_default().push(instruction);

            Ok(acc)
        },
    )
}

fn parse_line(line: &str) -> anyhow::Result<(Location, Instruction)> {
    parse_absolute(line)
        .or_else(|()| parse_relative(line))
        .or_else(|()| parse_between(line))
        .map_err(|()| anyhow!("Malformed line: '{}'", line))
}

fn parse_absolute(line: &str) -> Result<(Location, Instruction), ()> {
    let pattern = regex!(r#"^([A-Z]+) is at ([0-9]+),([0-9]+)$"#);

    let Some(captures) = pattern.captures(line) else {
        return Err(());
    };

    let location_name = &captures[1];
    let row = captures[2].parse().expect("guaranteed by pattern");
    let col = captures[3].parse().expect("guaranteed by pattern");
    let position = Coordinate { row, col };

    Ok((
        Location(location_name.to_string()),
        Instruction::Absolute(position),
    ))
}

fn parse_relative(line: &str) -> Result<(Location, Instruction), ()> {
    let pattern = regex!(r#"^([A-Z]+) is (?:\+\b)?(-?[0-9]+),(?:\+\b)?(-?[0-9]+) from ([A-Z]+)$"#);
    let Some(captures) = pattern.captures(line) else {
        return Err(());
    };

    let location_name = &captures[1];
    let row = captures[2].parse().expect("guaranteed by pattern");
    let col = captures[3].parse().expect("guaranteed by pattern");
    let end_name = &captures[4];
    let offset = Offset { row, col };

    Ok((
        Location(location_name.to_string()),
        Instruction::RelativeTo(Location(end_name.to_string()), offset),
    ))
}

fn parse_between(line: &str) -> Result<(Location, Instruction), ()> {
    let pattern = regex!(r#"^([A-Z]+) is between ([A-Z]+) and ([A-Z]+)$"#);
    let Some(captures) = pattern.captures(line) else {
        return Err(());
    };

    let location_name = &captures[1];
    let a_name = &captures[2];
    let b_name = &captures[3];

    Ok((
        Location(location_name.to_string()),
        Instruction::Between(Location(a_name.to_string()), Location(b_name.to_string())),
    ))
}
