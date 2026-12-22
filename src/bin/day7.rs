use core::fmt;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Display,
    io::{BufRead, BufReader, Read},
    ops::Add,
};

use anyhow::{Context, anyhow};
use regex::regex;
use z3::{Solver, ast::Real};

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

    let all_locations = subtree_instructions
        .keys()
        .copied()
        .chain(
            subtree_instructions
                .values()
                .flat_map(|inner_instructions| {
                    inner_instructions.iter().flat_map(Instruction::children)
                }),
        )
        .collect::<BTreeSet<&Location>>();

    let variables = all_locations
        .into_iter()
        .map(|location| {
            (
                location,
                (
                    Real::fresh_const(&format!("{}_row", location.name())),
                    Real::fresh_const(&format!("{}_col", location.name())),
                ),
            )
        })
        .collect::<BTreeMap<_, _>>();

    let solver = Solver::new();
    let zero = Real::from_rational(0, 1);
    let two = Real::from_rational(2, 1);
    for (row_var, col_var) in variables.values() {
        solver.assert(row_var.ge(&zero));
        solver.assert(col_var.ge(&zero));
    }

    let instructions_iter = subtree_instructions
        .iter()
        .flat_map(|(location, instructions)| {
            instructions
                .iter()
                .map(move |instruction| (location, instruction))
        });

    for (location, instruction) in instructions_iter {
        let (row_var, col_var) = &variables[location];

        match instruction {
            Instruction::Absolute(coordinate) => {
                solver.assert(row_var.eq(Real::from_rational(coordinate.row.into(), 1)));
                solver.assert(col_var.eq(Real::from_rational(coordinate.col.into(), 1)));
            }

            Instruction::RelativeTo(other, offset) => {
                let (other_row_var, other_col_var) = &variables[other];
                solver.assert(
                    (other_row_var + Real::from_rational(offset.row.into(), 1)).eq(row_var),
                );
                solver.assert(
                    (other_col_var + Real::from_rational(offset.col.into(), 1)).eq(col_var),
                );
            }

            Instruction::Between(a, b) => {
                let (a_row_var, a_col_var) = &variables[a];
                let (b_row_var, b_col_var) = &variables[b];

                solver.assert(((a_row_var + b_row_var) / &two).eq(row_var));
                solver.assert(((a_col_var + b_col_var) / &two).eq(col_var));
            }
        }
    }

    let (x_row_var, x_col_var) = &variables[&start];
    let mut solutions = solver.solutions([x_row_var, x_col_var], false);

    let [x_row, x_col] = solutions.next().expect("must have one solution");
    assert!(solutions.next().is_none(), "More than one solution found");

    let (x_row_numerator, x_row_denominator) =
        x_row.as_rational().expect("solution must be rational");

    let (x_col_numerator, x_col_denominator) =
        x_col.as_rational().expect("solution must be rational");

    assert!(
        x_row_denominator == 1 && x_col_denominator == 1,
        "solution must be integral"
    );

    format!("{},{}", x_row_numerator, x_col_numerator)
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
