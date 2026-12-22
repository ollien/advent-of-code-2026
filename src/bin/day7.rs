use core::fmt;
use std::{
    collections::BTreeMap,
    fmt::Display,
    io::{BufRead, BufReader, Read},
    ops::Add,
};

use anyhow::{Context, anyhow};
use regex::regex;

#[derive(Debug, Clone, Copy)]
struct Coordinate {
    row: u64,
    col: u64,
}

#[derive(Debug, Clone, Copy)]
struct Offset {
    row: i64,
    col: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Location(String);

#[derive(Debug, Clone)]
enum Instruction {
    Absolute(Coordinate),
    RelativeTo(Location, Offset),
    Between(Location, Location),
}

impl Display for Location {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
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

    advent_of_code_2026::run(&info, &input, part1, advent_of_code_2026::todo);

    todo!()
}

fn part1(instructions: &BTreeMap<Location, Instruction>) -> String {
    let target = Location("SHOVEL".to_string());
    let target_pos = locate(instructions, &target).expect("should be able to locate");

    format!("{},{}", target_pos.row, target_pos.col)
}

fn locate(
    instructions: &BTreeMap<Location, Instruction>,
    target: &Location,
) -> anyhow::Result<Coordinate> {
    let instruction = instructions
        .get(target)
        .ok_or_else(|| anyhow!("No known instruction for '{target}'"))
        .context("lookup target")?;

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

fn parse_input<R: Read>(file: R) -> anyhow::Result<BTreeMap<Location, Instruction>> {
    let buf_read = BufReader::new(file);
    buf_read
        .lines()
        .map(|line_res| {
            let line = line_res?;

            parse_line(&line)
        })
        .collect()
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
