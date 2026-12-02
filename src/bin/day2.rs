use std::{
    collections::BTreeMap,
    io::{self, Read},
};

use anyhow::{Context, anyhow};

#[derive(Debug, Clone, Copy, Eq, PartialEq, PartialOrd, Ord)]
enum Waypoint {
    Red = 0,
    Orange = 1,
    Yellow = 2,
    Green = 3,
    Blue = 4,
    Violet = 5,
}

impl Waypoint {
    pub fn parse_char(s: char) -> anyhow::Result<Self> {
        match s {
            'r' => Ok(Self::Red),
            'o' => Ok(Self::Orange),
            'y' => Ok(Self::Yellow),
            'g' => Ok(Self::Green),
            'b' => Ok(Self::Blue),
            'v' => Ok(Self::Violet),
            _ => Err(anyhow!("invalid waypoint '{s}'")),
        }
    }

    pub const fn count() -> u32 {
        6
    }

    pub fn distance_from(self, other: Self) -> u32 {
        const { assert!(Self::count() < i32::MAX.cast_unsigned()) };

        let hop_rel_distance = (other as i32) - (self as i32);
        let signed_count = i32::try_from(Self::count()).expect("asserted const");

        let distance = if hop_rel_distance <= 0 {
            hop_rel_distance + signed_count
        } else {
            hop_rel_distance % signed_count
        };

        distance
            .try_into()
            .expect("in range from const assert, addition and mod give max of Self::count()")
    }
}

struct UnorderedWaypoints(BTreeMap<Waypoint, u32>);

impl UnorderedWaypoints {
    pub fn new<I: IntoIterator<Item = Waypoint>>(waypoints: I) -> Self {
        let counts = waypoints
            .into_iter()
            .fold(BTreeMap::new(), |mut acc, waypoint| {
                *acc.entry(waypoint).or_insert(0) += 1;

                acc
            });

        Self(counts)
    }

    pub fn pop_furthest(&mut self, from: Waypoint) -> Option<Waypoint> {
        let res = self
            .0
            .iter()
            .filter(|(_key, count)| **count > 0)
            .max_by_key(|(key, _count)| from.distance_from(**key))
            .map(|(key, _count)| *key);

        if let Some(key) = res {
            self.0.entry(key).and_modify(|n| *n = n.strict_sub(1));
        }

        res
    }
}

fn main() -> anyhow::Result<()> {
    let input_file = advent_of_code_2026::init().context("open input")?;
    let input = read_input(&input_file).context("read input")?;

    println!("Part 1: {}", part1(&input));
    println!("Part 2: {}", part2(&input));

    Ok(())
}

fn part1(input: &[Waypoint]) -> u32 {
    let (distance, _) = input
        .iter()
        .fold((0, Waypoint::Red), |(distance, pos), &waypoint| {
            (distance + pos.distance_from(waypoint), waypoint)
        });

    distance
}

fn part2(input: &[Waypoint]) -> u32 {
    let mut remaining_waypoints = UnorderedWaypoints::new(input.iter().copied());

    let mut distance = 0;
    let mut pos = Waypoint::Red;
    while let Some(next) = remaining_waypoints.pop_furthest(pos) {
        distance += pos.distance_from(next);
        pos = next;
    }

    distance
}

fn read_input<R: Read>(file: R) -> anyhow::Result<Vec<Waypoint>> {
    let input = io::read_to_string(file).context("file read")?;

    input
        .trim_end()
        .chars()
        .map(Waypoint::parse_char)
        .collect::<Result<Vec<_>, _>>()
        .context("parse")
}
