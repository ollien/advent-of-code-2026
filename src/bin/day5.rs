use fearless_simd::{Level, Select, Simd, SimdBase, dispatch, u32x16};
use regex::regex;
use std::{
    array,
    collections::VecDeque,
    io::{self, Read},
    ops::{Mul, Shr},
};

use anyhow::{Context, anyhow};

const MAX_VALUE: u16 = 9999;

#[derive(Debug, Clone, Copy)]
enum Button {
    Insert(u32),
    Multiply(u32),
    Divide(u32),
    Replace(u32, u32),
    Octal,
    Backspace,
}

#[derive(Debug, Clone, Copy)]
struct MagicDiv {
    factor: u32,
    shift: u32,
}

impl MagicDiv {
    pub fn for_divisor(n: u32) -> Self {
        debug_assert!(n > 1);
        debug_assert!(n <= 10);

        const MAX_VALUE_U32: u32 = MAX_VALUE as u32;
        const DIVS: [MagicDiv; 9] = [
            MagicDiv::brute_force(MAX_VALUE_U32, 2),
            MagicDiv::brute_force(MAX_VALUE_U32, 3),
            MagicDiv::brute_force(MAX_VALUE_U32, 4),
            MagicDiv::brute_force(MAX_VALUE_U32, 5),
            MagicDiv::brute_force(MAX_VALUE_U32, 6),
            MagicDiv::brute_force(MAX_VALUE_U32, 7),
            MagicDiv::brute_force(MAX_VALUE_U32, 8),
            MagicDiv::brute_force(MAX_VALUE_U32, 9),
            MagicDiv::brute_force(MAX_VALUE_U32, 10),
        ];

        // n is <= 10 so this won't truncate
        DIVS[(n as usize) - 2]
    }

    pub fn divide<D>(self, dividend: D) -> <D::Output as Shr<u32>>::Output
    where
        D: Mul<u32>,
        D::Output: Shr<u32>,
    {
        (dividend * self.factor) >> self.shift
    }

    // Brute force the smallest possible value for "magic division"; https://alim.me/posts/fastdiv/
    // The technique listed in the article works, but to maintain u32, given our small divisor and bound
    // of 9999, we can brute force a smaller value.
    const fn brute_force(max_value: u32, divisor: u32) -> MagicDiv {
        debug_assert!(divisor > 1);

        let mut shift = 1;
        while shift < 32 {
            if let Some(factor) = Self::check_shift(max_value, divisor, shift) {
                return MagicDiv { factor, shift };
            }

            shift += 1
        }

        panic!("no magic divisor possible");
    }

    const fn check_shift(max_value: u32, divisor: u32, shift: u32) -> Option<u32> {
        let candidate = (1_u32 << shift).div_ceil(divisor);

        // Check if this candidate works for all value in the range we want
        let mut n = 0;
        while n <= max_value {
            // Unfortunately due to our use of the Mul trait we can't reuse divide() :(
            if (n * candidate) >> shift != n / divisor {
                return None;
            }

            n += 1;
        }

        Some(candidate)
    }
}

#[derive(Debug, Clone, Copy)]
struct Visit {
    value: u32,
    num_pushes: usize,
}

fn main() -> anyhow::Result<()> {
    let run_info = advent_of_code_2026::init().context("init")?;
    let buttons = parse_input(&run_info.file).context("parse")?;

    advent_of_code_2026::run(run_info, buttons.as_ref(), part1, part2);

    Ok(())
}

fn part1(buttons: &[Button]) -> usize {
    dispatch!(Level::new(), simd => solve_simd(simd, buttons, Some(3)))
}

fn part2(buttons: &[Button]) -> usize {
    dispatch!(Level::new(), simd => solve_simd(simd, buttons, None))
}

fn solve_simd<S: Simd>(simd: S, buttons: &[Button], max_depth: Option<usize>) -> usize {
    let mut seen_values = [false; MAX_VALUE as usize + 1];
    let mut to_visit = VecDeque::from([Visit {
        value: 0,
        num_pushes: 0,
    }]);

    while !to_visit.is_empty() {
        let chunk_size = to_visit.len().min(16);

        let visit_scratch: [Option<Visit>; 16] = {
            let mut chunk_iter = to_visit.drain(..chunk_size);
            array::from_fn(|_| chunk_iter.next())
        };

        let visits = visit_scratch.iter().filter_map(|maybe_visit| {
            maybe_visit.filter(|visit| {
                max_depth
                    .map(|depth| visit.num_pushes < depth)
                    .unwrap_or(true)
            })
        });

        // This can't be zipped really because we want it to be convertible to a slice, but their
        // indexes are 1:1 with each other.
        let mut num_pushes = [0_usize; 16];
        let mut chunk = [0_u32; 16];
        for (i, visit) in visits.enumerate() {
            debug_assert!(visit.value <= MAX_VALUE.into());
            // This won't truncate because value must be < 10k by the press contract
            seen_values[visit.value as usize] = true;
            chunk[i] = visit.value;
            num_pushes[i] = visit.num_pushes;
        }

        let chunk_vec = u32x16::from_slice(simd, &chunk);
        for button in buttons {
            let out_vec = press_simd(simd, chunk_vec, *button);
            for (i, value) in out_vec.into_iter().enumerate().take(chunk_size) {
                debug_assert!(value <= MAX_VALUE.into());
                // This won't truncate because value must be < 10k by the press contract
                let seen_value_entry = &mut seen_values[value as usize];
                if !*seen_value_entry {
                    *seen_value_entry = true;
                    to_visit.push_back(Visit {
                        value,
                        num_pushes: num_pushes[i] + 1,
                    });
                }
            }
        }
    }

    seen_values
        .into_iter()
        .enumerate()
        .filter_map(|(idx, seen)| seen.then_some(idx))
        .sum()
}

fn press_simd<S: Simd>(simd: S, vec: u32x16<S>, button: Button) -> u32x16<S> {
    let res: u32x16<S> = match button {
        Button::Insert(value) => press_insert_simd(vec, value),
        Button::Multiply(value) => press_multiply_simd(vec, value),
        Button::Divide(value) => press_divide_simd(vec, value),
        Button::Replace(from, to) => press_replace_simd(simd, vec, from, to),
        Button::Octal => press_octal_simd(simd, vec),
        Button::Backspace => press_backspace_simd(vec),
    };

    let safety_mask = res.simd_gt(u32::from(MAX_VALUE));
    safety_mask.select(vec, res)
}

fn press_insert_simd<S: Simd>(vec: u32x16<S>, value: u32) -> u32x16<S> {
    vec * 10 + value
}

fn press_multiply_simd<S: Simd>(vec: u32x16<S>, value: u32) -> u32x16<S> {
    vec * value
}

fn press_divide_simd<S: Simd>(vec: u32x16<S>, value: u32) -> u32x16<S> {
    debug_assert!(value != 0);
    debug_assert!(value <= 10);
    if value == 1 {
        return vec;
    }

    let magic_div = MagicDiv::for_divisor(value);
    magic_div.divide(vec)
}

fn press_backspace_simd<S: Simd>(vec: u32x16<S>) -> u32x16<S> {
    let magic_div = MagicDiv::for_divisor(10);
    magic_div.divide(vec)
}

fn press_octal_simd<S: Simd>(simd: S, vec: u32x16<S>) -> u32x16<S> {
    let max_value = *vec.as_slice().iter().max().expect("slice has length 16");

    let mut res = u32x16::splat(simd, 0);
    let mut cursors = vec;
    let mut max_cursor = max_value;
    let mut offset = 0;
    while max_cursor > 0 {
        res += 10_u32.pow(offset) * (cursors & 7);

        // Divide by 8
        cursors >>= 3;

        max_cursor /= 8;
        offset += 1;
    }

    res
}

fn press_replace_simd<S: Simd>(simd: S, vec: u32x16<S>, from: u32, to: u32) -> u32x16<S> {
    debug_assert!(from < 10);
    debug_assert!(to < 10);

    let magic_div = MagicDiv::for_divisor(10);
    // Best shown with an example: we want to whittle off each place of the number
    // q0 = 1234
    // q1 = 123
    // q2 = 12
    // q3 = 1
    let q0 = vec;
    let q1 = magic_div.divide(q0);
    let q2 = magic_div.divide(q1);
    let q3 = magic_div.divide(q2);

    // Then we can use qn to rebuild the digits one by one, by subtracting off the other digit
    // digit_vecs[0] = 1234 - 10 * 123 = 4
    // digit_vecs[1] = 123 - 10 * 12 = 3
    // digit_vecs[2] = 12 - 10 * 1 = 2
    // digit_vecs[3] = 1
    let digit_vecs = [q0 - 10 * q1, q1 - 10 * q2, q2 - 10 * q3, q3];
    let replaced_vecs: [u32x16<S>; 4] =
        array::from_fn(|i| replace_digit_simd(simd, digit_vecs[i], from, to));

    let recombined_vecs = [
        replaced_vecs[0],
        replaced_vecs[1] * 10 + replaced_vecs[0],
        replaced_vecs[2] * 100 + replaced_vecs[1] * 10 + replaced_vecs[0],
        replaced_vecs[3] * 1000 + replaced_vecs[2] * 100 + replaced_vecs[1] * 10 + replaced_vecs[0],
    ];

    let mut output = recombined_vecs[0];
    let two_digits_allowed = vec.simd_ge(10);
    let three_digits_allowed = vec.simd_ge(100);
    let four_digits_allowed = vec.simd_ge(1000);

    // We only take from recombined_digits if the digit was allowed in that order of magnitude (i.e.
    // we don't want a 0 replacement to replace a zero)
    output = two_digits_allowed.select(recombined_vecs[1], output);
    output = three_digits_allowed.select(recombined_vecs[2], output);
    output = four_digits_allowed.select(recombined_vecs[3], output);

    output
}

fn replace_digit_simd<S: Simd>(simd: S, digits: u32x16<S>, from: u32, to: u32) -> u32x16<S> {
    let from_vec = u32x16::splat(simd, from);
    let to_vec = u32x16::splat(simd, to);
    let eq_from_vec = digits.simd_eq(from_vec);

    eq_from_vec.select(to_vec, digits)
}

fn parse_input<R: Read>(file: R) -> anyhow::Result<Vec<Button>> {
    let input = io::read_to_string(file).context("read input")?;
    input.trim_end().split(" ").map(parse_button).collect()
}

fn parse_button(button: &str) -> anyhow::Result<Button> {
    let insert_pattern = regex!(r#"^\[([0-9])\]$"#);
    let multiply_pattern = regex!(r#"^\[\*([0-9])\]$"#);
    let divide_pattern = regex!(r#"^\[/([0-9])\]$"#);
    let replace_pattern = regex!(r#"^\[([0-9])->([0-9])\]$"#);

    if let Some(insert_groups) = insert_pattern.captures(button) {
        let n = insert_groups[1].parse().expect("pattern enforces integer");

        Ok(Button::Insert(n))
    } else if let Some(multiply_groups) = multiply_pattern.captures(button) {
        let n = multiply_groups[1]
            .parse()
            .expect("pattern enforces integer");

        Ok(Button::Multiply(n))
    } else if let Some(divide_groups) = divide_pattern.captures(button) {
        let n = divide_groups[1].parse().expect("pattern enforces integer");

        Ok(Button::Divide(n))
    } else if let Some(replace_groups) = replace_pattern.captures(button) {
        let from = replace_groups[1].parse().expect("pattern enforces integer");
        let to = replace_groups[2].parse().expect("pattern enforces integer");

        Ok(Button::Replace(from, to))
    } else if button == "[oct]" {
        Ok(Button::Octal)
    } else if button == "[bksp]" {
        Ok(Button::Backspace)
    } else {
        Err(anyhow!("unknown button '{}'", button))
    }
}
