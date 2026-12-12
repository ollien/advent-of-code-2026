use regex::regex;
use std::{
    array,
    collections::BTreeSet,
    io::{self, Read},
};

use anyhow::{Context, anyhow};

#[derive(Debug, Clone, Copy)]
enum Button {
    Insert(u64),
    Multiply(u64),
    Divide(u64),
    Replace(u64, u64),
    Octal,
    Backspace,
}

#[derive(Debug, Clone, Copy, Default)]
struct DisplayState {
    value: u64,
}

impl DisplayState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn value(&self) -> u64 {
        self.value
    }

    pub fn press(&mut self, button: Button) {
        match button {
            Button::Insert(value) => self.insert_press(value),
            Button::Multiply(value) => self.multiply_press(value),
            Button::Divide(value) => self.divide_press(value),
            Button::Replace(from, to) => self.replace_press(from, to),
            Button::Octal => self.octal_press(),
            Button::Backspace => self.backspace_press(),
        }
    }

    fn insert_press(&mut self, value: u64) {
        self.set_value(self.value * 10 + value);
    }

    fn multiply_press(&mut self, value: u64) {
        self.set_value(self.value * value);
    }

    fn divide_press(&mut self, value: u64) {
        self.set_value(self.value / value);
    }

    fn replace_press(&mut self, from: u64, to: u64) {
        debug_assert!(from < 10);
        debug_assert!(to < 10);

        let digits = [
            self.value % 10,
            (self.value / 10) % 10,
            (self.value / 100) % 10,
            (self.value / 1000) % 10,
        ];

        let replaced: [u64; 4] = array::from_fn(|i| if digits[i] == from { to } else { digits[i] });

        if self.value >= 1000 {
            self.set_value(replaced[0] + replaced[1] * 10 + replaced[2] * 100 + replaced[3] * 1000);
        } else if self.value >= 100 {
            self.set_value(replaced[0] + replaced[1] * 10 + replaced[2] * 100);
        } else if self.value >= 10 {
            self.set_value(replaced[0] + replaced[1] * 10);
        } else {
            self.set_value(replaced[0]);
        }
    }

    fn octal_press(&mut self) {
        let mut res = 0;
        let mut cursor = self.value;
        let mut offset = 0;
        while cursor > 0 {
            res += 10_u64.pow(offset) * (cursor % 8);
            cursor /= 8;
            offset += 1;
        }

        self.set_value(res);
    }

    fn backspace_press(&mut self) {
        self.set_value(self.value / 10);
    }

    fn set_value(&mut self, next_value: u64) {
        if next_value < 10000 {
            self.value = next_value;
        }
    }
}

fn main() -> anyhow::Result<()> {
    let run_info = advent_of_code_2026::init().context("init")?;
    let buttons = parse_input(&run_info.file).context("parse")?;

    advent_of_code_2026::run(run_info, buttons.as_ref(), part1, part2);

    Ok(())
}

fn part1(buttons: &[Button]) -> u64 {
    let mut values = BTreeSet::new();
    expand_part1(buttons, DisplayState::new(), 0, &mut values);

    values.into_iter().sum()
}

fn part2(buttons: &[Button]) -> u64 {
    let mut values = BTreeSet::new();
    expand_part2(buttons, DisplayState::new(), &mut values);

    values.into_iter().sum()
}

fn expand_part1(
    buttons: &[Button],
    display_state: DisplayState,
    path_length: u64,
    values: &mut BTreeSet<u64>,
) {
    if path_length == 3 {
        values.insert(display_state.value());
        return;
    }

    for button in buttons {
        let value = display_state.value();
        values.insert(value);

        let mut next_display_state = display_state;
        next_display_state.press(*button);

        expand_part1(buttons, next_display_state, path_length + 1, values);
    }
}

fn expand_part2(buttons: &[Button], display_state: DisplayState, values: &mut BTreeSet<u64>) {
    for button in buttons {
        let value = display_state.value();
        values.insert(value);

        let mut next_display_state = display_state;
        next_display_state.press(*button);
        if !values.contains(&next_display_state.value()) {
            expand_part2(buttons, next_display_state, values);
        }
    }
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
