//! Coalition designs for exact and approximate Shapley values.

use std::backtrace::Backtrace;
use std::fmt::{self, Display, Formatter};

use serde::Deserialize;

/// Maximum number of players in a Rocket League roster.
pub(crate) const MAX_PLAYERS: u32 = 6;

/// Number of outcome channels produced by LGPS after collapsing.
pub(crate) const CHANNELS: usize = 3;

/// Reason a coalition design or decomposition failed.
#[derive(Debug)]
enum CoalitionErrorKind {
    /// Player count was outside the supported roster size.
    InvalidPlayerCount { players: u32 },
}

/// Error returned when coalition inputs are invalid.
#[derive(Debug)]
pub(crate) struct CoalitionError {
    kind: CoalitionErrorKind,
    backtrace: Backtrace,
}

impl CoalitionError {
    fn new(kind: CoalitionErrorKind) -> Self {
        Self {
            kind,
            backtrace: Backtrace::capture(),
        }
    }

    fn invalid_player_count(players: u32) -> Self {
        Self::new(CoalitionErrorKind::InvalidPlayerCount { players })
    }
}

impl Display for CoalitionError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match &self.kind {
            CoalitionErrorKind::InvalidPlayerCount { players } => {
                write!(
                    formatter,
                    "player count {players} must be between 1 and {MAX_PLAYERS}"
                )?;
            }
        }

        write!(formatter, "\nbacktrace: {}", self.backtrace)
    }
}

impl std::error::Error for CoalitionError {}

/// Validated number of players in a roster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct PlayerCount(u32);

impl PlayerCount {
    /// Create a player count in the supported roster range.
    ///
    /// # Errors
    ///
    /// Returns [`CoalitionError`] when `players` is zero or exceeds
    /// [`MAX_PLAYERS`].
    pub(crate) fn new(players: u32) -> Result<Self, CoalitionError> {
        if (1..=MAX_PLAYERS).contains(&players) {
            Ok(Self(players))
        } else {
            Err(CoalitionError::invalid_player_count(players))
        }
    }

    /// Return the player count as a `usize`.
    pub(crate) fn as_usize(self) -> usize {
        self.0 as usize
    }

    /// Return the number of coalition masks for this roster.
    pub(crate) fn coalition_count(self) -> usize {
        1usize << self.0
    }
}

impl Display for PlayerCount {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Weighting scheme used to calculate first-order decomposition coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DecompositionMode {
    /// Evaluate every coalition with the Shapley weights.
    #[default]
    Exact,
    /// Evaluate empty, singleton, leave-one-out, and full coalitions, and use
    /// the constrained additive projection over those rows.
    Approximate,
}

impl DecompositionMode {
    /// Return the lowercase protocol name of the mode.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Approximate => "approximate",
        }
    }
}

impl Display for DecompositionMode {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Precomputed first-order decomposition operator for a coalition design.
///
/// The operator has shape `players * masks.len()`. Each row maps coalition
/// values to one player's Shapley contribution:
/// `beta_i = sum_m operator[i, m] * value(mask_m)`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CoalitionDesign {
    players: PlayerCount,
    mode: DecompositionMode,
    masks: Vec<u32>,
    operator: Vec<f64>,
    full_mask: u32,
}

impl CoalitionDesign {
    /// Precompute player contributions in mask order.
    pub(crate) fn new(players: PlayerCount, mode: DecompositionMode) -> Self {
        let count = players.as_usize();
        let size = players.coalition_count();
        let full_mask = (size - 1) as u32;
        let masks = coalition_masks(count, full_mask, mode);
        let operator = decomposition_operator(&masks, count, full_mask);

        Self {
            players,
            mode,
            masks,
            operator,
            full_mask,
        }
    }

    /// Return the number of players in this design.
    pub(crate) fn players(&self) -> PlayerCount {
        self.players
    }

    /// Return the coalition masks needed for inference.
    pub(crate) fn masks(&self) -> &[u32] {
        &self.masks
    }

    /// Return the decomposition mode used to build this design.
    #[cfg(test)]
    pub(crate) fn mode(&self) -> DecompositionMode {
        self.mode
    }

    /// Return the mask containing every player.
    pub(crate) fn full_mask(&self) -> u32 {
        self.full_mask
    }

    /// Return one player's operator row in mask order.
    pub(crate) fn operator_row(&self, player: usize) -> &[f64] {
        let row = player * self.masks.len();
        &self.operator[row..row + self.masks.len()]
    }

    /// Return one operator coefficient for a player and mask position.
    #[cfg(test)]
    pub(crate) fn operator_value(&self, player: usize, mask_index: usize) -> f64 {
        self.operator_row(player)[mask_index]
    }
}

/// Generate sorted, unique coalition masks for a decomposition mode.
fn coalition_masks(count: usize, full_mask: u32, mode: DecompositionMode) -> Vec<u32> {
    match mode {
        DecompositionMode::Exact => (0..=full_mask).collect(),
        DecompositionMode::Approximate => {
            let mut masks = Vec::with_capacity(2 + 2 * count);
            masks.push(0);
            masks.push(full_mask);

            for player in 0..count {
                let bit = 1_u32 << player;
                masks.push(bit);
                masks.push(full_mask ^ bit);
            }

            masks.sort_unstable();
            masks.dedup();
            masks
        }
    }
}

/// Exact Shapley averages over predecessor sizes, then over sets of that size.
/// For sparse designs, average the first and last marginal contributions
/// and split the remaining total equally (endpoint KernelSHAP).
fn decomposition_operator(masks: &[u32], players: usize, full: u32) -> Vec<f64> {
    let n = players as f64;
    let mut operator = Vec::with_capacity(players * masks.len());
    for player in 0..players {
        let bit = 1 << player;
        if masks.len() == full as usize + 1 {
            let mut counts = vec![0_usize; players];
            for &mask in masks {
                if mask & bit == 0 {
                    counts[mask.count_ones() as usize] += 1;
                }
            }
            for &mask in masks {
                let size = (mask & !bit).count_ones() as usize;
                let sign = if mask & bit == 0 { -1.0 } else { 1.0 };
                operator.push(sign / (n * counts[size] as f64));
            }
        } else {
            for &mask in masks {
                let weight = if mask == 0 {
                    -1.0 / n
                } else if mask == full {
                    1.0 / n
                } else {
                    let singleton = mask.count_ones() == 1;
                    let target = if singleton { mask } else { full ^ mask };
                    let own = if target == bit { 1.0 } else { 0.0 };
                    let sign = if singleton { 1.0 } else { -1.0 };
                    sign * 0.5 * (own - 1.0 / n)
                };
                operator.push(weight);
            }
        }
    }
    operator
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "expected {expected}, got {actual}"
        );
    }

    fn design(players: u32, mode: DecompositionMode) -> CoalitionDesign {
        let count = PlayerCount::new(players).expect("valid test player count");
        CoalitionDesign::new(count, mode)
    }

    fn apply(design: &CoalitionDesign, values: &[f64]) -> Vec<f64> {
        let count = design.players().as_usize();
        (0..count)
            .map(|player| {
                design
                    .operator_row(player)
                    .iter()
                    .zip(values)
                    .map(|(coefficient, value)| coefficient * value)
                    .sum()
            })
            .collect()
    }

    #[test]
    fn exact_decomposition_matches_two_player_shapley_weights() {
        let design = design(2, DecompositionMode::Exact);
        assert_eq!(design.masks(), &[0, 1, 2, 3]);
        assert_eq!(design.full_mask(), 3);
        assert_eq!(design.mode(), DecompositionMode::Exact);

        let expected = [[-0.5_f64, 0.5, -0.5, 0.5], [-0.5_f64, -0.5, 0.5, 0.5]];

        for (player, row) in expected.iter().enumerate() {
            for (mask_index, value) in row.iter().enumerate() {
                assert_close(design.operator_value(player, mask_index), *value);
            }
        }
    }

    #[test]
    fn exact_decomposition_recovers_additive_and_shares_interaction_terms() {
        let design = design(3, DecompositionMode::Exact);
        let counts = design.players().coalition_count();
        let mut additive = Vec::with_capacity(counts);

        for mask in 0..counts {
            let mut value = 0.7_f64;

            if mask & 1 != 0 {
                value += 2.0;
            }

            if mask & 2 != 0 {
                value += 5.0;
            }

            if mask & 4 != 0 {
                value -= 1.0;
            }

            additive.push(value);
        }

        let coefficients = apply(&design, &additive);
        assert_close(coefficients[0], 2.0);
        assert_close(coefficients[1], 5.0);
        assert_close(coefficients[2], -1.0);

        let interaction: Vec<f64> = (0..counts)
            .map(|mask| {
                let bits = [
                    if mask & 1 != 0 { 0.5_f64 } else { -0.5_f64 },
                    if mask & 2 != 0 { 0.5_f64 } else { -0.5_f64 },
                    if mask & 4 != 0 { 0.5_f64 } else { -0.5_f64 },
                ];
                bits[0] * bits[1] * bits[2]
            })
            .collect();
        let interaction_coefficients = apply(&design, &interaction);

        for coefficient in interaction_coefficients {
            assert_close(coefficient, 0.25 / 3.0);
        }
    }

    #[test]
    fn exact_coefficients_match_direct_marginal_contrasts() {
        let design = design(3, DecompositionMode::Exact);
        let values: Vec<f64> = (0..8)
            .map(|mask| (mask * mask * mask + 5 * mask) as f64 / 13.0)
            .collect();
        let coefficients = apply(&design, &values);

        for (player, coefficient) in coefficients.iter().enumerate() {
            let bit = 1_usize << player;
            let mut expected = 0.0_f64;

            for context in 0..8_usize {
                if context & bit != 0 {
                    continue;
                }

                let weight = if context.count_ones() == 1 {
                    1.0 / 6.0
                } else {
                    1.0 / 3.0
                };
                expected += weight * (values[context | bit] - values[context]);
            }

            assert_close(*coefficient, expected);
        }
    }

    #[test]
    fn approximate_design_uses_endpoint_masks_and_recovers_additive_functions() {
        for players in 1..=6 {
            let exact = design(players, DecompositionMode::Exact);
            let approximate = design(players, DecompositionMode::Approximate);
            assert_eq!(exact.masks(), &(0..1_u32 << players).collect::<Vec<_>>());
            assert_eq!(approximate.mode(), DecompositionMode::Approximate);

            let full = (1_u32 << players) - 1;
            let mut expected_masks = vec![0, full];

            for player in 0..players {
                let bit = 1_u32 << player;
                expected_masks.push(bit);
                expected_masks.push(full ^ bit);
            }

            expected_masks.sort_unstable();
            expected_masks.dedup();
            assert_eq!(approximate.masks(), expected_masks.as_slice());

            let values: Vec<f64> = approximate
                .masks()
                .iter()
                .map(|&mask| {
                    let mut value = 0.4_f64;

                    for player in 0..players {
                        if mask & (1 << player) != 0 {
                            value += (player as f64 + 1.0) / 10.0;
                        }
                    }

                    value
                })
                .collect();
            let coefficients = apply(&approximate, &values);

            for (player, coefficient) in coefficients.iter().enumerate() {
                assert_close(*coefficient, (player as f64 + 1.0) / 10.0);
            }
        }
    }

    #[test]
    fn exact_gives_each_predecessor_size_equal_weight() {
        let design = design(6, DecompositionMode::Exact);
        for size in 0..6 {
            let mass: f64 = design
                .masks()
                .iter()
                .enumerate()
                .filter(|&(_, &mask)| mask & 1 == 0 && mask.count_ones() == size)
                .map(|(index, _)| -design.operator_value(0, index))
                .sum();
            assert_close(mass, 1.0 / 6.0);
        }
    }

    #[test]
    fn both_modes_allocate_the_full_change() {
        for players in 1..=6 {
            for mode in [DecompositionMode::Exact, DecompositionMode::Approximate] {
                let design = design(players, mode);
                let values: Vec<_> = design
                    .masks()
                    .iter()
                    .map(|&mask| (mask as f64).cos())
                    .collect();
                assert_close(
                    apply(&design, &values).iter().sum(),
                    values[values.len() - 1] - values[0],
                );
            }
        }
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(PlayerCount::new(0).is_err());
        assert!(PlayerCount::new(7).is_err());
        assert_eq!(DecompositionMode::default().as_str(), "exact");
        assert_eq!(DecompositionMode::Approximate.to_string(), "approximate");
    }
}
