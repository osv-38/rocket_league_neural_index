//! Frame interval preparation and RLNI aggregation.
//!
//! This module turns frame timing columns into segment boundaries and elapsed
//! seconds. It also accumulates LGPS coalition predictions into Shapley
//! contributions, goal contributions, frame
//! changes, and player scores.

use std::backtrace::Backtrace;
use std::fmt::{self, Display, Formatter};

use crate::coalitions::{CHANNELS, CoalitionDesign};

/// Number of goal-rate channels used for team goal contributions.
const GOAL_CHANNELS: usize = 2;

/// Reason a scoring calculation failed.
#[derive(Debug)]
enum ScoringErrorKind {
    /// Horizon was finite but not positive, or was not finite.
    InvalidHorizon { horizon: f64 },
    /// Source frequency was not finite and positive.
    InvalidSourceHz { source_hz: f64 },
    /// Sample rate was outside `(0, source_hz]`.
    InvalidSampleRate { sample_rate: f64, source_hz: f64 },
    /// A column did not have the frame count length.
    MismatchedLength {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Team index was neither zero nor one.
    InvalidTeam { value: u8 },
    /// Team list length did not match the player count.
    InvalidTeamCount { players: usize, teams: usize },
    /// Frame index pointed outside the roster frame range.
    InvalidFrameIndex { frame: usize, count: usize },
    /// Prediction array length did not match the plan.
    InvalidPredictionLength { expected: usize, actual: usize },
    /// Boundary predictions were submitted more than once.
    BoundaryAlreadySubmitted,
    /// Boundary predictions were missing at finish time.
    MissingBoundary,
    /// The full coalition mask was absent from the needed masks.
    MissingFullCoalition { mask: u32 },
    /// Segment numbering exceeded the signed 64-bit range.
    SegmentOverflow { offset: i64 },
}

/// Error returned when scoring inputs are invalid.
#[derive(Debug)]
pub(crate) struct ScoringError {
    kind: ScoringErrorKind,
    backtrace: Backtrace,
}

impl ScoringError {
    fn new(kind: ScoringErrorKind) -> Self {
        Self {
            kind,
            backtrace: Backtrace::capture(),
        }
    }

    fn invalid_horizon(horizon: f64) -> Self {
        Self::new(ScoringErrorKind::InvalidHorizon { horizon })
    }

    fn invalid_source_hz(source_hz: f64) -> Self {
        Self::new(ScoringErrorKind::InvalidSourceHz { source_hz })
    }

    fn invalid_sample_rate(sample_rate: f64, source_hz: f64) -> Self {
        Self::new(ScoringErrorKind::InvalidSampleRate {
            sample_rate,
            source_hz,
        })
    }

    fn mismatched_length(field: &'static str, expected: usize, actual: usize) -> Self {
        Self::new(ScoringErrorKind::MismatchedLength {
            field,
            expected,
            actual,
        })
    }

    fn invalid_team(value: u8) -> Self {
        Self::new(ScoringErrorKind::InvalidTeam { value })
    }

    fn invalid_team_count(players: usize, teams: usize) -> Self {
        Self::new(ScoringErrorKind::InvalidTeamCount { players, teams })
    }

    fn invalid_frame_index(frame: usize, count: usize) -> Self {
        Self::new(ScoringErrorKind::InvalidFrameIndex { frame, count })
    }

    fn invalid_prediction_length(expected: usize, actual: usize) -> Self {
        Self::new(ScoringErrorKind::InvalidPredictionLength { expected, actual })
    }

    fn boundary_already_submitted() -> Self {
        Self::new(ScoringErrorKind::BoundaryAlreadySubmitted)
    }

    fn missing_boundary() -> Self {
        Self::new(ScoringErrorKind::MissingBoundary)
    }

    fn missing_full_coalition(mask: u32) -> Self {
        Self::new(ScoringErrorKind::MissingFullCoalition { mask })
    }

    fn segment_overflow(offset: i64) -> Self {
        Self::new(ScoringErrorKind::SegmentOverflow { offset })
    }
}

impl Display for ScoringError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match &self.kind {
            ScoringErrorKind::InvalidHorizon { horizon } => {
                write!(
                    formatter,
                    "finite horizon must be positive and finite, got {horizon}"
                )?;
            }
            ScoringErrorKind::InvalidSourceHz { source_hz } => {
                write!(
                    formatter,
                    "source_hz must be finite and positive, got {source_hz}"
                )?;
            }
            ScoringErrorKind::InvalidSampleRate {
                sample_rate,
                source_hz,
            } => {
                write!(
                    formatter,
                    "sample_rate {sample_rate} must lie in (0, {source_hz}]"
                )?;
            }
            ScoringErrorKind::MismatchedLength {
                field,
                expected,
                actual,
            } => {
                write!(formatter, "{field} length must be {expected}, got {actual}")?;
            }
            ScoringErrorKind::InvalidTeam { value } => {
                write!(formatter, "team id {value} must be 0 or 1")?;
            }
            ScoringErrorKind::InvalidTeamCount { players, teams } => {
                write!(formatter, "expected {players} team entries, got {teams}")?;
            }
            ScoringErrorKind::InvalidFrameIndex { frame, count } => {
                write!(
                    formatter,
                    "frame index {frame} out of range for {count} frames"
                )?;
            }
            ScoringErrorKind::InvalidPredictionLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} prediction values, got {actual}"
                )?;
            }
            ScoringErrorKind::BoundaryAlreadySubmitted => {
                formatter.write_str("boundary predictions were already submitted")?;
            }
            ScoringErrorKind::MissingBoundary => {
                formatter.write_str("boundary predictions have not been submitted")?;
            }
            ScoringErrorKind::MissingFullCoalition { mask } => {
                write!(
                    formatter,
                    "full coalition mask {mask} is not in the needed masks"
                )?;
            }
            ScoringErrorKind::SegmentOverflow { offset } => {
                write!(
                    formatter,
                    "segment numbering overflowed from offset {offset}"
                )?;
            }
        }

        write!(formatter, "\nbacktrace: {}", self.backtrace)
    }
}

impl std::error::Error for ScoringError {}

/// Validated horizon used to convert goal probability into a goal rate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum GoalHorizon {
    /// Open horizon: probabilities already describe the next goal.
    Open,
    /// Finite horizon measured in seconds.
    Finite(f64),
}

impl GoalHorizon {
    /// Convert an optional protocol horizon into a validated horizon.
    ///
    /// # Errors
    ///
    /// Returns [`ScoringError`] when a finite horizon is not positive and
    /// finite.
    pub(crate) fn from_option(horizon: Option<f64>) -> Result<Self, ScoringError> {
        match horizon {
            None => Ok(Self::Open),
            Some(value) if value.is_finite() && value > 0.0 => Ok(Self::Finite(value)),
            Some(value) => Err(ScoringError::invalid_horizon(value)),
        }
    }

    /// Convert a probability into a rate for this horizon.
    pub(crate) fn rate(self, probability: f64) -> f64 {
        match self {
            Self::Open => probability,
            Self::Finite(horizon) => probability / horizon,
        }
    }
}

/// One of the two teams in a match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Team {
    /// Blue team, index zero.
    Blue,
    /// Orange team, index one.
    Orange,
}

impl Team {
    /// Convert a protocol team index into a team.
    ///
    /// # Errors
    ///
    /// Returns [`ScoringError`] when the value is not zero or one.
    pub(crate) fn from_index(index: u8) -> Result<Self, ScoringError> {
        match index {
            0 => Ok(Self::Blue),
            1 => Ok(Self::Orange),
            other => Err(ScoringError::invalid_team(other)),
        }
    }

    /// Return the team index used in goal contribution arrays.
    pub(crate) fn index(self) -> usize {
        match self {
            Self::Blue => 0,
            Self::Orange => 1,
        }
    }

    /// Return the opposing team.
    pub(crate) fn opponent(self) -> Self {
        match self {
            Self::Blue => Self::Orange,
            Self::Orange => Self::Blue,
        }
    }
}

impl Display for Team {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Blue => formatter.write_str("BLUE"),
            Self::Orange => formatter.write_str("ORANGE"),
        }
    }
}

/// Column inputs used to calculate frame intervals.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IntervalInput<'a> {
    /// Frame numbers in source ticks.
    pub(crate) ticks: &'a [i64],
    /// Optional sampled frame tick markers.
    pub(crate) sample_ticks: Option<&'a [Option<f64>]>,
    /// Optional stint identifiers.
    pub(crate) stint_ids: Option<&'a [Option<f64>]>,
    /// Optional blue scores.
    pub(crate) blue_scores: Option<&'a [Option<f64>]>,
    /// Optional orange scores.
    pub(crate) orange_scores: Option<&'a [Option<f64>]>,
    /// Optional source timestamps in seconds.
    pub(crate) source_times: Option<&'a [Option<f64>]>,
}

/// Per-frame boundary flags and elapsed seconds for a roster segment.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Intervals {
    breaks: Vec<bool>,
    seconds: Vec<f64>,
    valid: Vec<usize>,
    boundary: Vec<usize>,
}

impl Intervals {
    /// Return the frame boundary flags.
    pub(crate) fn breaks(&self) -> &[bool] {
        &self.breaks
    }

    /// Return the elapsed seconds since the previous sampled frame.
    pub(crate) fn seconds(&self) -> &[f64] {
        &self.seconds
    }

    /// Return frame indices that form valid transitions.
    pub(crate) fn valid(&self) -> &[usize] {
        &self.valid
    }

    /// Return frame indices that start new segments.
    pub(crate) fn boundary(&self) -> &[usize] {
        &self.boundary
    }

    /// Return the number of frames covered by these intervals.
    pub(crate) fn frame_count(&self) -> usize {
        self.breaks.len()
    }
}

/// Calculate frame breaks and elapsed seconds from timing columns.
///
/// # Errors
///
/// Returns [`ScoringError`] when the sample rate, source frequency, or timing
/// column lengths are invalid.
pub(crate) fn compute_intervals(
    input: &IntervalInput<'_>,
    sample_rate: f64,
    source_hz: f64,
) -> Result<Intervals, ScoringError> {
    if !source_hz.is_finite() || source_hz <= 0.0 {
        return Err(ScoringError::invalid_source_hz(source_hz));
    }

    if !sample_rate.is_finite() || sample_rate <= 0.0 || sample_rate > source_hz {
        return Err(ScoringError::invalid_sample_rate(sample_rate, source_hz));
    }

    let count = input.ticks.len();
    check_length("sample_ticks", count, input.sample_ticks)?;
    check_length("stint_ids", count, input.stint_ids)?;
    check_length("blue_scores", count, input.blue_scores)?;
    check_length("orange_scores", count, input.orange_scores)?;
    check_length("source_times", count, input.source_times)?;

    let period = source_hz / sample_rate;
    let low_step = period.floor();
    let high_step = period.ceil();
    let mut breaks = vec![false; count];
    let mut raw_seconds = vec![0.0_f64; count];

    for index in 0..count {
        let step: i128 = if index == 0 {
            0
        } else {
            i128::from(input.ticks[index]) - i128::from(input.ticks[index - 1])
        };
        let step_value = step as f64;
        breaks[index] = !(step_value == low_step || step_value == high_step);
        raw_seconds[index] = step_value / source_hz;
    }

    if let Some(sample_ticks) = input.sample_ticks {
        for index in 1..count {
            let difference = optional_difference(sample_ticks[index - 1], sample_ticks[index]);
            if !matches!(difference, Some(value) if value == 1.0) {
                breaks[index] = true;
            }
        }
    }

    for values in [input.stint_ids, input.blue_scores, input.orange_scores]
        .into_iter()
        .flatten()
    {
        for index in 1..count {
            let changed = match (values[index - 1], values[index]) {
                (Some(previous), Some(current)) => previous != current,
                _ => true,
            };
            if changed {
                breaks[index] = true;
            }
        }
    }

    if let Some(source_times) = input.source_times {
        for index in 1..count {
            if let Some(elapsed) = optional_difference(source_times[index - 1], source_times[index])
                && elapsed.is_finite()
                && elapsed > 0.0
            {
                raw_seconds[index] = elapsed;
            }
        }
    }

    let seconds: Vec<f64> = raw_seconds
        .into_iter()
        .zip(&breaks)
        .map(|(seconds, &is_break)| if is_break { 0.0 } else { seconds })
        .collect();
    let mut valid = Vec::new();
    let mut boundary = Vec::new();

    for (index, &is_break) in breaks.iter().enumerate() {
        if is_break {
            boundary.push(index);
        } else {
            valid.push(index);
        }
    }

    Ok(Intervals {
        breaks,
        seconds,
        valid,
        boundary,
    })
}

/// Convert boundary flags into segment numbers starting at an offset.
///
/// # Errors
///
/// Returns [`ScoringError`] when segment numbering overflows a signed
/// 64-bit integer.
pub(crate) fn segment_ids(breaks: &[bool], offset: i64) -> Result<(Vec<i64>, i64), ScoringError> {
    let mut segments = Vec::with_capacity(breaks.len());
    let mut cumulative = 0_i64;

    for &is_break in breaks {
        if is_break {
            cumulative = cumulative
                .checked_add(1)
                .ok_or_else(|| ScoringError::segment_overflow(offset))?;
        }
        let segment = offset
            .checked_add(cumulative)
            .and_then(|value| value.checked_sub(1))
            .ok_or_else(|| ScoringError::segment_overflow(offset))?;
        segments.push(segment);
    }

    let next_segment = offset
        .checked_add(cumulative)
        .ok_or_else(|| ScoringError::segment_overflow(offset))?;
    Ok((segments, next_segment))
}

/// Accumulates coalition predictions and computes RLNI outputs for one roster.
#[derive(Debug)]
pub(crate) struct RosterAccumulator {
    count: usize,
    players: usize,
    horizon: GoalHorizon,
    teams: Vec<Team>,
    design: CoalitionDesign,
    observed: Vec<f64>,
    beta: Vec<f64>,
    goal_contributions: Vec<f64>,
    boundary_submitted: bool,
}

impl RosterAccumulator {
    /// Create an accumulator with NaN-filled output arrays.
    ///
    /// # Errors
    ///
    /// Returns [`ScoringError`] when the team list does not match the player
    /// count.
    pub(crate) fn new(
        count: usize,
        design: CoalitionDesign,
        teams: Vec<Team>,
        horizon: GoalHorizon,
    ) -> Result<Self, ScoringError> {
        let players = design.players().as_usize();

        if teams.len() != players {
            return Err(ScoringError::invalid_team_count(players, teams.len()));
        }

        Ok(Self {
            count,
            players,
            horizon,
            teams,
            design,
            observed: vec![f64::NAN; count * CHANNELS],
            beta: vec![f64::NAN; count * players * CHANNELS],
            goal_contributions: vec![f64::NAN; count * players * GOAL_CHANNELS],
            boundary_submitted: false,
        })
    }

    /// Return the coalition masks needed for inference.
    pub(crate) fn coalition_masks(&self) -> &[u32] {
        self.design.masks()
    }

    /// Return the full coalition mask used for observed predictions.
    pub(crate) fn full_mask(&self) -> u32 {
        self.design.full_mask()
    }

    /// Store predictions for boundary frames at the full coalition mask.
    ///
    /// # Errors
    ///
    /// Returns [`ScoringError`] when predictions were already submitted, have
    /// the wrong length, or refer to an invalid frame.
    pub(crate) fn add_boundary(
        &mut self,
        frames: &[usize],
        predictions: &[f64],
    ) -> Result<(), ScoringError> {
        if self.boundary_submitted {
            return Err(ScoringError::boundary_already_submitted());
        }

        let expected = frames.len() * CHANNELS;

        if predictions.len() != expected {
            return Err(ScoringError::invalid_prediction_length(
                expected,
                predictions.len(),
            ));
        }

        if let Some(&frame) = frames.iter().find(|&&frame| frame >= self.count) {
            return Err(ScoringError::invalid_frame_index(frame, self.count));
        }

        for (position, &frame) in frames.iter().enumerate() {
            let observed_base = frame * CHANNELS;
            let prediction_base = position * CHANNELS;
            self.observed[observed_base..observed_base + CHANNELS]
                .copy_from_slice(&predictions[prediction_base..prediction_base + CHANNELS]);
        }

        self.boundary_submitted = true;
        Ok(())
    }

    /// Store predictions for one batch of valid transition frames.
    ///
    /// # Errors
    ///
    /// Returns [`ScoringError`] when the seconds length, prediction length,
    /// frame index, or coalition masks are inconsistent with the plan.
    pub(crate) fn add_batch(
        &mut self,
        frames: &[usize],
        seconds: &[f64],
        predictions: &[f64],
    ) -> Result<(), ScoringError> {
        if seconds.len() != self.count {
            return Err(ScoringError::mismatched_length(
                "seconds",
                self.count,
                seconds.len(),
            ));
        }

        let masks = self.design.masks();
        let mask_count = masks.len();
        let expected = frames.len() * mask_count * CHANNELS;

        if predictions.len() != expected {
            return Err(ScoringError::invalid_prediction_length(
                expected,
                predictions.len(),
            ));
        }

        if let Some(&frame) = frames.iter().find(|&&frame| frame >= self.count) {
            return Err(ScoringError::invalid_frame_index(frame, self.count));
        }

        let full_mask = self.design.full_mask();
        let full_index = masks
            .iter()
            .position(|&mask| mask == full_mask)
            .ok_or_else(|| ScoringError::missing_full_coalition(full_mask))?;

        for (frame_position, &frame) in frames.iter().enumerate() {
            let frame_seconds = seconds[frame];

            for player in 0..self.players {
                let mut beta = [0.0_f64; CHANNELS];
                let operator = self.design.operator_row(player);

                for (mask_index, &coefficient) in operator.iter().enumerate() {
                    if coefficient == 0.0 {
                        continue;
                    }

                    let prediction_base = (frame_position * mask_count + mask_index) * CHANNELS;
                    beta[0] += coefficient * predictions[prediction_base];
                    beta[1] += coefficient * predictions[prediction_base + 1];
                    beta[2] += coefficient * predictions[prediction_base + 2];
                }

                let beta_base = (frame * self.players + player) * CHANNELS;
                self.beta[beta_base..beta_base + CHANNELS].copy_from_slice(&beta);
                let goal_base = (frame * self.players + player) * GOAL_CHANNELS;
                self.goal_contributions[goal_base] = self.horizon.rate(beta[0]) * frame_seconds;
                self.goal_contributions[goal_base + 1] = self.horizon.rate(beta[1]) * frame_seconds;
            }

            let full_base = (frame_position * mask_count + full_index) * CHANNELS;
            let observed_base = frame * CHANNELS;
            self.observed[observed_base..observed_base + CHANNELS]
                .copy_from_slice(&predictions[full_base..full_base + CHANNELS]);
        }

        Ok(())
    }

    /// Compute frame changes and player arrays.
    ///
    /// # Errors
    ///
    /// Returns [`ScoringError`] when boundary predictions are missing or the
    /// boundary flags do not match the frame count.
    pub(crate) fn finish(self, breaks: &[bool]) -> Result<RosterOutput, ScoringError> {
        let Self {
            count,
            players,
            horizon: _,
            teams,
            design: _,
            observed,
            beta,
            goal_contributions,
            boundary_submitted,
        } = self;

        if !boundary_submitted {
            return Err(ScoringError::missing_boundary());
        }

        if breaks.len() != count {
            return Err(ScoringError::mismatched_length(
                "breaks",
                count,
                breaks.len(),
            ));
        }

        let mut delta = vec![f64::NAN; count * CHANNELS];

        for frame in 0..count {
            let current_base = frame * CHANNELS;
            let previous_base = if frame == 0 {
                current_base
            } else {
                (frame - 1) * CHANNELS
            };

            for channel in 0..CHANNELS {
                delta[current_base + channel] =
                    observed[current_base + channel] - observed[previous_base + channel];
            }
        }

        for (frame, &is_break) in breaks.iter().enumerate() {
            if is_break {
                let base = frame * CHANNELS;
                delta[base..base + CHANNELS].fill(f64::NAN);
            }
        }

        let mut player_outputs = Vec::with_capacity(players);

        for (player, &team) in teams.iter().enumerate() {
            let opponent = team.opponent();
            let mut added = vec![f64::NAN; count];
            let mut lost = vec![f64::NAN; count];
            let mut net = vec![f64::NAN; count];
            let mut channels = vec![f64::NAN; count * CHANNELS];

            for frame in 0..count {
                let goal_base = (frame * players + player) * GOAL_CHANNELS;
                let added_value = goal_contributions[goal_base + team.index()];
                let lost_value = goal_contributions[goal_base + opponent.index()];
                added[frame] = added_value;
                lost[frame] = lost_value;
                net[frame] = added_value - lost_value;
                let beta_base = (frame * players + player) * CHANNELS;
                channels[frame * CHANNELS..(frame + 1) * CHANNELS]
                    .copy_from_slice(&beta[beta_base..beta_base + CHANNELS]);
            }

            player_outputs.push(PlayerOutput {
                added,
                lost,
                net,
                channels,
            });
        }

        Ok(RosterOutput {
            observed,
            delta,
            players: player_outputs,
        })
    }
}

/// Computed frame values for one roster.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RosterOutput {
    /// Observed probabilities flattened as `frames * channels`.
    pub(crate) observed: Vec<f64>,
    /// Frame probability changes flattened as `frames * channels`.
    pub(crate) delta: Vec<f64>,
    /// Per-player outputs in coalition bit order.
    pub(crate) players: Vec<PlayerOutput>,
}

/// Computed frame arrays for one player.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PlayerOutput {
    /// Goal probability added for the player's own team per frame.
    pub(crate) added: Vec<f64>,
    /// Goal probability lost to the opposing team per frame.
    pub(crate) lost: Vec<f64>,
    /// Net goal probability `added - lost` per frame.
    pub(crate) net: Vec<f64>,
    /// First-order probability coefficients flattened as `frames * channels`.
    pub(crate) channels: Vec<f64>,
}

/// Check that an optional timing column matches the frame count.
fn check_length(
    field: &'static str,
    expected: usize,
    values: Option<&[Option<f64>]>,
) -> Result<(), ScoringError> {
    match values {
        Some(values) if values.len() != expected => Err(ScoringError::mismatched_length(
            field,
            expected,
            values.len(),
        )),
        _ => Ok(()),
    }
}

/// Subtract two optional timing values, propagating a missing value.
fn optional_difference(previous: Option<f64>, current: Option<f64>) -> Option<f64> {
    match (previous, current) {
        (Some(previous), Some(current)) => Some(current - previous),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coalitions::{DecompositionMode, PlayerCount};

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn intervals_follow_sample_grid_and_source_times() {
        let ticks = [0_i64, 3, 6, 9];
        let source_times = [Some(1.0_f64), Some(1.3_f64), Some(1.3_f64), None];
        let input = IntervalInput {
            ticks: &ticks,
            sample_ticks: None,
            stint_ids: None,
            blue_scores: None,
            orange_scores: None,
            source_times: Some(&source_times),
        };
        let intervals = compute_intervals(&input, 10.0, 30.0).expect("valid intervals");
        assert_eq!(intervals.breaks(), &[true, false, false, false]);
        assert_eq!(intervals.valid(), &[1, 2, 3]);
        assert_eq!(intervals.boundary(), &[0]);
        assert_close(intervals.seconds()[0], 0.0);
        assert_close(intervals.seconds()[1], 0.3);
        assert_close(intervals.seconds()[2], 0.1);
        assert_close(intervals.seconds()[3], 0.1);
    }

    #[test]
    fn intervals_split_on_markers_stints_and_scores() {
        let ticks = [0_i64, 1, 3, 4];
        let sample_ticks = [Some(5.0), Some(6.0), Some(7.0), Some(9.0)];
        let stint_ids = [Some(1.0), Some(1.0), Some(2.0), Some(2.0)];
        let blue_scores = [Some(0.0), Some(1.0), Some(1.0), Some(1.0)];
        let orange_scores = [Some(0.0), Some(0.0), Some(0.0), Some(0.0)];
        let input = IntervalInput {
            ticks: &ticks,
            sample_ticks: Some(&sample_ticks),
            stint_ids: Some(&stint_ids),
            blue_scores: Some(&blue_scores),
            orange_scores: Some(&orange_scores),
            source_times: None,
        };
        let intervals = compute_intervals(&input, 20.0, 30.0).expect("valid intervals");
        assert_eq!(intervals.breaks(), &[true, true, true, true]);
        assert!(intervals.valid().is_empty());
    }

    #[test]
    fn segment_ids_continue_from_offset() {
        let (segments, next) = segment_ids(&[true, false, true], 5).expect("segment ids");
        assert_eq!(segments, vec![5, 5, 6]);
        assert_eq!(next, 7);
        assert!(segment_ids(&[true], i64::MAX).is_err());
    }

    #[test]
    fn horizon_validation_and_rates() {
        assert_eq!(
            GoalHorizon::from_option(None).expect("open horizon"),
            GoalHorizon::Open
        );
        assert_eq!(
            GoalHorizon::from_option(Some(4.0)).expect("finite horizon"),
            GoalHorizon::Finite(4.0)
        );
        assert!(GoalHorizon::from_option(Some(0.0)).is_err());
        assert!(GoalHorizon::from_option(Some(f64::NAN)).is_err());
        assert_close(GoalHorizon::Open.rate(0.4), 0.4);
        assert_close(GoalHorizon::Finite(4.0).rate(0.4), 0.1);
    }

    #[test]
    fn accumulator_reconciles_centered_goal_values() {
        let players = PlayerCount::new(2).expect("valid players");
        let design = CoalitionDesign::new(players, DecompositionMode::Exact);
        let teams = vec![Team::Blue, Team::Orange];
        let horizon = GoalHorizon::Finite(2.0);
        let mut accumulator =
            RosterAccumulator::new(2, design, teams, horizon).expect("accumulator");
        let masks = accumulator.coalition_masks().to_vec();
        assert_eq!(masks, vec![0, 1, 2, 3]);
        assert_eq!(accumulator.full_mask(), 3);

        accumulator
            .add_boundary(&[0], &[0.5, 0.3, 0.2])
            .expect("boundary");
        assert!(accumulator.add_boundary(&[0], &[0.5, 0.3, 0.2]).is_err());

        let base = [0.2_f64, 0.1, 0.7];
        let player_zero = [0.3_f64, 0.1, -0.4];
        let player_one = [0.1_f64, 0.2, -0.3];
        let mut predictions = Vec::new();
        for mask in 0..4 {
            for channel in 0..CHANNELS {
                let mut value = base[channel];
                if mask & 1 != 0 {
                    value += player_zero[channel];
                }
                if mask & 2 != 0 {
                    value += player_one[channel];
                }
                predictions.push(value);
            }
        }

        accumulator
            .add_batch(&[1], &[0.0, 1.5], &predictions)
            .expect("batch");
        let output = accumulator.finish(&[true, false]).expect("finish");

        assert_close(output.observed[3], base[0] + player_zero[0] + player_one[0]);
        assert_close(output.observed[4], base[1] + player_zero[1] + player_one[1]);
        assert_close(output.observed[5], base[2] + player_zero[2] + player_one[2]);
        assert!(output.delta[0].is_nan());
        assert_close(
            output.delta[3],
            (base[0] + player_zero[0] + player_one[0]) - 0.5,
        );

        let blue_player = &output.players[0];
        let orange_player = &output.players[1];
        for channel in 0..CHANNELS {
            assert_close(
                blue_player.channels[CHANNELS + channel],
                player_zero[channel],
            );
            assert_close(
                orange_player.channels[CHANNELS + channel],
                player_one[channel],
            );
        }
        assert!(blue_player.net[0].is_nan());
        assert_close(blue_player.added[1], player_zero[0] / 2.0 * 1.5);
        assert_close(blue_player.lost[1], player_zero[1] / 2.0 * 1.5);
        assert_close(blue_player.net[1], 0.15);
        assert_close(orange_player.added[1], player_one[1] / 2.0 * 1.5);
        assert_close(orange_player.lost[1], player_one[0] / 2.0 * 1.5);
        assert_close(orange_player.net[1], 0.075);
    }

    #[test]
    fn accumulator_rejects_invalid_inputs() {
        let players = PlayerCount::new(2).expect("valid players");
        let design = CoalitionDesign::new(players, DecompositionMode::Exact);
        let accumulator =
            RosterAccumulator::new(2, design.clone(), vec![Team::Blue], GoalHorizon::Open);
        assert!(accumulator.is_err());
        assert!(Team::from_index(2).is_err());

        let unfinished = RosterAccumulator::new(
            2,
            design.clone(),
            vec![Team::Blue, Team::Orange],
            GoalHorizon::Open,
        )
        .expect("accumulator");
        assert!(unfinished.finish(&[true, false]).is_err());

        let mut accumulator =
            RosterAccumulator::new(2, design, vec![Team::Blue, Team::Orange], GoalHorizon::Open)
                .expect("accumulator");
        assert!(accumulator.add_boundary(&[2], &[0.0; 3]).is_err());
        assert!(accumulator.add_boundary(&[0], &[0.0]).is_err());
        accumulator
            .add_boundary(&[0], &[0.0; 3])
            .expect("valid boundary");
        assert!(accumulator.add_batch(&[1], &[0.0, 0.0], &[0.0]).is_err());
        assert!(
            accumulator
                .add_batch(&[2], &[0.0, 0.0], &[0.0; 12])
                .is_err()
        );
    }
}
