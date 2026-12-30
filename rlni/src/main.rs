// Coalition computation binary for the Rocket League Neural Index.
//
// The binary reads one JSON request from standard input and writes one JSON
// response to standard output. It prepares frame intervals, coalition designs,
// Shapley contributions, goal contributions, and RLNI summaries.
// LGPS inference stays in the Python caller.

use std::backtrace::Backtrace;
use std::fmt::{self, Display, Formatter};
use std::io::{self, BufWriter, Read, Write};
use std::process::ExitCode;

use mimalloc::MiMalloc;
use serde::{Deserialize, Serialize};

mod coalitions;
mod scoring;

use coalitions::{CoalitionDesign, CoalitionError, DecompositionMode, PlayerCount};
use scoring::{
    IntervalInput, RosterAccumulator, RosterOutput, ScoringError, Team, compute_intervals,
    segment_ids, validate_horizon,
};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

// Application-level error kinds with upstream causes.
#[derive(Debug)]
enum AppErrorKind {
    // Standard input or output failed.
    Io(io::Error),
    // JSON parsing or serialization failed.
    Json(serde_json::Error),
    // Coalition validation or calculation failed.
    Coalition(CoalitionError),
    // Scoring validation or calculation failed.
    Scoring(ScoringError),
    // Request sequence or request field violated the protocol.
    Protocol(String),
}

// Application-level error with context and a captured backtrace.
#[derive(Debug)]
struct AppError {
    kind: Box<AppErrorKind>,
    backtrace: Backtrace,
}

impl AppError {
    fn new(kind: AppErrorKind) -> Self {
        Self {
            kind: Box::new(kind),
            backtrace: Backtrace::capture(),
        }
    }

    fn protocol(message: impl Into<String>) -> Self {
        Self::new(AppErrorKind::Protocol(message.into()))
    }

    fn summary(&self) -> String {
        match self.kind.as_ref() {
            AppErrorKind::Io(error) => format!("I/O failure: {error}"),
            AppErrorKind::Json(error) => format!("JSON processing failed: {error}"),
            AppErrorKind::Coalition(error) => format!("coalition calculation failed: {error}"),
            AppErrorKind::Scoring(error) => format!("scoring calculation failed: {error}"),
            AppErrorKind::Protocol(message) => format!("protocol violation: {message}"),
        }
    }
}

impl Display for AppError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        writeln!(formatter, "{}", self.summary())?;
        write!(formatter, "backtrace: {}", self.backtrace)
    }
}

impl std::error::Error for AppError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self.kind.as_ref() {
            AppErrorKind::Io(error) => Some(error),
            AppErrorKind::Json(error) => Some(error),
            AppErrorKind::Coalition(error) => Some(error),
            AppErrorKind::Scoring(error) => Some(error),
            AppErrorKind::Protocol(_) => None,
        }
    }
}

impl From<io::Error> for AppError {
    fn from(error: io::Error) -> Self {
        Self::new(AppErrorKind::Io(error))
    }
}

impl From<serde_json::Error> for AppError {
    fn from(error: serde_json::Error) -> Self {
        Self::new(AppErrorKind::Json(error))
    }
}

impl From<CoalitionError> for AppError {
    fn from(error: CoalitionError) -> Self {
        Self::new(AppErrorKind::Coalition(error))
    }
}

impl From<ScoringError> for AppError {
    fn from(error: ScoringError) -> Self {
        Self::new(AppErrorKind::Scoring(error))
    }
}

// Inputs needed to prepare and score one roster.
#[derive(Debug, Deserialize)]
struct PrepareRequest {
    players: u32,
    #[serde(alias = "decomposition_mode")]
    shapley_mode: DecompositionMode,
    teams: Vec<u8>,
    #[serde(default)]
    horizon: Option<f64>,
    sample_rate: f64,
    source_hz: f64,
    frame_batch_size: usize,
    ticks: Vec<i64>,
    #[serde(default)]
    sample_ticks: Option<Vec<Option<f64>>>,
    #[serde(default)]
    stint_ids: Option<Vec<Option<f64>>>,
    #[serde(default)]
    blue_scores: Option<Vec<Option<f64>>>,
    #[serde(default)]
    orange_scores: Option<Vec<Option<f64>>>,
    #[serde(default)]
    source_times: Option<Vec<Option<f64>>>,
    #[serde(default)]
    segment: i64,
}

// One JSON request sent by the Python caller.
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    // Prepare intervals, segments, and batch plans for one roster.
    Prepare {
        request: Box<PrepareRequest>,
    },
    // Compute all outputs from one roster request and all prediction arrays.
    Compute {
        request: Box<PrepareRequest>,
        boundary_predictions: Vec<f64>,
        batch_predictions: Vec<f64>,
    },
}

// Response for a roster preparation request.
#[derive(Debug, Serialize)]
struct PrepareResponse {
    ok: bool,
    seconds: Vec<f64>,
    segments: Vec<i64>,
    next_segment: i64,
    boundary_frames: Vec<usize>,
    full_mask: u32,
    coalition_masks: Vec<u32>,
    batches: Vec<Vec<usize>>,
}

// Wire frame arrays for one player.
#[derive(Debug, Serialize)]
struct PlayerWire {
    added: Vec<f64>,
    lost: Vec<f64>,
    net: Vec<f64>,
    channels: Vec<f64>,
}

// Response for a compute request; non-finite values serialize as null.
#[derive(Debug, Serialize)]
struct FinishResponse {
    ok: bool,
    observed: Vec<f64>,
    delta: Vec<f64>,
    players: Vec<PlayerWire>,
}

// One response written to the Python caller.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum Response {
    Prepare(PrepareResponse),
    Finish(FinishResponse),
}

// Convert computed outputs into the wire finish response.
fn finish_response(output: RosterOutput) -> FinishResponse {
    let players = output
        .players
        .into_iter()
        .map(|player| PlayerWire {
            added: player.added,
            lost: player.lost,
            net: player.net,
            channels: player.channels,
        })
        .collect();

    FinishResponse {
        ok: true,
        observed: output.observed,
        delta: output.delta,
        players,
    }
}

// One roster scoring plan and its accumulator.
#[derive(Debug)]
struct Session {
    accumulator: RosterAccumulator,
    seconds: Vec<f64>,
    breaks: Vec<bool>,
    boundary_frames: Vec<usize>,
    batches: Vec<Vec<usize>>,
    next_batch: usize,
}

impl Session {
    // Prepare a session and its protocol response from request inputs.
    fn prepare(request: PrepareRequest) -> Result<(Self, PrepareResponse), AppError> {
        if request.frame_batch_size == 0 {
            return Err(AppError::protocol("frame_batch_size must be positive"));
        }

        let players = PlayerCount::new(request.players)?;
        let design = CoalitionDesign::new(players, request.shapley_mode);
        let teams = request
            .teams
            .iter()
            .copied()
            .map(Team::from_index)
            .collect::<Result<Vec<_>, ScoringError>>()?;
        validate_horizon(request.horizon)?;
        let interval_input = IntervalInput {
            ticks: &request.ticks,
            sample_ticks: request.sample_ticks.as_deref(),
            stint_ids: request.stint_ids.as_deref(),
            blue_scores: request.blue_scores.as_deref(),
            orange_scores: request.orange_scores.as_deref(),
            source_times: request.source_times.as_deref(),
        };
        let intervals = compute_intervals(&interval_input, request.sample_rate, request.source_hz)?;
        let (segments, next_segment) = segment_ids(intervals.breaks(), request.segment)?;
        let batches: Vec<Vec<usize>> = intervals
            .valid()
            .chunks(request.frame_batch_size)
            .map(<[usize]>::to_vec)
            .collect();
        let accumulator = RosterAccumulator::new(intervals.frame_count(), design, teams)?;
        let response = PrepareResponse {
            ok: true,
            seconds: intervals.seconds().to_vec(),
            segments,
            next_segment,
            boundary_frames: intervals.boundary().to_vec(),
            full_mask: accumulator.full_mask(),
            coalition_masks: accumulator.coalition_masks().to_vec(),
            batches: batches.clone(),
        };
        let session = Self {
            accumulator,
            seconds: intervals.seconds().to_vec(),
            breaks: intervals.breaks().to_vec(),
            boundary_frames: intervals.boundary().to_vec(),
            batches,
            next_batch: 0,
        };

        Ok((session, response))
    }

    // Store boundary predictions for this roster.
    fn submit_boundary(&mut self, predictions: &[f64]) -> Result<(), AppError> {
        self.accumulator
            .add_boundary(&self.boundary_frames, predictions)?;
        Ok(())
    }

    // Store predictions for one expected batch.
    fn submit_batch(&mut self, batch_index: usize, predictions: &[f64]) -> Result<(), AppError> {
        if batch_index != self.next_batch {
            return Err(AppError::protocol(format!(
                "expected batch index {}, got {batch_index}",
                self.next_batch
            )));
        }

        let frames = self.batches.get(batch_index).ok_or_else(|| {
            AppError::protocol(format!("batch index {batch_index} is out of range"))
        })?;
        self.accumulator
            .add_batch(frames, &self.seconds, predictions)?;
        self.next_batch += 1;
        Ok(())
    }

    // Finish the session after all batches have been submitted.
    fn finish(self) -> Result<RosterOutput, AppError> {
        if self.next_batch != self.batches.len() {
            return Err(AppError::protocol(format!(
                "cannot finish before all batches are submitted: expected {}, got {}",
                self.batches.len(),
                self.next_batch
            )));
        }

        Ok(self.accumulator.finish(&self.breaks)?)
    }

    // Score one roster from boundary and concatenated batch predictions.
    fn compute(
        mut self,
        boundary_predictions: &[f64],
        batch_predictions: &[f64],
    ) -> Result<RosterOutput, AppError> {
        self.submit_boundary(boundary_predictions)?;
        let per_frame = self
            .accumulator
            .coalition_masks()
            .len()
            .checked_mul(3)
            .ok_or_else(|| AppError::protocol("prediction width overflow"))?;
        let mut offset = 0_usize;

        for batch_index in 0..self.batches.len() {
            let expected = self.batches[batch_index]
                .len()
                .checked_mul(per_frame)
                .ok_or_else(|| AppError::protocol("batch prediction count overflow"))?;
            let end = offset
                .checked_add(expected)
                .ok_or_else(|| AppError::protocol("batch prediction offset overflow"))?;
            let predictions = batch_predictions.get(offset..end).ok_or_else(|| {
                AppError::protocol(format!(
                    "batch predictions too short: expected at least {end} values, got {}",
                    batch_predictions.len()
                ))
            })?;
            self.submit_batch(batch_index, predictions)?;
            offset = end;
        }

        if offset != batch_predictions.len() {
            return Err(AppError::protocol(format!(
                "batch predictions have {} extra values",
                batch_predictions.len() - offset
            )));
        }

        self.finish()
    }
}

// Handle one decoded request.
fn handle_request(request: Request) -> Result<Response, AppError> {
    match request {
        Request::Prepare { request } => {
            let (_, response) = Session::prepare(*request)?;
            Ok(Response::Prepare(response))
        }
        Request::Compute {
            request,
            boundary_predictions,
            batch_predictions,
        } => {
            let (session, _) = Session::prepare(*request)?;
            let output = session.compute(&boundary_predictions, &batch_predictions)?;
            Ok(Response::Finish(finish_response(output)))
        }
    }
}

// Read one JSON request, compute its response, and write it to standard output.
fn run() -> Result<(), AppError> {
    let mut input = String::new();
    io::stdin().lock().read_to_string(&mut input)?;
    let request: Request = serde_json::from_str(input.trim())?;
    let response = handle_request(request)?;
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    let encoded = serde_json::to_string(&response)?;
    writeln!(writer, "{encoded}")?;
    writer.flush()?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prepare_request() -> PrepareRequest {
        PrepareRequest {
            players: 2,
            shapley_mode: DecompositionMode::Exact,
            teams: vec![0, 1],
            horizon: Some(2.0),
            sample_rate: 10.0,
            source_hz: 30.0,
            frame_batch_size: 1,
            ticks: vec![0, 3, 6],
            sample_ticks: None,
            stint_ids: None,
            blue_scores: None,
            orange_scores: None,
            source_times: None,
            segment: 0,
        }
    }

    fn batch_predictions() -> Vec<f64> {
        let mut predictions = Vec::new();
        for frame_index in 0..2 {
            for mask in 0..4 {
                let offset = if frame_index == 0 { 0.0 } else { 0.1 };
                let first = if mask & 1 != 0 { 0.2 + offset } else { 0.0 };
                let second = if mask & 2 != 0 { 0.1 } else { 0.0 };
                predictions.extend([0.2 + first, 0.1 + second, 0.7 - first - second]);
            }
        }
        predictions
    }

    #[test]
    fn prepare_and_compute_serialize_responses() {
        let json = r#"{
            "op": "prepare",
            "request": {
                "players": 2,
                "shapley_mode": "exact",
                "teams": [0, 1],
                "horizon": 2.0,
                "sample_rate": 10.0,
                "source_hz": 30.0,
                "frame_batch_size": 1,
                "ticks": [0, 3, 6]
            }
        }"#;
        let request: Request = serde_json::from_str(json).expect("prepare request decodes");
        let response = handle_request(request).expect("prepare succeeds");
        let Response::Prepare(plan) = response else {
            panic!("expected prepare response");
        };
        assert!(plan.ok);
        assert_eq!(plan.boundary_frames, vec![0]);
        assert_eq!(plan.full_mask, 3);
        assert_eq!(plan.coalition_masks, vec![0, 1, 2, 3]);
        assert_eq!(plan.batches, vec![vec![1], vec![2]]);
        assert_eq!(plan.segments, vec![0, 0, 0]);
        assert_eq!(plan.next_segment, 1);

        let response = handle_request(Request::Compute {
            request: Box::new(prepare_request()),
            boundary_predictions: vec![0.5, 0.3, 0.2],
            batch_predictions: batch_predictions(),
        })
        .expect("compute succeeds");
        let Response::Finish(finish) = response else {
            panic!("expected finish response");
        };
        let json = serde_json::to_value(&finish).expect("response serializes");
        assert_eq!(json["ok"], true);
        assert!(json["players"][0]["added"][0].is_null());
        assert!(json["players"][0]["added"][1].is_number());
        assert!(json["players"][0].get("summary").is_none());
        assert!(json["observed"][0].is_number());
    }

    #[test]
    fn preserves_time_weighted_contributions() {
        let player = scoring::PlayerOutput {
            added: vec![0., 0.05, 0.1],
            lost: vec![0., 0.01, 0.02],
            net: vec![0., 0.04, 0.08],
            channels: vec![],
        };
        let output = RosterOutput {
            players: vec![player],
            observed: vec![],
            delta: vec![],
        };
        let result = finish_response(output);
        let p = &result.players[0];
        assert_eq!(p.net, [0., 0.04, 0.08]);
        assert_eq!(p.added, [0., 0.05, 0.1]);
        assert_eq!(p.lost, [0., 0.01, 0.02]);
    }

    #[test]
    fn invalid_requests_report_errors() {
        let error = handle_request(Request::Prepare {
            request: Box::new(PrepareRequest {
                frame_batch_size: 0,
                ..prepare_request()
            }),
        })
        .expect_err("zero batch size must fail");
        assert!(
            error
                .summary()
                .contains("frame_batch_size must be positive")
        );

        let error = handle_request(Request::Compute {
            request: Box::new(prepare_request()),
            boundary_predictions: vec![0.5],
            batch_predictions: Vec::new(),
        })
        .expect_err("short boundary predictions must fail");
        assert!(error.summary().contains("scoring calculation failed"));

        let error = handle_request(Request::Compute {
            request: Box::new(prepare_request()),
            boundary_predictions: vec![0.5, 0.3, 0.2],
            batch_predictions: vec![0.0; 3],
        })
        .expect_err("short batch predictions must fail");
        assert!(error.summary().contains("batch predictions too short"));

        assert!(serde_json::from_str::<Request>("{}").is_err());
        assert!(
            serde_json::from_str::<Request>(
                r#"{"op":"prepare","request":{"players":2,"shapley_mode":"bogus"}}"#
            )
            .is_err()
        );
    }
}
