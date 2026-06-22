//! Arc-eager transition-based dependency parser.
//!
//! Implements the arc-eager system (Nivre 2003) with an averaged structured
//! perceptron trained by dynamic oracle (Goldberg & Nivre 2012).
//!
//! ## Transitions
//!
//! | Transition  | Precondition | Effect |
//! |-------------|-------------|--------|
//! | `Shift`     | buffer non-empty | push b0 onto stack |
//! | `LeftArc(r)`| stack non-empty, s0 ≠ root | arc s0←b0 with label r; pop s0 |
//! | `RightArc(r)`| buffer non-empty | arc s0→b0 with label r; push b0 |
//! | `Reduce`    | stack non-empty, s0 has head | pop s0 |

use std::{collections::{HashMap, VecDeque}, path::Path};
use serde::{Deserialize, Serialize};
use crate::{conllu::ConlluToken, error::{Error, Result}, features::dep_features};

// ---------------------------------------------------------------------------
// Transition system
// ---------------------------------------------------------------------------

/// The four arc-eager transitions.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Transition {
    /// Move buffer front to stack.
    Shift,
    /// Attach stack top as dependent of buffer front, then pop.
    LeftArc(String),
    /// Attach buffer front as dependent of stack top, then push.
    RightArc(String),
    /// Pop stack top (it already has a head).
    Reduce,
}

impl Transition {
    fn as_str_key(&self) -> String {
        match self {
            Transition::Shift => "SHIFT".into(),
            Transition::LeftArc(l) => format!("LA:{}", l),
            Transition::RightArc(l) => format!("RA:{}", l),
            Transition::Reduce => "REDUCE".into(),
        }
    }
}

// ---------------------------------------------------------------------------
// Parse state
// ---------------------------------------------------------------------------

/// The mutable state of the arc-eager parser during a parse.
pub struct ParseState {
    /// Stack of token indices (0-based into `tokens`).
    pub stack: Vec<usize>,
    /// Buffer of remaining token indices.
    pub buffer: VecDeque<usize>,
    /// `heads[i]` = index of the head of token `i`; `None` = no head yet.
    pub heads: Vec<Option<usize>>,
    /// Dependency relation labels for `heads`.
    pub labels: Vec<String>,
    /// Allocated dependents indexed by head: `deps[head] = [dep1, dep2, …]`.
    deps: Vec<Vec<usize>>,
}

impl ParseState {
    /// Initialises a fresh parse state for a sentence of `n` tokens.
    ///
    /// The root node is represented as virtual token `n` and pushed onto the
    /// stack first, matching the standard arc-eager initialisation.
    pub fn new(n: usize) -> Self {
        let mut stack = Vec::with_capacity(n);
        stack.push(n); // virtual root
        let buffer: VecDeque<usize> = (0..n).collect();
        Self {
            stack,
            buffer,
            heads: vec![None; n + 1],
            labels: vec![String::new(); n + 1],
            deps: vec![vec![]; n + 1],
        }
    }

    /// Returns `true` if parsing is complete.
    pub fn is_terminal(&self) -> bool {
        self.buffer.is_empty()
    }

    /// Applies a transition to this state.
    pub fn apply(&mut self, t: &Transition) {
        match t {
            Transition::Shift => {
                if let Some(b0) = self.buffer.pop_front() {
                    self.stack.push(b0);
                }
            }
            Transition::LeftArc(label) => {
                let b0 = *self.buffer.front().expect("LeftArc requires non-empty buffer");
                let s0 = self.stack.pop().expect("LeftArc requires non-empty stack");
                self.heads[s0] = Some(b0);
                self.labels[s0] = label.clone();
                self.deps[b0].push(s0);
            }
            Transition::RightArc(label) => {
                let b0 = self.buffer.pop_front().expect("RightArc requires non-empty buffer");
                let s0 = *self.stack.last().expect("RightArc requires non-empty stack");
                self.heads[b0] = Some(s0);
                self.labels[b0] = label.clone();
                self.deps[s0].push(b0);
                self.stack.push(b0);
            }
            Transition::Reduce => {
                self.stack.pop();
            }
        }
    }

    /// Legal transitions from this state.
    pub fn valid_transitions(&self, all_labels: &[String]) -> Vec<Transition> {
        let mut out = Vec::new();
        let has_stack = !self.stack.is_empty();
        let has_buf = !self.buffer.is_empty();
        let s0 = self.stack.last().copied();
        let n_real = self.heads.len() - 1; // virtual root is index n

        if has_buf {
            out.push(Transition::Shift);
        }
        if has_stack && has_buf {
            // LeftArc: cannot attach virtual root to anything
            if s0.map(|s| s != n_real).unwrap_or(false) {
                for l in all_labels {
                    out.push(Transition::LeftArc(l.clone()));
                }
            }
            for l in all_labels {
                out.push(Transition::RightArc(l.clone()));
            }
        }
        // Reduce: only if s0 already has a head
        if has_stack {
            if let Some(s) = s0 {
                if self.heads[s].is_some() {
                    out.push(Transition::Reduce);
                }
            }
        }
        out
    }

    /// Returns the leftmost dependent of `idx` that has been attached so far.
    pub fn left_dep(&self, idx: Option<usize>) -> Option<usize> {
        idx.and_then(|i| self.deps[i].iter().copied().min())
    }

    /// Returns the rightmost dependent of `idx` that has been attached so far.
    pub fn right_dep(&self, idx: Option<usize>) -> Option<usize> {
        idx.and_then(|i| self.deps[i].iter().copied().max())
    }

    /// Returns the dependency label of token `idx`, if attached.
    pub fn dep_label(&self, idx: usize) -> &str {
        &self.labels[idx]
    }
}

// ---------------------------------------------------------------------------
// Oracle (static / dynamic)
// ---------------------------------------------------------------------------

/// Returns the gold transition given a `ParseState` and the gold heads/labels.
///
/// Uses the dynamic oracle condition from Goldberg & Nivre (2012): among all
/// valid transitions, prefer the one that loses the fewest gold arcs.
pub fn gold_transition(
    state: &ParseState,
    gold_heads: &[usize],
    gold_labels: &[String],
    all_labels: &[String],
) -> Option<Transition> {
    let s0 = state.stack.last().copied()?;
    let b0 = state.buffer.front().copied()?;
    let n = gold_heads.len();
    let root = n; // virtual root index

    // LeftArc(r): gold head of s0 is b0
    if s0 != root && gold_heads[s0] == b0 {
        return Some(Transition::LeftArc(gold_labels[s0].clone()));
    }
    // RightArc(r): gold head of b0 is s0
    if b0 < n && gold_heads[b0] == s0 {
        return Some(Transition::RightArc(gold_labels[b0].clone()));
    }
    // Reduce: s0 already has its gold head and no token in buffer still needs s0 as head
    let s0_has_head = state.heads[s0].is_some();
    let buffer_needs_s0 = state.buffer.iter().any(|&bi| bi < n && gold_heads[bi] == s0);
    if s0_has_head && !buffer_needs_s0 {
        return Some(Transition::Reduce);
    }
    // Default: Shift
    if !state.buffer.is_empty() {
        return Some(Transition::Shift);
    }
    // Pick any valid transition as fallback
    state.valid_transitions(all_labels).into_iter().next()
}

// ---------------------------------------------------------------------------
// Perceptron weights for the parser
// ---------------------------------------------------------------------------

/// Trained parser model (perceptron weights + label set).
#[derive(Debug, Serialize, Deserialize)]
pub struct ParserModel {
    weights: HashMap<String, f64>,
    /// All dependency relation labels the model was trained on.
    pub labels: Vec<String>,
}

impl ParserModel {
    fn score(&self, features: &[String], transition: &Transition) -> f64 {
        let key_prefix = transition.as_str_key();
        features.iter().map(|f| {
            let k = format!("{}\x00{}", key_prefix, f);
            self.weights.get(&k).copied().unwrap_or(0.0)
        }).sum()
    }

    /// Returns the best valid transition for the current state.
    pub fn predict(&self, features: &[String], valid: &[Transition]) -> Transition {
        valid.iter()
            .max_by(|a, b| {
                self.score(features, a)
                    .partial_cmp(&self.score(features, b))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .cloned()
            .unwrap_or(Transition::Shift)
    }

    /// Saves the model to a JSON file.
    pub fn save(&self, path: &Path) -> Result<()> {
        let file = std::fs::File::create(path)?;
        serde_json::to_writer(file, self)?;
        Ok(())
    }

    /// Loads a model from a JSON file.
    pub fn load(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        Ok(serde_json::from_reader(file)?)
    }
}

// ---------------------------------------------------------------------------
// Trainer
// ---------------------------------------------------------------------------

struct ParserTrainer {
    weights: HashMap<String, f64>,
    totals: HashMap<String, f64>,
    timestamps: HashMap<String, u64>,
    step: u64,
    labels: Vec<String>,
}

impl ParserTrainer {
    fn new(labels: Vec<String>) -> Self {
        Self {
            weights: HashMap::new(),
            totals: HashMap::new(),
            timestamps: HashMap::new(),
            step: 0,
            labels,
        }
    }

    fn update(&mut self, features: &[String], gold: &Transition, pred: &Transition) {
        self.step += 1; // Always count for averaging, even when pred is correct
        if gold == pred { return; }
        let gold_key = gold.as_str_key();
        let pred_key = pred.as_str_key();
        for feat in features {
            let gk = format!("{}\x00{}", gold_key, feat);
            let pk = format!("{}\x00{}", pred_key, feat);
            self.lazy_avg(&gk);
            self.lazy_avg(&pk);
            *self.weights.entry(gk).or_insert(0.0) += 1.0;
            *self.weights.entry(pk).or_insert(0.0) -= 1.0;
        }
    }

    fn lazy_avg(&mut self, key: &str) {
        let ts = self.timestamps.entry(key.to_string()).or_insert(0);
        let elapsed = self.step - *ts;
        if elapsed > 0 {
            let w = self.weights.get(key).copied().unwrap_or(0.0);
            *self.totals.entry(key.to_string()).or_insert(0.0) += elapsed as f64 * w;
            *ts = self.step;
        }
    }

    fn finish(mut self) -> ParserModel {
        // Finalise all lazy averages
        let keys: Vec<String> = self.weights.keys().cloned().collect();
        for key in &keys {
            let ts = *self.timestamps.get(key).unwrap_or(&0);
            let elapsed = self.step - ts;
            let w = self.weights.get(key).copied().unwrap_or(0.0);
            *self.totals.entry(key.clone()).or_insert(0.0) += elapsed as f64 * w;
        }
        let weights: HashMap<String, f64> = self.totals
            .into_iter()
            .filter_map(|(k, v)| {
                let avg = v / self.step.max(1) as f64;
                if avg.abs() > 1e-10 { Some((k, avg)) } else { None }
            })
            .collect();
        ParserModel { weights, labels: self.labels }
    }
}

// ---------------------------------------------------------------------------
// Public training function
// ---------------------------------------------------------------------------

/// Training configuration.
#[derive(Debug, Clone)]
pub struct TrainConfig {
    /// Number of training epochs.
    pub epochs: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self { epochs: 5 }
    }
}

/// Trains a dependency parser from a CoNLL-U–style corpus.
///
/// `corpus` is a list of sentences; each sentence is a list of `ConlluToken`
/// with `head` and `deprel` fields set (the gold annotation).
pub fn train(corpus: &[Vec<ConlluToken>], config: TrainConfig) -> ParserModel {
    // Collect all arc labels
    let mut label_set: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for sent in corpus {
        for tok in sent {
            label_set.insert(tok.deprel.clone());
        }
    }
    let labels: Vec<String> = label_set.into_iter().collect();
    let mut trainer = ParserTrainer::new(labels.clone());

    for _epoch in 0..config.epochs {
        for sent in corpus {
            let n = sent.len();
            let gold_heads: Vec<usize> = sent.iter().map(|t| t.head).collect();
            let gold_labels: Vec<String> = sent.iter().map(|t| t.deprel.clone()).collect();
            let mut state = ParseState::new(n);

            while !state.is_terminal() {
                let features = dep_features(&state, sent);
                let valid = state.valid_transitions(&labels);
                if valid.is_empty() { break; }

                // Build a temporary model snapshot for prediction
                let snap_weights = trainer.weights.clone();
                let snap = ParserModel { weights: snap_weights, labels: labels.clone() };
                let pred = snap.predict(&features, &valid);

                let gold = gold_transition(&state, &gold_heads, &gold_labels, &labels)
                    .unwrap_or_else(|| valid[0].clone());

                trainer.update(&features, &gold, &pred);
                state.apply(&gold);
            }
        }
    }
    trainer.finish()
}

// ---------------------------------------------------------------------------
// DependencyParser
// ---------------------------------------------------------------------------

/// The result of parsing a single sentence.
#[derive(Debug, Clone)]
pub struct ParseResult {
    /// Surface form of each token.
    pub words: Vec<String>,
    /// 0-based head index for each token (virtual root = `words.len()`).
    pub heads: Vec<usize>,
    /// Dependency relation label for each token.
    pub deprels: Vec<String>,
}

/// Arc-eager transition-based dependency parser for Persian text.
pub struct DependencyParser {
    model: Option<ParserModel>,
}

impl DependencyParser {
    /// Creates a parser with no loaded model.
    pub fn new() -> Self {
        Self { model: None }
    }

    /// Returns `true` if a model is loaded.
    pub fn is_loaded(&self) -> bool {
        self.model.is_some()
    }

    /// Loads a previously saved model.
    pub fn load_model(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.model = Some(ParserModel::load(path.as_ref())?);
        Ok(())
    }

    /// Parses a single sentence (as `ConlluToken` slice, head/deprel can be empty).
    pub fn parse(&self, tokens: &[ConlluToken]) -> Result<ParseResult> {
        let model = self.model.as_ref().ok_or(Error::ModelNotLoaded)?;
        let n = tokens.len();
        let mut state = ParseState::new(n);
        while !state.is_terminal() {
            let features = dep_features(&state, tokens);
            let valid = state.valid_transitions(&model.labels);
            if valid.is_empty() { break; }
            let t = model.predict(&features, &valid);
            state.apply(&t);
        }
        let heads: Vec<usize> = (0..n).map(|i| state.heads[i].unwrap_or(n)).collect();
        let deprels: Vec<String> = (0..n).map(|i| state.labels[i].clone()).collect();
        let words: Vec<String> = tokens.iter().map(|t| t.form.clone()).collect();
        Ok(ParseResult { words, heads, deprels })
    }

    /// Downloads a model from the Hugging Face Hub and loads it.
    ///
    /// Requires the `hf-hub` feature.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # #[cfg(feature = "hf-hub")]
    /// # {
    /// use arc_eager::DependencyParser;
    /// let mut parser = DependencyParser::new();
    /// parser.load_from_hub("roshan-research/hazm-dependency-parser", "dep.model").unwrap();
    /// # }
    /// ```
    #[cfg(feature = "hf-hub")]
    pub fn load_from_hub(&mut self, repo_id: &str, filename: &str) -> Result<()> {
        use hf_hub::api::sync::Api;
        let api = Api::new().map_err(|e| Error::Hub(e.to_string()))?;
        let path = api.model(repo_id.to_string()).get(filename).map_err(|e| Error::Hub(e.to_string()))?;
        self.load_model(path)
    }

    /// Parses multiple sentences.
    pub fn parse_sents(&self, sents: &[Vec<ConlluToken>]) -> Result<Vec<ParseResult>> {
        sents.iter().map(|s| self.parse(s)).collect()
    }

    /// Trains and saves a model.
    pub fn train_and_save(
        corpus: &[Vec<ConlluToken>],
        model_path: impl AsRef<Path>,
        config: TrainConfig,
    ) -> Result<()> {
        let model = train(corpus, config);
        model.save(model_path.as_ref())?;
        Ok(())
    }

    /// Trains and immediately loads the model.
    pub fn fit(
        &mut self,
        corpus: &[Vec<ConlluToken>],
        model_path: impl AsRef<Path>,
        config: TrainConfig,
    ) -> Result<()> {
        let path = model_path.as_ref();
        Self::train_and_save(corpus, path, config)?;
        self.load_model(path)
    }

    /// Evaluates Unlabelled Attachment Score (UAS) on a test corpus.
    pub fn evaluate_uas(&self, test: &[Vec<ConlluToken>]) -> Result<f64> {
        let (mut correct, mut total) = (0usize, 0usize);
        for sent in test {
            let result = self.parse(sent)?;
            for (i, tok) in sent.iter().enumerate() {
                if result.heads[i] == tok.head { correct += 1; }
                total += 1;
            }
        }
        Ok(if total == 0 { 1.0 } else { correct as f64 / total as f64 })
    }

    /// Evaluates Labelled Attachment Score (LAS) on a test corpus.
    pub fn evaluate_las(&self, test: &[Vec<ConlluToken>]) -> Result<f64> {
        let (mut correct, mut total) = (0usize, 0usize);
        for sent in test {
            let result = self.parse(sent)?;
            for (i, tok) in sent.iter().enumerate() {
                if result.heads[i] == tok.head && result.deprels[i] == tok.deprel {
                    correct += 1;
                }
                total += 1;
            }
        }
        Ok(if total == 0 { 1.0 } else { correct as f64 / total as f64 })
    }
}

impl Default for DependencyParser {
    fn default() -> Self {
        Self::new()
    }
}
