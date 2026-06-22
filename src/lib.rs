//! # arc-eager
//!
//! Arc-eager transition-based dependency parser for Persian text.
//!
//! Implements the arc-eager system (Nivre 2003) with an averaged structured
//! perceptron trained by static oracle, with dynamic-oracle fall-back.
//!
//! ## Quick start — parsing
//!
//! ```no_run
//! use arc_eager::{DependencyParser, conllu::read_conllu};
//!
//! let mut parser = DependencyParser::new();
//! parser.load_model("dep.model").unwrap();
//!
//! let conllu_text = std::fs::read_to_string("sentence.conllu").unwrap();
//! let sents = read_conllu(&conllu_text).unwrap();
//! let results = parser.parse_sents(&sents).unwrap();
//! for res in &results {
//!     for (i, word) in res.words.iter().enumerate() {
//!         println!("{}\t{}\t{}", word, res.heads[i], res.deprels[i]);
//!     }
//! }
//! ```
//!
//! ## Training
//!
//! ```no_run
//! use arc_eager::{DependencyParser, conllu::read_conllu, parser::TrainConfig};
//!
//! let text = std::fs::read_to_string("train.conllu").unwrap();
//! let corpus = read_conllu(&text).unwrap();
//! DependencyParser::train_and_save(&corpus, "dep.model", TrainConfig::default()).unwrap();
//! ```

#![warn(missing_docs)]

pub mod conllu;
/// Error types for arc-eager.
pub mod error;
pub(crate) mod features;
pub mod parser;

pub use error::{Error, Result};
pub use conllu::{ConlluToken, read_conllu, write_conllu};
pub use parser::{DependencyParser, ParseResult, Transition, TrainConfig};
