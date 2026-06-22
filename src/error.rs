use thiserror::Error;

/// Errors from arc-eager.
#[derive(Debug, Error)]
pub enum Error {
    /// No model has been loaded.
    #[error("parser model is not loaded — call load_model() first")]
    ModelNotLoaded,
    /// Malformed CoNLL-U input line.
    #[error("malformed CoNLL-U line: {0}")]
    MalformedConllu(String),
    /// I/O error while reading or writing a model file.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Model (de)serialisation error.
    #[error("model serialisation error: {0}")]
    Json(#[from] serde_json::Error),
    /// Hugging Face Hub download failed.
    #[cfg(feature = "hf-hub")]
    #[error("Hugging Face Hub error: {0}")]
    Hub(String),
}

/// Convenience alias.
pub type Result<T> = std::result::Result<T, Error>;
