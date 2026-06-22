# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-06-23

### Added

- Optional `hf-hub` feature for downloading models directly from the Hugging Face Hub.
- `DependencyParser::load_from_hub(repo_id, filename)` method (requires `hf-hub` feature).
- `Error::Hub(String)` variant for Hugging Face Hub download failures (gated behind `hf-hub` feature).

## [0.1.0] - 2026-06-23

### Added

- Initial release of the arc-eager transition-based dependency parser.
- `DependencyParser` with arc-eager transition system using the MaltParser feature template.
- Model serialisation/deserialisation via `serde` and `serde_json`.
- CoNLL-U token support (`ConlluToken`) and `ParseResult` output type.
- `parse` and `parse_sents` methods for single and batch sentence parsing.
- Custom `Error` type with variants for I/O and JSON serialisation errors.
