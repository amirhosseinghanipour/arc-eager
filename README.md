# arc-eager

Arc-eager transition-based dependency parser for Persian text, implemented in Rust.

Implements the arc-eager transition system (Nivre 2003) with an averaged structured
perceptron trained by a dynamic oracle (Goldberg & Nivre 2012). Feature templates
follow the standard MaltParser set. Input and output use the
[CoNLL-U](https://universaldependencies.org/format.html) format.

## Features

- Arc-eager transition system with Shift / LeftArc / RightArc / Reduce transitions
- Averaged structured perceptron with dynamic oracle training
- MaltParser-compatible feature template (word, lemma, POS, dependent labels)
- CoNLL-U reader and writer included
- No external NLP dependencies — pure Rust

## Installation

```toml
[dependencies]
arc-eager = "0.1"
```

## Usage

### Parsing

```rust
use arc_eager::{DependencyParser, conllu::read_conllu};

let mut parser = DependencyParser::new();
parser.load_model("dep.model")?;

let text = std::fs::read_to_string("input.conllu")?;
let sentences = read_conllu(&text)?;
let results = parser.parse_sents(&sentences)?;

for result in &results {
    for (i, word) in result.words.iter().enumerate() {
        println!("{}\t{}\t{}", word, result.heads[i], result.deprels[i]);
    }
}
```

### Training

```rust
use arc_eager::{DependencyParser, conllu::read_conllu, parser::TrainConfig};

let text = std::fs::read_to_string("train.conllu")?;
let corpus = read_conllu(&text)?;

DependencyParser::train_and_save(
    &corpus,
    "dep.model",
    TrainConfig { epochs: 15 },
)?;
```

### Evaluation

```rust
let uas = parser.evaluate_uas(&test_corpus)?;
let las = parser.evaluate_las(&test_corpus)?;
println!("UAS: {:.2}  LAS: {:.2}", uas, las);
```

## Input format

The parser accepts standard CoNLL-U files. Each token line must have at least
eight tab-separated columns: `ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL`.
Comment lines (`#`) and multi-word tokens (`1-2`) are silently skipped.

## References

- Nivre, J. (2003). An efficient algorithm for projective dependency parsing.
  *Proceedings of IWPT*.
- Goldberg, Y. & Nivre, J. (2012). A dynamic oracle for arc-eager dependency
  parsing. *Proceedings of COLING*.

## License

MIT — see [LICENSE](LICENSE).
