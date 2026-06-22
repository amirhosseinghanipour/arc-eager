use arc_eager::{
    conllu::{read_conllu, ConlluToken},
    DependencyParser,
    parser::TrainConfig,
};

// Helpers ----------------------------------------------------------------

/// Builds a single 3-token sentence (علی رفت .) with head indices in the
/// parser's internal 0-based convention (n = virtual root).
///
/// Structure:  علی --nsubj--> رفت <--root-- ROOT,  . --punct--> رفت
/// 0-based:     head[0]=1      head[1]=3(root)        head[2]=1
fn sentence() -> Vec<ConlluToken> {
    let n = 3; // virtual root = 3
    vec![
        ConlluToken { id: 1, form: "علی".into(),  lemma: "علی".into(), upos: "NOUN".into(), xpos: "_".into(), feats: "_".into(), head: 1,   deprel: "nsubj".into() },
        ConlluToken { id: 2, form: "رفت".into(),  lemma: "رفتن".into(), upos: "VERB".into(), xpos: "_".into(), feats: "_".into(), head: n,   deprel: "root".into()  },
        ConlluToken { id: 3, form: ".".into(),    lemma: ".".into(),   upos: "PUNCT".into(), xpos: "_".into(), feats: "_".into(), head: 1,   deprel: "punct".into() },
    ]
}

fn corpus(n: usize) -> Vec<Vec<ConlluToken>> {
    vec![sentence(); n]
}

fn tmp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(name)
}

// Tests ------------------------------------------------------------------

#[test]
fn train_save_load_parse_cycle() {
    let path = tmp_path("arc_eager_train_parse.json");
    DependencyParser::train_and_save(&corpus(50), &path, TrainConfig { epochs: 10 }).unwrap();

    let mut parser = DependencyParser::new();
    parser.load_model(&path).unwrap();

    let result = parser.parse(&sentence()).unwrap();

    assert_eq!(result.words, vec!["علی", "رفت", "."]);
    assert_eq!(result.heads.len(), 3);
    assert_eq!(result.deprels.len(), 3);

    // Verify exact structure learned from training data
    assert_eq!(result.heads[0], 1,    "علی should attach to رفت (idx 1)");
    assert_eq!(result.heads[1], 3,    "رفت should attach to virtual root (idx 3)");
    assert_eq!(result.heads[2], 1,    ". should attach to رفت (idx 1)");
    assert_eq!(result.deprels[0], "nsubj");
    assert_eq!(result.deprels[1], "root");
    assert_eq!(result.deprels[2], "punct");

    std::fs::remove_file(&path).ok();
}

#[test]
fn evaluate_uas_on_training_data() {
    let data = corpus(50);
    let path = tmp_path("arc_eager_uas.json");
    DependencyParser::train_and_save(&data, &path, TrainConfig { epochs: 10 }).unwrap();

    let mut parser = DependencyParser::new();
    parser.load_model(&path).unwrap();

    let uas = parser.evaluate_uas(&data).unwrap();
    assert_eq!(uas, 1.0, "UAS on training data should be 1.0, got {uas}");

    std::fs::remove_file(&path).ok();
}

#[test]
fn evaluate_las_on_training_data() {
    let data = corpus(50);
    let path = tmp_path("arc_eager_las.json");
    DependencyParser::train_and_save(&data, &path, TrainConfig { epochs: 10 }).unwrap();

    let mut parser = DependencyParser::new();
    parser.load_model(&path).unwrap();

    let las = parser.evaluate_las(&data).unwrap();
    assert_eq!(las, 1.0, "LAS on training data should be 1.0, got {las}");

    std::fs::remove_file(&path).ok();
}

#[test]
fn model_not_loaded_returns_error() {
    let parser = DependencyParser::new();
    assert!(parser.parse(&sentence()).is_err());
}

#[test]
fn conllu_roundtrip_via_read_conllu() {
    let text = "\
1\tعلی\tعلی\tNOUN\t_\t_\t2\tnsubj\t_\t_
2\tرفت\tرفتن\tVERB\t_\t_\t0\troot\t_\t_
3\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_

";
    let sents = read_conllu(text).unwrap();
    assert_eq!(sents.len(), 1);
    let sent = &sents[0];
    assert_eq!(sent.len(), 3);
    assert_eq!(sent[0].form, "علی");
    assert_eq!(sent[1].upos, "VERB");
    assert_eq!(sent[2].head, 2);   // CoNLL-U 1-based: head=2 means token 2 (رفت)
    assert_eq!(sent[2].deprel, "punct");
}

#[test]
fn parse_sents_matches_individual_parse_calls() {
    let path = tmp_path("arc_eager_sents.json");
    DependencyParser::train_and_save(&corpus(50), &path, TrainConfig { epochs: 10 }).unwrap();

    let mut parser = DependencyParser::new();
    parser.load_model(&path).unwrap();

    let sents = corpus(3);
    let batch = parser.parse_sents(&sents).unwrap();
    let singles: Vec<_> = sents.iter().map(|s| parser.parse(s).unwrap()).collect();

    for (b, s) in batch.iter().zip(singles.iter()) {
        assert_eq!(b.heads, s.heads);
        assert_eq!(b.deprels, s.deprels);
    }
    std::fs::remove_file(&path).ok();
}
