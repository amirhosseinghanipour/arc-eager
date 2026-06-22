//! CoNLL-U format reader/writer.
//!
//! Handles the 10-column Universal Dependencies format:
//! `ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC`

use crate::error::{Error, Result};

/// A single CoNLL-U token.
#[derive(Debug, Clone)]
pub struct ConlluToken {
    /// 1-based token index within the sentence.
    pub id: usize,
    /// Surface form.
    pub form: String,
    /// Lemma (or `_`).
    pub lemma: String,
    /// Universal POS tag.
    pub upos: String,
    /// Language-specific POS tag (or `_`).
    pub xpos: String,
    /// Morphological features (or `_`).
    pub feats: String,
    /// Head index (0 = root).
    pub head: usize,
    /// Dependency relation.
    pub deprel: String,
}

impl ConlluToken {
    fn parse(line: &str) -> Result<Option<Self>> {
        if line.starts_with('#') || line.trim().is_empty() {
            return Ok(None);
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 8 {
            return Err(Error::MalformedConllu(line.to_string()));
        }
        // Skip multi-word tokens (e.g., "1-2") and empty nodes ("1.1")
        if cols[0].contains('-') || cols[0].contains('.') {
            return Ok(None);
        }
        let id: usize = cols[0].parse().map_err(|_| Error::MalformedConllu(line.to_string()))?;
        let head: usize = cols[6].parse().unwrap_or(0);
        Ok(Some(ConlluToken {
            id,
            form: cols[1].to_string(),
            lemma: cols[2].to_string(),
            upos: cols[3].to_string(),
            xpos: cols[4].to_string(),
            feats: cols[5].to_string(),
            head,
            deprel: cols[7].to_string(),
        }))
    }
}

/// Reads CoNLL-U text into sentences (each sentence is a `Vec<ConlluToken>`).
pub fn read_conllu(text: &str) -> Result<Vec<Vec<ConlluToken>>> {
    let mut sents = Vec::new();
    let mut cur: Vec<ConlluToken> = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            if !cur.is_empty() {
                sents.push(std::mem::take(&mut cur));
            }
        } else if let Some(tok) = ConlluToken::parse(line)? {
            cur.push(tok);
        }
    }
    if !cur.is_empty() {
        sents.push(cur);
    }
    Ok(sents)
}

/// Formats a parsed sentence back to CoNLL-U text.
///
/// `heads[i]` and `deprels[i]` carry the parser output for token `i`.
pub fn write_conllu(tokens: &[ConlluToken], heads: &[usize], deprels: &[String]) -> String {
    let mut out = String::new();
    for (tok, (head, deprel)) in tokens.iter().zip(heads.iter().zip(deprels.iter())) {
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t_\t_\n",
            tok.id, tok.form, tok.lemma, tok.upos, tok.xpos, tok.feats, head, deprel
        ));
    }
    out
}
