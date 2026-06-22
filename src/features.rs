//! Feature extraction for arc-eager dependency parsing.
//!
//! Features are computed from the top of the stack and the front of the buffer,
//! matching the standard feature template used by MaltParser.

use crate::parser::ParseState;

fn word(tokens: &[crate::conllu::ConlluToken], idx: Option<usize>) -> &str {
    idx.and_then(|i| tokens.get(i)).map(|t| t.form.as_str()).unwrap_or("_NULL_")
}

fn pos(tokens: &[crate::conllu::ConlluToken], idx: Option<usize>) -> &str {
    idx.and_then(|i| tokens.get(i)).map(|t| t.upos.as_str()).unwrap_or("_NULL_")
}

fn lemma(tokens: &[crate::conllu::ConlluToken], idx: Option<usize>) -> &str {
    idx.and_then(|i| tokens.get(i)).map(|t| t.lemma.as_str()).unwrap_or("_NULL_")
}

/// Extracts features from the current `ParseState`.
///
/// Uses a window of stack-top-2, stack-top-1, stack-top, buffer[0], buffer[1],
/// buffer[2] and their left/right dependents — the standard MaltParser feature set.
pub fn dep_features(state: &ParseState, tokens: &[crate::conllu::ConlluToken]) -> Vec<String> {
    // Stack: s0 = top, s1 = one below, s2 = two below
    let s0 = state.stack.last().copied();
    let s1 = if state.stack.len() >= 2 { Some(state.stack[state.stack.len() - 2]) } else { None };
    let s2 = if state.stack.len() >= 3 { Some(state.stack[state.stack.len() - 3]) } else { None };
    // Buffer: b0, b1, b2
    let b0 = state.buffer.front().copied();
    let b1 = if state.buffer.len() >= 2 { Some(state.buffer[1]) } else { None };
    let b2 = if state.buffer.len() >= 3 { Some(state.buffer[2]) } else { None };

    // Left/right dependents of s0 and b0
    let s0_lc = state.left_dep(s0);
    let s0_rc = state.right_dep(s0);
    let b0_lc = state.left_dep(b0);

    let mut f = vec![
        // Single token — word
        format!("s0w={}", word(tokens, s0)),
        format!("s1w={}", word(tokens, s1)),
        format!("s2w={}", word(tokens, s2)),
        format!("b0w={}", word(tokens, b0)),
        format!("b1w={}", word(tokens, b1)),
        format!("b2w={}", word(tokens, b2)),
        // Single token — POS
        format!("s0p={}", pos(tokens, s0)),
        format!("s1p={}", pos(tokens, s1)),
        format!("s2p={}", pos(tokens, s2)),
        format!("b0p={}", pos(tokens, b0)),
        format!("b1p={}", pos(tokens, b1)),
        format!("b2p={}", pos(tokens, b2)),
        // Single token — lemma
        format!("s0l={}", lemma(tokens, s0)),
        format!("b0l={}", lemma(tokens, b0)),
        // Word+POS pairs
        format!("s0wp={}+{}", word(tokens, s0), pos(tokens, s0)),
        format!("b0wp={}+{}", word(tokens, b0), pos(tokens, b0)),
        // POS pairs
        format!("s0p+b0p={}+{}", pos(tokens, s0), pos(tokens, b0)),
        format!("s1p+s0p={}+{}", pos(tokens, s1), pos(tokens, s0)),
        format!("s0p+b0p+b1p={}+{}+{}", pos(tokens, s0), pos(tokens, b0), pos(tokens, b1)),
        format!("s1p+s0p+b0p={}+{}+{}", pos(tokens, s1), pos(tokens, s0), pos(tokens, b0)),
        // Word+POS pairs across stack/buffer
        format!("s0w+b0w={}+{}", word(tokens, s0), word(tokens, b0)),
        format!("s0p+b0w={}+{}", pos(tokens, s0), word(tokens, b0)),
        format!("s0w+b0p={}+{}", word(tokens, s0), pos(tokens, b0)),
        // Dependents of s0 and b0
        format!("s0_lc_p={}", pos(tokens, s0_lc)),
        format!("s0_rc_p={}", pos(tokens, s0_rc)),
        format!("b0_lc_p={}", pos(tokens, b0_lc)),
        format!("s0_lc_w={}", word(tokens, s0_lc)),
        format!("s0_rc_w={}", word(tokens, s0_rc)),
        // Stack depth (coarse)
        format!("stack_depth={}", state.stack.len().min(5)),
    ];

    // Dependency label of already-attached dependents
    if let Some(idx) = s0_lc {
        f.push(format!("s0_lc_dep={}", state.dep_label(idx)));
    }
    if let Some(idx) = s0_rc {
        f.push(format!("s0_rc_dep={}", state.dep_label(idx)));
    }

    f
}
