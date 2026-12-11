use crate::error::{Error, Result};
use unicode_normalization::UnicodeNormalization;

/// Special tokens inserted at sequence boundaries.
pub const BOS: &str = "<BOS>";
pub const EOS: &str = "<EOS>";

/// A tokenized document: sequence of token strings, including BOS/EOS sentinels.
#[derive(Debug, Clone)]
pub struct Document {
    pub tokens: Vec<String>,
}

/// Ingest and tokenize all .txt files from multiple directories.
/// Directories are processed in order; files within each directory are sorted by name.
pub fn ingest_dirs(paths: &[String]) -> Result<Vec<Document>> {
    let mut docs = Vec::new();
    for path in paths {
        docs.extend(ingest_dir(path)?);
    }
    Ok(docs)
}

/// Ingest and tokenize all .txt files in a directory.
pub fn ingest_dir(path: &str) -> Result<Vec<Document>> {
    let mut docs = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(path)
        .map_err(|e| Error::Build(format!("read_dir {}: {}", path, e)))?
        .filter_map(|e| e.ok())
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let p = entry.path();
        if p.extension().map(|e| e == "txt").unwrap_or(false) {
            let content = std::fs::read_to_string(&p)
                .map_err(|e| Error::Build(format!("read {}: {}", p.display(), e)))?;
            docs.push(tokenize(&content));
        }
    }
    if docs.is_empty() {
        return Err(Error::Build(format!("no .txt files found in {}", path)));
    }
    Ok(docs)
}

/// Tokenize raw text into a Document.
///
/// Steps:
/// 1. Unicode NFC normalization.
/// 2. Split into tokens: whitespace-delimited, but punctuation characters
///    (.,!?;:(){}[]\"'`- and Unicode dashes/ellipsis) are split into their own tokens.
/// 3. Wrap with BOS / EOS sentinels.
pub fn tokenize(text: &str) -> Document {
    let normalized = text.nfc().collect::<String>();

    // Split on whitespace, then split punctuation from each chunk
    let mut tokens: Vec<String> = Vec::new();
    for chunk in normalized.split_whitespace() {
        split_punctuation(chunk, &mut tokens);
    }

    // Wrap with BOS/EOS
    let mut wrapped = Vec::with_capacity(tokens.len() + 2);
    wrapped.push(BOS.to_string());
    wrapped.extend(tokens);
    wrapped.push(EOS.to_string());

    Document { tokens: wrapped }
}

/// Split punctuation off a whitespace-delimited chunk.
/// E.g. "hello," → ["hello", ","], "word." → ["word", "."]
fn split_punctuation(chunk: &str, out: &mut Vec<String>) {
    // Collect leading/trailing punctuation runs + inner word
    let chars: Vec<char> = chunk.chars().collect();
    if chars.is_empty() {
        return;
    }

    let mut start = 0;
    let mut end = chars.len();

    // Strip leading punctuation
    while start < end && is_punct(chars[start]) {
        out.push(chars[start].to_string());
        start += 1;
    }

    // Strip trailing punctuation
    while end > start && is_punct(chars[end - 1]) {
        end -= 1;
    }

    // Emit the word core if any
    if start < end {
        let word: String = chars[start..end].iter().collect();
        if !word.is_empty() {
            out.push(word);
        }
    }

    // Emit trailing punctuation
    for ch in chars.iter().skip(end) {
        out.push(ch.to_string());
    }
}

fn is_punct(c: char) -> bool {
    matches!(
        c,
        '.' | ',' | '!' | '?' | ';' | ':' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`' | '-' | '—' | '–' | '…'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_simple() {
        let doc = tokenize("Hello, world!");
        assert!(doc.tokens.contains(&"<BOS>".to_string()));
        assert!(doc.tokens.contains(&"<EOS>".to_string()));
        assert!(doc.tokens.contains(&"Hello".to_string()));
        assert!(doc.tokens.contains(&",".to_string()));
        assert!(doc.tokens.contains(&"world".to_string()));
        assert!(doc.tokens.contains(&"!".to_string()));
    }

    #[test]
    fn tokenize_preserves_order() {
        let doc = tokenize("Hi there.");
        let cleaned: Vec<&str> = doc
            .tokens
            .iter()
            .filter(|t| *t != BOS && *t != EOS)
            .map(|s| s.as_str())
            .collect();
        assert_eq!(cleaned, vec!["Hi", "there", "."]);
    }

    #[test]
    fn tokenize_unicode_normalization() {
        // NFC normalization: NFD decomposed input must become NFC composed output.
        let doc = tokenize("cafe\u{0301} re\u{0301}sume\u{0301}");
        let words: Vec<&str> = doc.tokens.iter().map(|s| s.as_str()).collect();
        assert!(words.contains(&"café"));
        assert!(words.contains(&"résumé"));
        assert!(!words.contains(&"cafe\u{0301}"));
    }
}
