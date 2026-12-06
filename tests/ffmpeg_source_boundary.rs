//! Guard every Rust source, including new files and variable-program wrappers.
//! Only the shared media boundary may launch FFmpeg. Test fixtures are excluded
//! by their cfg(test) items, not by truncating a file at its first cfg attribute.
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone)]
struct Token {
    text: String,
    literal: bool,
}

/// Small lexical scanner: strings remain opaque single tokens, comments vanish,
/// and delimiters in fixture scripts cannot affect cfg item boundaries.
fn tokens(source: &str) -> Vec<Token> {
    let bytes = source.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i..].starts_with(b"//") {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i..].starts_with(b"/*") {
            let mut depth = 1;
            i += 2;
            while depth > 0 {
                assert!(i < bytes.len(), "unclosed comment");
                if bytes[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if bytes[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // r"...", r#"..."#, br#"..."#, and ordinary/byte strings.
        let start = i;
        let mut prefix = i;
        if bytes[prefix] == b'b' {
            prefix += 1;
        }
        if bytes.get(prefix) == Some(&b'r') {
            let hash_start = prefix + 1;
            let mut quote = hash_start;
            while bytes.get(quote) == Some(&b'#') {
                quote += 1;
            }
            if bytes.get(quote) == Some(&b'"') {
                let closing = format!("\"{}", "#".repeat(quote - hash_start));
                let body = quote + 1;
                let end = source[body..].find(&closing).expect("unclosed raw string") + body;
                out.push(Token {
                    text: source[body..end].into(),
                    literal: true,
                });
                i = end + closing.len();
                continue;
            }
        }
        if bytes.get(prefix) == Some(&b'"') {
            i = prefix + 1;
            let body = i;
            while bytes.get(i) != Some(&b'"') {
                assert!(i < bytes.len(), "unclosed string");
                i += if bytes[i] == b'\\' { 2 } else { 1 };
            }
            out.push(Token {
                text: source[body..i].into(),
                literal: true,
            });
            i += 1;
            continue;
        }
        // Char literals, while leaving lifetimes as ordinary tokens.
        if bytes[i] == b'\'' {
            let rest = &source[i + 1..];
            let len = rest.chars().next().unwrap().len_utf8();
            let end = if bytes.get(i + 1) == Some(&b'\\') {
                let end = match bytes.get(i + 2) {
                    Some(b'x') => i + 5,
                    Some(b'u') => source[i + 3..]
                        .find('}')
                        .map_or(bytes.len(), |at| i + 4 + at),
                    Some(_) => i + 3,
                    None => bytes.len(),
                };
                (bytes.get(end) == Some(&b'\'')).then_some(end)
            } else if bytes.get(i + 1 + len) == Some(&b'\'') {
                Some(i + 1 + len)
            } else {
                None
            };
            if let Some(end) = end {
                out.push(Token {
                    text: source[i + 1..end].into(),
                    literal: true,
                });
                i = end + 1;
                continue;
            }
        }
        if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
        } else {
            i += source[i..].chars().next().unwrap().len_utf8();
        }
        out.push(Token {
            text: source[start..i].into(),
            literal: false,
        });
    }
    out
}

fn matches(tokens: &[Token], words: &[&str]) -> bool {
    tokens.len() >= words.len()
        && tokens
            .iter()
            .zip(words)
            .all(|(token, word)| !token.literal && token.text == *word)
}
fn group_end(tokens: &[Token], start: usize) -> usize {
    let mut stack: Vec<&str> = Vec::new();
    for (i, token) in tokens.iter().enumerate().skip(start) {
        if token.literal {
            continue;
        }
        match token.text.as_str() {
            "(" => stack.push(")"),
            "[" => stack.push("]"),
            "{" => stack.push("}"),
            ")" | "]" | "}" => {
                assert_eq!(stack.pop(), Some(token.text.as_str()), "unbalanced source");
                if stack.is_empty() {
                    return i + 1;
                }
            }
            _ => {}
        }
    }
    panic!("unclosed source group")
}

fn production(tokens: &[Token]) -> Vec<Token> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if matches(&tokens[i..], &["#", "[", "cfg", "(", "test", ")", "]"]) {
            i += 7;
            // Skip attributes attached to the same test-only item.
            while matches(&tokens[i..], &["#", "["]) {
                i = group_end(tokens, i + 1);
            }
            while i < tokens.len() {
                if !tokens[i].literal && tokens[i].text == "{" {
                    i = group_end(tokens, i);
                    break;
                }
                if !tokens[i].literal && [";", ","].contains(&tokens[i].text.as_str()) {
                    i += 1;
                    break;
                }
                // Function parameters and enum tuple variants may have groups.
                if !tokens[i].literal && ["(", "["].contains(&tokens[i].text.as_str()) {
                    i = group_end(tokens, i);
                } else {
                    i += 1;
                }
            }
        } else {
            out.push(tokens[i].clone());
            i += 1;
        }
    }
    out
}

fn violations(path: &str, source: &str) -> Vec<String> {
    let tokens = production(&tokens(source));
    let mut errors = Vec::new();
    if path == "process.rs" {
        let constructors = tokens
            .windows(7)
            .filter(|w| matches(w, &["Command", ":", ":", "new", "(", "program", ")"]))
            .count();
        let commands = tokens
            .iter()
            .filter(|t| !t.literal && t.text == "Command")
            .count();
        if constructors != 1 || commands != 2 {
            errors.push("unreviewed generic subprocess constructor".into());
        }
    }
    for (i, token) in tokens.iter().enumerate() {
        let tail = &tokens[i..];
        if matches(tail, &["Command", ":", ":", "new"]) && path != "process.rs" {
            errors.push("subprocess Command outside process.rs (including aliases)".into());
        }
        if path == "ffmpeg.rs" {
            continue;
        }
        if path == "process.rs" {
            if token.literal && ["ffmpeg", "ffprobe"].contains(&token.text.as_str()) {
                errors.push("media program outside ffmpeg.rs".into());
            }
            continue;
        }
        if token.literal
            && (token.text.contains("subprocess.Popen(") || token.text.contains("subprocess.run("))
        {
            errors.push("generated subprocess runner outside ffmpeg.rs".into());
        }
        if token.literal
            && (token.text == "-i"
                || token.text == "-format_whitelist"
                || token.text == "-protocol_whitelist")
        {
            errors.push("input argument outside the shared FFmpeg input builder".into());
        }
        if matches(tail, &["process", "as"]) {
            errors.push("aliased process module can hide a subprocess wrapper".into());
        }
        if matches(tail, &["process", ":", ":"]) {
            let member = tokens.get(i + 3).map(|t| t.text.as_str()).unwrap_or("");
            match member {
                "args" | "CleanupGuard" | "Output" | "exit" => {}
                "run" if path == "main.rs" && matches(&tokens[i+4..], &["("]) && tokens.get(i+5).is_some_and(|t| t.literal && ["hyperframes", "node"].contains(&t.text.as_str())) => {}
                _ => errors.push(format!("unreviewed process entry {member}; variable programs and wrappers must use ffmpeg.rs")),
            }
        }
    }
    errors
}

fn sources(root: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            sources(&path, files);
        } else if path.extension().is_some_and(|e| e == "rs") {
            files.push(path);
        }
    }
}

#[test]
fn production_ffmpeg_invocations_stay_inside_shared_boundary() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    // These external modules are fixtures only, and their cfg gates are checked
    // here explicitly. No filename-based blanket exemption for future sources.
    for (parent, module) in [
        ("lib.rs", "test_tls"),
        ("project.rs", "tests"),
        ("describe.rs", "tests"),
    ] {
        let source = fs::read_to_string(root.join(parent)).unwrap();
        let ts = tokens(&source);
        assert!(ts.windows(10).any(|w| matches(
            w,
            &["#", "[", "cfg", "(", "test", ")", "]", "mod"]
        ) && w[8].text == module
            && w[9].text == ";"));
    }
    let mut files = Vec::new();
    sources(&root, &mut files);
    for file in files {
        let relative = file.strip_prefix(&root).unwrap().to_str().unwrap();
        if ["test_tls.rs", "project/tests.rs", "describe/tests.rs"].contains(&relative) {
            continue;
        }
        let source = fs::read_to_string(&file).unwrap();
        let errors = violations(relative, &source);
        assert!(
            errors.is_empty(),
            "{}: {}",
            file.display(),
            errors.join("; ")
        );
    }
}

#[test]
fn source_guard_detects_variable_programs_wrappers_and_new_sources() {
    for source in [
        "fn launch(program: &str) { crate::process::run(program, args, timeout, limit); }",
        "use crate::process::run as launch; fn decode() { launch(program, args, t, l); }",
        "use crate::process as runner; fn decode() { runner::run(program, args, t, l); }",
        "use std::process::Command as C; fn decode() { C::new(program); }",
        "fn decode() { process::run_any_status(program, args, t, l); }",
        "fn generator() { let code = r#\"subprocess.Popen([program, *args])\"#; }",
        "enum Source { #[cfg(test)] Lavfi(&'static str), Device } impl Source { fn f() { process::run(program,args,t,l); } }",
        "fn decode() { let args = [\"-i\", source]; ffmpeg::run(args, t, l); }",
        "#[cfg(test)] mod fixtures { fn f() { Command::new(\"ffmpeg\"); } } fn decode() { process::run(program, args, t, l); }",
    ] {
        assert!(
            !violations("new/source.rs", source).is_empty(),
            "missed {source}"
        );
    }
    assert!(violations("analysis.rs", "#[cfg(test)] mod fixtures { fn f() { Command::new(\"ffmpeg\"); } } fn production() { ffmpeg::run(args,t,l); }").is_empty());
    assert!(violations("transcript.rs", "fn production() { ffmpeg::run(args,t,l); } #[cfg(test)] mod fixtures { fn f() { Command::new(\"ffmpeg\"); } }").is_empty());
}
