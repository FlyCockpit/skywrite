//! Every HTTPS client offers hybrid post-quantum key exchange first.
//!
//! Skywrite builds its clients (OpenRouter, custom providers, generation,
//! S3/R2, model and font downloads, public-URL checks) with reqwest's default
//! Rustls configuration, so the effective key-exchange order is the default
//! of the aws-lc-rs provider in the rustls that Cargo.toml requires (0.23.49
//! or later): X25519MLKEM768, then P-384, X25519 and P-256. These tests read
//! the first ClientHello that reqwest really sends to a loopback listener, so
//! they fail if rustls changes that order, if reqwest moves to another rustls
//! than the one Cargo.toml requires, or if a client overrides the TLS
//! configuration.
use rustls::NamedGroup;
use std::io::{ErrorKind, Read};
use std::net::TcpListener;
use std::path::Path;
use std::time::{Duration, Instant};

const X25519MLKEM768: u16 = 0x11ec;
const X25519: u16 = 0x001d;
const SECP256R1: u16 = 0x0017;
const SECP384R1: u16 = 0x0018;
/// ML-KEM-768 encapsulation key (1184 bytes) + X25519 public key (32 bytes).
const X25519MLKEM768_CLIENT_SHARE: usize = 1216;
/// Uncompressed P-384 point: 0x04 + two 48-byte coordinates.
const SECP384R1_CLIENT_SHARE: usize = 97;

#[derive(Debug)]
struct Offer {
    supported_groups: Vec<u16>,
    /// (group, key share length) in ClientHello order.
    key_shares: Vec<(u16, usize)>,
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([bytes[at], bytes[at + 1]])
}

/// Reads one ClientHello from `listener` (reassembling handshake records),
/// then drops the connection so the client fails without a handshake.
/// Waiting for the connection and reading it are both bounded.
fn capture_client_hello(listener: TcpListener) -> Offer {
    listener.set_nonblocking(true).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut socket = loop {
        match listener.accept() {
            Ok((socket, _)) => break socket,
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                assert!(Instant::now() < deadline, "no client connected");
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(error) => panic!("accept: {error}"),
        }
    };
    socket.set_nonblocking(false).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut handshake = Vec::new();
    loop {
        let mut header = [0u8; 5];
        socket.read_exact(&mut header).unwrap();
        assert_eq!(header[0], 22, "expected a TLS handshake record");
        let mut body = vec![0u8; usize::from(u16_at(&header, 3))];
        socket.read_exact(&mut body).unwrap();
        handshake.extend_from_slice(&body);
        if handshake.len() >= 4 {
            let length = u32::from_be_bytes([0, handshake[1], handshake[2], handshake[3]]);
            if handshake.len() >= 4 + length as usize {
                assert_eq!(handshake.len(), 4 + length as usize, "one ClientHello");
                break;
            }
        }
        assert!(handshake.len() < 64 * 1024, "ClientHello too large");
    }
    assert_eq!(handshake[0], 1, "expected a ClientHello");
    let hello = &handshake[4..];
    // legacy_version (2) + random (32), then session id, cipher suites, compression.
    let mut at = 34;
    at += 1 + usize::from(hello[at]);
    at += 2 + usize::from(u16_at(hello, at));
    at += 1 + usize::from(hello[at]);
    let extensions_end = at + 2 + usize::from(u16_at(hello, at));
    assert_eq!(
        extensions_end,
        hello.len(),
        "extensions end the ClientHello"
    );
    at += 2;
    let mut offer = Offer {
        supported_groups: Vec::new(),
        key_shares: Vec::new(),
    };
    while at < extensions_end {
        let kind = u16_at(hello, at);
        let data = &hello[at + 4..at + 4 + usize::from(u16_at(hello, at + 2))];
        at += 4 + data.len();
        match kind {
            0x000a => {
                let list = &data[2..];
                assert_eq!(list.len(), usize::from(u16_at(data, 0)));
                assert_eq!(list.len() % 2, 0);
                offer.supported_groups = list.chunks(2).map(|g| u16_at(g, 0)).collect();
            }
            0x0033 => {
                assert_eq!(data.len(), 2 + usize::from(u16_at(data, 0)));
                let mut share = 2;
                while share < data.len() {
                    let length = usize::from(u16_at(data, share + 2));
                    offer.key_shares.push((u16_at(data, share), length));
                    share += 4 + length;
                }
                assert_eq!(share, data.len(), "key shares fill the extension");
            }
            _ => {}
        }
    }
    offer
}

fn assert_prefers_hybrid(offer: &Offer) {
    assert_eq!(
        offer.supported_groups,
        [X25519MLKEM768, SECP384R1, X25519, SECP256R1],
        "{offer:?}"
    );
    assert_eq!(
        offer.key_shares,
        [
            (X25519MLKEM768, X25519MLKEM768_CLIENT_SHARE),
            (SECP384R1, SECP384R1_CLIENT_SHARE)
        ],
        "the first ClientHello must carry the hybrid share and a classical P-384 fallback"
    );
}

#[test]
fn default_provider_lists_x25519mlkem768_first() {
    let groups: Vec<NamedGroup> = rustls::crypto::aws_lc_rs::default_provider()
        .kx_groups
        .iter()
        .map(|group| group.name())
        .collect();
    assert_eq!(
        groups,
        [
            NamedGroup::X25519MLKEM768,
            NamedGroup::secp384r1,
            NamedGroup::X25519,
            NamedGroup::secp256r1,
        ]
    );
}

#[test]
fn blocking_client_hello_offers_x25519mlkem768_first() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || capture_client_hello(listener));
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    assert!(client.get(format!("https://{address}/")).send().is_err());
    assert_prefers_hybrid(&server.join().unwrap());
}

#[test]
fn async_client_hello_offers_x25519mlkem768_first() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || capture_client_hello(listener));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let result = runtime.block_on(async {
        reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap()
            .get(format!("https://{address}/"))
            .send()
            .await
    });
    assert!(result.is_err());
    assert_prefers_hybrid(&server.join().unwrap());
}

const OVERRIDE_NAMES: &[&str] = &[
    "CryptoProvider",
    "install_default",
    "ClientConfig",
    "kx_groups",
];
const OVERRIDE_METHODS: &[&str] = &[
    "tls_backend_preconfigured",
    "tls_backend_native",
    "tls_backend_rustls",
    "use_preconfigured_tls",
    "use_native_tls",
    "use_rustls_tls",
    "tls_version_min",
    "tls_version_max",
    "min_tls_version",
    "max_tls_version",
    "tls_certs_merge",
    "tls_certs_only",
    "add_root_certificate",
    "tls_crls_only",
    "add_crl",
    "add_crls",
    "tls_danger_accept_invalid_certs",
    "tls_danger_accept_invalid_hostnames",
    "danger_accept_invalid_certs",
    "danger_accept_invalid_hostnames",
    "tls_sni",
];

/// If a string literal (`"`, `b"`, `r"`, `r#"`, `br#"`) starts at `i`, the
/// number of `#` that close it.
fn string_start(chars: &[char], i: usize) -> Option<usize> {
    if i > 0 && (chars[i - 1].is_alphanumeric() || chars[i - 1] == '_') {
        return None;
    }
    let mut j = i;
    if chars[j] == 'b' {
        j += 1;
    }
    if chars.get(j) == Some(&'r') {
        let hashes = chars[j + 1..].iter().take_while(|c| **c == '#').count();
        return (chars.get(j + 1 + hashes) == Some(&'"')).then_some(hashes);
    }
    (chars.get(j) == Some(&'"')).then_some(0)
}

fn ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Rust source without comments or string and character literal contents,
/// with whitespace kept only as one space between identifier characters.
fn lexical_code(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut code = String::new();
    let mut i = 0;
    let mut space = false;
    while i < chars.len() {
        let rest = &chars[i..];
        if rest.starts_with(&['/', '/']) {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
        } else if rest.starts_with(&['/', '*']) {
            let mut depth = 0;
            while i < chars.len() {
                if chars[i..].starts_with(&['/', '*']) {
                    depth += 1;
                    i += 2;
                } else if chars[i..].starts_with(&['*', '/']) {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
        } else if let Some(hashes) = string_start(&chars, i) {
            // Skip the optional `b`/`r` prefix and the opening hashes and quote.
            while chars[i] != '"' {
                i += 1;
            }
            let raw = i > 0 && (chars[i - 1] == 'r' || chars[i - 1] == '#');
            i += 1;
            while i < chars.len() {
                if !raw && chars[i] == '\\' {
                    i += 2;
                } else if chars[i] == '"' && chars[i + 1..].iter().take(hashes).all(|c| *c == '#') {
                    i += 1 + hashes;
                    break;
                } else {
                    i += 1;
                }
            }
            code.push_str("\"\"");
        } else if chars[i] == '\'' && rest.get(1) == Some(&'\\') {
            i += 2;
            while i < chars.len() && chars[i] != '\'' {
                i += 1;
            }
            i += 1;
        } else if chars[i] == '\'' && rest.get(2) == Some(&'\'') {
            i += 3;
        } else if chars[i].is_whitespace() {
            space = true;
            i += 1;
        } else {
            if space && ident(chars[i]) && code.chars().next_back().is_some_and(ident) {
                code.push(' ');
            }
            space = false;
            code.push(chars[i]);
            i += 1;
        }
    }
    code
}

/// For a `#[cfg(test)]` at `at` in lexical code: where the annotated item
/// starts (after further attributes and visibility), and whether it is a
/// `mod` or `fn`, the only items the guard treats as test-only.
fn test_item(code: &str, at: usize) -> (usize, bool) {
    let mut item = at + "#[cfg(test)]".len();
    while code[item..].starts_with("#[") {
        // Past the `#`, through the attribute's balanced `[ ... ]`.
        let mut depth = 0;
        for (offset, c) in code[item + 1..].char_indices() {
            match c {
                '[' => depth += 1,
                ']' => depth -= 1,
                _ => continue,
            }
            if depth == 0 {
                item += 1 + offset + 1;
                break;
            }
        }
    }
    let rest = code[item..].trim_start();
    let rest = ["pub(crate) ", "pub(crate)", "pub "]
        .iter()
        .find_map(|vis| rest.strip_prefix(vis))
        .unwrap_or(rest);
    let start = code.len() - rest.len();
    (start, rest.starts_with("mod ") || rest.starts_with("fn "))
}

/// Lexical code without `#[cfg(test)]` modules and functions (through their
/// `;` or balanced `{ ... }`). Other annotated items (fields, variants,
/// statements) keep their code, so nothing production is skipped.
fn production_code(text: &str) -> String {
    let mut code = lexical_code(text);
    let mut from = 0;
    while let Some(found) = code[from..].find("#[cfg(test)]") {
        let at = from + found;
        let (item, removable) = test_item(&code, at);
        if !removable {
            code.replace_range(at..at + "#[cfg(test)]".len(), "");
            from = at;
            continue;
        }
        let mut end = item;
        let mut depth = 0;
        for (offset, c) in code[item..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => depth -= 1,
                ';' if depth == 0 => {}
                _ => continue,
            }
            if depth == 0 {
                end = item + offset + 1;
                break;
            }
        }
        if end == item {
            end = code.len();
        }
        code.replace_range(at..end, "");
        from = at;
    }
    code
}

/// Names of test-only module files declared as `#[cfg(test)] mod name;`.
fn test_only_modules(text: &str) -> Vec<String> {
    let code = lexical_code(text);
    code.match_indices("#[cfg(test)]")
        .filter_map(|(at, _)| {
            let (item, _) = test_item(&code, at);
            let (name, _) = code[item..].strip_prefix("mod ")?.split_once(';')?;
            name.chars().all(ident).then(|| name.to_owned())
        })
        .collect()
}

fn overrides(code: &str) -> Vec<&'static str> {
    let names = OVERRIDE_NAMES.iter().filter(|name| code.contains(**name));
    let methods = OVERRIDE_METHODS
        .iter()
        .filter(|method| code.contains(&format!(".{method}(")));
    names.chain(methods).copied().collect()
}

#[test]
fn override_guard_reads_production_code_only() {
    let source = r##"
        // ClientConfig in a comment
        /* .tls_danger_accept_invalid_certs(true) */
        const NOTE: &str = "kx_groups and .tls_sni(false)";
        const RAW: &str = r#"CryptoProvider"#;
        const QUOTE: char = '"';
        fn r#loop() { let bytes = br#"tls_certs_only"#; }
        fn client() { Client::builder() . max_tls_version (TLS_1_2) .build() }
        #[cfg(test)]
        mod tests { fn root() { builder.tls_certs_merge([ca]); } }
        #[cfg(test)]
        fn test_client() { builder.add_root_certificate(ca) }
        fn after() { builder.tls_certs_merge([extra]) }
        enum Source {
            #[cfg(test)]
            Lavfi(String),
            File,
        }
        impl Source { fn args() { builder.tls_sni(false) } }
        #[cfg(test)]
        #[allow(dead_code)]
        pub(crate) fn helper() -> X { builder.tls_certs_only([ca]) }
    "##;
    assert_eq!(
        overrides(&production_code(source)),
        ["max_tls_version", "tls_certs_merge", "tls_sni"]
    );
    assert_eq!(
        test_only_modules(
            "#[cfg(test)]\nmod test_tls;\nmod storage;\n#[cfg(test)] pub(crate) mod tests;\n\
             // #[cfg(test)] mod fonts;\nconst A: &str = \"#[cfg(test)] mod openrouter;\";\n\
             /* #[cfg(test)] mod storage; */"
        ),
        ["test_tls", "tests"]
    );
}

/// The loopback tests cover reqwest's default TLS configuration; this keeps
/// every production client in `src/` on it: no other provider, backend, TLS
/// versions, roots or verification. Test-only code may add a test root.
#[test]
fn no_client_overrides_the_tls_defaults() {
    fn visit(dir: &Path, skip: &[String], found: &mut Vec<String>) {
        let mut sources = Vec::new();
        let mut skip_here = skip.to_vec();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|ext| ext == "rs") {
                let text = std::fs::read_to_string(&path).unwrap();
                let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
                // Modules of lib.rs/main.rs/mod.rs live in this directory.
                if ["lib", "main", "mod"].contains(&stem.as_str()) {
                    skip_here.extend(test_only_modules(&text));
                } else {
                    let children = test_only_modules(&text);
                    let child_dir = dir.join(&stem);
                    if child_dir.is_dir() {
                        visit(&child_dir, &children, found);
                    }
                }
                sources.push((path, stem, text));
            } else if path.is_dir() && !path.with_extension("rs").exists() {
                visit(&path, &[], found);
            }
        }
        for (path, stem, text) in sources {
            if skip_here.contains(&stem) {
                continue;
            }
            for name in overrides(&production_code(&text)) {
                found.push(format!("{}: {name}", path.display()));
            }
        }
    }
    let mut found = Vec::new();
    visit(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &[],
        &mut found,
    );
    assert!(
        found.is_empty(),
        "a client overrides the TLS defaults; keep X25519MLKEM768 first, keep verification, and update tests/tls_key_exchange.rs: {found:?}"
    );
}

/// Live check against the reference host; run explicitly with `--ignored`.
#[test]
#[ignore = "contacts www.cloudflare.com"]
fn live_cloudflare_negotiates_x25519mlkem768() {
    // Direct, so `kex=` describes this client's handshake rather than a proxy's.
    let body = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap()
        .get("https://www.cloudflare.com/cdn-cgi/trace")
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .text()
        .unwrap();
    println!("{body}");
    assert!(
        body.lines().any(|line| line == "kex=X25519MLKEM768"),
        "{body}"
    );
}
