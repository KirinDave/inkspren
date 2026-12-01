//! Optional conversation hints for exact Messages prefix reuse.

use axum::http::header::HeaderMap;
use std::fmt;

pub const CONVERSATION_ID: &str = "x-conversation-id";
pub const SESSION_ID: &str = "x-session-id";
pub const OPENCODE_SESSION: &str = "x-opencode-session-id";
pub const CLAUDE_CODE_SESSION: &str = "x-claude-code-session-id";
pub const SESSION_HEADER: &str = "x-polytoken-session";
pub const CONVERSATION_HEADER: &str = "x-polytoken-conversation";
const MAX_VALUE_LEN: usize = 128;
const OPENCODE_ALIASES: [&str; 3] = ["x-opencode-session", "x-session-affinity", SESSION_ID];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum PrefixAccess {
    #[default]
    Headerless,
    Scoped(PrefixScope),
    Cold,
}

impl PrefixAccess {
    pub fn from_headers(headers: &HeaderMap) -> Self {
        if headers
            .get_all(axum::http::header::CACHE_CONTROL)
            .iter()
            .any(|value| {
                value.to_str().map_or(true, |value| {
                    value.split(',').any(|directive| {
                        let name = directive.split('=').next().unwrap().trim();
                        name.eq_ignore_ascii_case("no-store")
                            || name.eq_ignore_ascii_case("private")
                    })
                })
            })
        {
            return Self::Cold;
        }
        if let Some(scope) = PrefixScope::from_headers(headers) {
            Self::Scoped(scope)
        } else if [
            CONVERSATION_ID,
            CLAUDE_CODE_SESSION,
            OPENCODE_SESSION,
            SESSION_HEADER,
            CONVERSATION_HEADER,
        ]
        .into_iter()
        .chain(OPENCODE_ALIASES)
        .any(|name| headers.contains_key(name))
        {
            Self::Cold
        } else {
            Self::Headerless
        }
    }

    #[cfg(test)]
    pub fn scope(&self) -> Option<&PrefixScope> {
        match self {
            Self::Scoped(scope) => Some(scope),
            _ => None,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub enum PrefixScope {
    Conversation(String),
    Session(String),
    OpenCode(String),
    ClaudeCode(String),
    Polytoken {
        session: String,
        conversation: String,
    },
}

impl PrefixScope {
    pub fn bytes(&self) -> u64 {
        match self {
            Self::Conversation(id)
            | Self::Session(id)
            | Self::OpenCode(id)
            | Self::ClaudeCode(id) => id.capacity() as u64,
            Self::Polytoken {
                session,
                conversation,
            } => (session.capacity() + conversation.capacity()) as u64,
        }
    }

    pub fn from_headers(headers: &HeaderMap) -> Option<Self> {
        match (
            headers.contains_key(CONVERSATION_ID),
            headers.contains_key(OPENCODE_SESSION),
            headers.contains_key(CLAUDE_CODE_SESSION),
            headers.contains_key(SESSION_HEADER) || headers.contains_key(CONVERSATION_HEADER),
        ) {
            (true, false, false, false) => Some(Self::Conversation(
                single_value(headers, CONVERSATION_ID)?.to_owned(),
            )),
            (false, true, false, false) => {
                let id = single_value(headers, OPENCODE_SESSION)?;
                // OpenCode also sends one of these alias sets, depending on the provider.
                for alias in OPENCODE_ALIASES {
                    if headers.contains_key(alias) && single_value(headers, alias) != Some(id) {
                        return None;
                    }
                }
                Some(Self::OpenCode(id.to_owned()))
            }
            (false, false, true, false) => Some(Self::ClaudeCode(
                single_value(headers, CLAUDE_CODE_SESSION)?.to_owned(),
            )),
            (false, false, false, true) => Some(Self::Polytoken {
                session: single_value(headers, SESSION_HEADER)?.to_owned(),
                conversation: single_value(headers, CONVERSATION_HEADER)?.to_owned(),
            }),
            (false, false, false, false)
                if headers.contains_key(SESSION_ID)
                    && !headers.contains_key("x-opencode-session")
                    && !headers.contains_key("x-session-affinity") =>
            {
                Some(Self::Session(single_value(headers, SESSION_ID)?.to_owned()))
            }
            _ => None,
        }
    }
}

impl fmt::Debug for PrefixScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PrefixScope(<opaque>)")
    }
}

/// Exactly one bounded ASCII identifier, without whitespace or comma-separated lists.
fn single_value<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    let mut values = headers.get_all(name).iter();
    let value = values.next()?;
    if values.next().is_some() {
        return None;
    }
    let value = value.to_str().ok()?;
    let valid = (1..=MAX_VALUE_LEN).contains(&value.len())
        && value.bytes().all(|b| b.is_ascii_graphic() && b != b',');
    valid.then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;
    use std::collections::HashMap;

    fn scope<'a>(
        session: impl IntoIterator<Item = &'a [u8]>,
        conversation: impl IntoIterator<Item = &'a [u8]>,
    ) -> Option<PrefixScope> {
        let mut headers = HeaderMap::new();
        for value in session {
            headers.append(SESSION_HEADER, HeaderValue::from_bytes(value).unwrap());
        }
        for value in conversation {
            headers.append(CONVERSATION_HEADER, HeaderValue::from_bytes(value).unwrap());
        }
        PrefixScope::from_headers(&headers)
    }

    #[test]
    fn private_or_no_store_cannot_enable_prefix_caching() {
        use axum::http::header::CACHE_CONTROL;
        let mut headers = HeaderMap::new();
        headers.insert(CONVERSATION_ID, HeaderValue::from_static("same"));
        assert!(matches!(
            PrefixAccess::from_headers(&headers),
            PrefixAccess::Scoped(_)
        ));
        for value in ["max-age=0, No-Store", "private=\"answer\""] {
            headers.insert(CACHE_CONTROL, HeaderValue::from_static(value));
            assert_eq!(PrefixAccess::from_headers(&headers), PrefixAccess::Cold);
        }
    }

    #[test]
    fn a_bounded_pair_names_one_scope() {
        let first = scope([b"s".as_slice()], [b"c".as_slice()]).expect("scope");
        assert_eq!(
            scope([b"s".as_slice()], [b"c".as_slice()]),
            Some(first.clone())
        );
        assert_ne!(
            scope([b"s".as_slice()], [b"d".as_slice()]),
            Some(first.clone())
        );
        assert_ne!(
            scope([b"t".as_slice()], [b"c".as_slice()]),
            Some(first.clone())
        );
        // The limit is inclusive on both ends.
        let longest = "x".repeat(MAX_VALUE_LEN);
        let longest = longest.as_bytes();
        assert!(scope([b"s".as_slice()], [longest]).is_some());
        assert!(scope(
            [b"s".as_slice()],
            ["x".repeat(MAX_VALUE_LEN + 1).as_bytes()]
        )
        .is_none());
        // Equal scopes are one map key.
        let mut snapshots = HashMap::new();
        snapshots.insert(first, 1);
        assert_eq!(
            snapshots.get(&scope([b"s".as_slice()], [b"c".as_slice()]).unwrap()),
            Some(&1)
        );
    }

    #[test]
    fn anything_but_one_bounded_pair_is_cold() {
        for (session, conversation) in [
            (vec![], vec![b"c".as_slice()]),
            (vec![b"s".as_slice()], vec![]),
            (vec![], vec![]),
            (
                vec![b"s".as_slice(), b"s".as_slice()],
                vec![b"c".as_slice()],
            ),
            (
                vec![b"s".as_slice()],
                vec![b"c".as_slice(), b"c".as_slice()],
            ),
            (vec![b"".as_slice()], vec![b"c".as_slice()]),
            (vec![b"s".as_slice()], vec![b"".as_slice()]),
            (vec![b"a,b".as_slice()], vec![b"c".as_slice()]),
            (vec![b"s".as_slice()], vec![b"c,d".as_slice()]),
            (vec![b"\xc3\xa9".as_slice()], vec![b"c".as_slice()]),
            (vec![b"s".as_slice()], vec![b"\xc3\xa9".as_slice()]),
        ] {
            assert!(
                scope(session.clone(), conversation.clone()).is_none(),
                "{session:?} / {conversation:?}"
            );
        }
    }

    #[test]
    fn standalone_session_id_names_a_scope() {
        let mut headers = HeaderMap::new();
        headers.insert(SESSION_ID, HeaderValue::from_static("harbor-trial-123"));
        assert_eq!(
            PrefixAccess::from_headers(&headers),
            PrefixAccess::Scoped(PrefixScope::Session("harbor-trial-123".into()))
        );
        // Mixing with an orphaned OpenCode alias stays Cold (ambiguous).
        headers.insert("x-session-affinity", HeaderValue::from_static("harbor-trial-123"));
        assert_eq!(PrefixAccess::from_headers(&headers), PrefixAccess::Cold);
    }

    #[test]
    fn debug_output_redacts_the_scope() {
        let scope = scope(
            [b"secret-session".as_slice()],
            [b"secret-conversation".as_slice()],
        )
        .expect("scope");
        assert_eq!(format!("{scope:?}"), "PrefixScope(<opaque>)");
    }
}
