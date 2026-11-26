//! Conversation scopes for prefix reuse, taken from the provider's existing
//! Polytoken headers.
//!
//! `X-Polytoken-Session` and `X-Polytoken-Conversation` name the conversation a
//! request belongs to. Each must arrive as a single bounded opaque value: a
//! request that is missing either, repeats one, or carries something that is not
//! a conversation id is simply cold. The transport only borrows these headers;
//! it never publishes, derives or stores a scope of its own.

use axum::http::header::HeaderMap;
use std::fmt;

pub(crate) const SESSION_HEADER: &str = "x-polytoken-session";
pub(crate) const CONVERSATION_HEADER: &str = "x-polytoken-conversation";
/// Longest accepted header value; anything past this is not a conversation id.
const MAX_VALUE_LEN: usize = 128;

/// The conversation a request belongs to. Opaque and never printed.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct PrefixScope {
    session: String,
    conversation: String,
}

impl PrefixScope {
    pub(crate) fn bytes(&self) -> u64 {
        (self.session.capacity() + self.conversation.capacity()) as u64
    }

    /// The scope named by the request headers, or `None` when the request is cold.
    pub(crate) fn from_headers(headers: &HeaderMap) -> Option<Self> {
        Some(Self {
            session: single_value(headers, SESSION_HEADER)?,
            conversation: single_value(headers, CONVERSATION_HEADER)?,
        })
    }
}

impl fmt::Debug for PrefixScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PrefixScope(<opaque>)")
    }
}

/// Exactly one bounded, non-empty ASCII value, and not a comma-separated list.
fn single_value(headers: &HeaderMap, name: &str) -> Option<String> {
    let mut values = headers.get_all(name).iter();
    let value = values.next()?;
    if values.next().is_some() {
        return None;
    }
    let value = value.to_str().ok()?;
    let bounded = (1..=MAX_VALUE_LEN).contains(&value.len()) && !value.contains(',');
    bounded.then(|| value.to_owned())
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
    fn debug_output_redacts_the_scope() {
        let scope = scope(
            [b"secret-session".as_slice()],
            [b"secret-conversation".as_slice()],
        )
        .expect("scope");
        assert_eq!(format!("{scope:?}"), "PrefixScope(<opaque>)");
    }
}
