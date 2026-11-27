use super::*;
use crate::serve::parking::Disk;
use std::{fs, os::unix::fs::MetadataExt};

const COPY_WORDS: usize = 32 * 1024;

struct Words(Vec<u16>);

impl Payload for Words {
    fn bytes(&self) -> u64 {
        size_of_val(self.0.as_slice()) as u64
    }
    fn write_disk(&self, target: &mut PageBacking) -> io::Result<()> {
        for words in self.0.chunks(COPY_WORDS) {
            target.append(words)?;
        }
        Ok(())
    }
}

fn disk(backing: &Residence<Words>) -> &PageBacking {
    let Residence::Disk(data) = backing else {
        panic!("expected disk parity check");
    };
    data
}

fn secs(n: u64) -> Duration {
    Duration::from_secs(n)
}

fn cache(
    ram_bytes: u64,
    sessions: usize,
    disk_bytes: Option<u64>,
) -> Parking<&'static str, u32, Words> {
    Parking::new(Limits {
        ram_bytes,
        sessions,
        disk: disk_bytes.map(|bytes| Disk {
            dir: std::env::temp_dir(),
            bytes,
            after: secs(10),
        }),
    })
}

fn turn<'a>(
    cache: &'a mut Parking<&'static str, u32, Words>,
    key: &'static str,
) -> Turn<'a, &'static str, u32, Words> {
    cache.turn(key, 0, |hint, _| (*hint == key).then_some(()))
}

fn revisit(cache: &mut Parking<&'static str, u32, Words>, key: &'static str, at: u64) {
    let mut selected = turn(cache, key);
    assert!(selected.checkpoint().is_some());
    selected.used();
    selected.complete(secs(at));
}

fn save(cache: &mut Parking<&'static str, u32, Words>, key: &'static str, words: &[u16], at: u64) {
    let mut turn = turn(cache, key);
    assert!(turn
        .capture(4, size_of_val(words) as u64, || Ok::<_, io::Error>(Some((
            123,
            Words(words.to_vec())
        ))))
        .unwrap());
    turn.complete(secs(at));
}

#[test]
fn virtual_a_b_a_uses_only_own_exact_payload_and_a_completed_turn_refreshes_age() {
    let mut p = cache(64, 2, Some(128));
    save(&mut p, "A", &[0x8000, 0x7d01, 0xffff], 1);
    save(&mut p, "B", &[0, 12], 6);
    assert_eq!(p.next_deadline(), Some(secs(11)));
    p.maintain(secs(10));
    assert_eq!(p.disk_bytes(), 0);
    p.maintain(secs(11));
    assert_eq!((p.ram_bytes(), p.disk_bytes()), (12, 6));
    assert_eq!(p.next_deadline(), Some(secs(16)));
    let a = turn(&mut p, "A");
    let (meta, backing) = a.checkpoint().unwrap();
    assert_eq!(*meta, 123);
    let mut bits = [0; 3];
    disk(backing).read(0, &mut bits).unwrap();
    assert_eq!(bits, [0x8000, 0x7d01, 0xffff]);
    drop(a); // cancelled: A is still oldest when a session must be evicted
    save(&mut p, "C", &[1], 11);
    assert!(turn(&mut p, "A").checkpoint().is_none());
    revisit(&mut p, "B", 12);
    assert_eq!(p.next_deadline(), Some(secs(21)));
    p.maintain(secs(21));
    assert_eq!(p.next_deadline(), Some(secs(22)));
    assert_eq!(p.disk_bytes(), 2);
}

#[test]
fn ram_pressure_demotes_oldest_and_disk_never_sacrifices_newer_for_older() {
    let mut p = cache(16, 4, Some(8));
    save(&mut p, "A", &[11; 4], 0);
    save(&mut p, "B", &[22; 4], 0);
    assert_eq!(
        p.entries.iter().map(|v| v.hint).collect::<Vec<_>>(),
        ["A", "B"]
    );
    assert_eq!((p.ram_bytes(), p.disk_bytes()), (16, 8));
    save(&mut p, "C", &[33; 4], 0);
    assert!(turn(&mut p, "A").checkpoint().is_none());
    assert_eq!(
        p.entries.iter().map(|v| v.hint).collect::<Vec<_>>(),
        ["B", "C"]
    );
    revisit(&mut p, "B", 1); // revisit disk B without allocating another host copy
    p.maintain(secs(10)); // C is older than B and cannot evict it from disk
    assert!(turn(&mut p, "C").checkpoint().is_none());
    let b = turn(&mut p, "B");
    let mut words = [0; 4];
    disk(b.checkpoint().unwrap().1).read(0, &mut words).unwrap();
    assert_eq!(words, [22; 4]);
}

#[test]
fn partial_capture_cancellation_and_unusable_paths_do_not_publish_state() {
    let mut p = cache(8, 1, None);
    let mut a = turn(&mut p, "A");
    assert!(!a
        .capture(4, 6, || -> io::Result<Option<(u32, Words)>> {
            panic!("must reject before allocation")
        })
        .unwrap());
    assert!(a
        .capture(4, 4, || Err::<Option<(u32, Words)>, _>(io::Error::other(
            "test copy fault"
        )))
        .is_err());
    assert!(a.checkpoint().is_none());
    assert!(a
        .capture(4, 4, || Ok::<_, io::Error>(Some((123, Words(vec![1, 2])))))
        .unwrap());
    drop(a);
    assert!(turn(&mut p, "A").checkpoint().is_none());
    assert_eq!(p.ram_bytes(), 0);
    assert_eq!(p.next_deadline(), None);
    p.limits.disk = Some(Disk {
        dir: "/dev/null".into(),
        bytes: 128,
        after: secs(10),
    });
    save(&mut p, "A", &[3], 0);
    p.maintain(secs(10));
    assert!(turn(&mut p, "A").checkpoint().is_none());
    assert_eq!(p.next_deadline(), None);
}

#[test]
fn demotion_writes_exact_chunks_to_an_unlinked_private_inode() {
    let mut p = cache(1 << 20, 1, Some(1 << 20));
    let words: Vec<u16> = (0..COPY_WORDS + 7)
        .map(|i| (i as u16).wrapping_mul(257))
        .collect();
    save(&mut p, "A", &words, 0);
    let open_inodes = || {
        fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(Result::ok)
            .filter_map(|e| fs::metadata(e.path()).ok())
            .filter(|m| m.nlink() == 0 && m.len() == size_of_val(words.as_slice()) as u64)
            .map(|m| (m.dev(), m.ino(), m.mode() & 0o777))
            .collect::<Vec<_>>()
    };
    let before = open_inodes();
    p.maintain(secs(10));
    let list = open_inodes();
    let own: Vec<_> = list.iter().filter(|m| !before.contains(m)).collect();
    assert_eq!(own.len(), 1);
    assert_eq!(own[0].2, 0o600);
    let a = turn(&mut p, "A");
    let mut result = vec![0; words.len()];
    disk(a.checkpoint().unwrap().1)
        .read(0, &mut result)
        .unwrap();
    assert_eq!(result, words);
    drop(a);
    drop(p);
    assert!(!open_inodes().contains(own[0]));
}

#[test]
fn cancelled_or_failed_replacement_preserves_authoritative_entry_and_budget() {
    let mut p = cache(20, 1, None);
    save(&mut p, "A", &[9; 4], 1);
    let mut a = turn(&mut p, "A");
    assert_eq!(a.payload_budget(), 8);
    assert!(!a
        .capture(4, 6, || -> io::Result<_> {
            panic!("must charge the old entry")
        })
        .unwrap());
    assert!(a
        .capture(4, 4, || Err::<_, _>(io::Error::other("copy fault")))
        .is_err());
    a.discard();
    assert!(a
        .capture(4, 4, || Ok::<_, io::Error>(Some((456, Words(vec![5, 6])))))
        .unwrap());
    assert_eq!(*a.checkpoint().unwrap().0, 123);
    drop(a);
    let mut a = turn(&mut p, "A");
    assert_eq!(*a.checkpoint().unwrap().0, 123);
    assert!(a
        .capture(4, 4, || Ok::<_, io::Error>(Some((456, Words(vec![5, 6])))))
        .unwrap());
    a.complete(secs(2));
    assert_eq!(p.ram_bytes(), 8);
    assert_eq!(*turn(&mut p, "A").checkpoint().unwrap().0, 456);
}

#[test]
fn cancelled_capture_cannot_indirectly_evict_its_parked_disk_entry() {
    let mut p = cache(24, 3, Some(8));
    save(&mut p, "A", &[11; 4], 0);
    p.maintain(secs(10));
    save(&mut p, "B", &[22; 4], 10);
    let mut a = turn(&mut p, "A");
    assert!(!a.capture(4, 16, || Ok::<_, io::Error>(None)).unwrap());
    drop(a);
    let a = turn(&mut p, "A");
    let mut words = [0; 4];
    disk(a.checkpoint().unwrap().1).read(0, &mut words).unwrap();
    assert_eq!(words, [11; 4]);
}

#[test]
fn content_selects_longest_complete_checkpoint_across_scopes() {
    use crate::rocm::serve::prefix::match_score;
    let mut cache = Parking::new(Limits {
        ram_bytes: 1024,
        sessions: 8,
        disk: None,
    });
    let a = Some("A");
    let b = Some("B");
    for (hint, tokens) in [
        (None, &[1, 2][..]),
        (a, &[1, 2, 3]),
        (b, &[1, 2, 3]),
        (None, &[1, 2, 4]),
    ] {
        let mut turn = cache.turn(hint, 0, |_, _: &(&[u32], Option<&str>)| None::<()>);
        assert!(turn
            .capture(size_of_val(tokens) as u64, 2, || Ok::<_, io::Error>(Some(
                ((tokens, hint), Words(vec![0]))
            )))
            .unwrap());
        turn.complete(secs(1));
    }
    let mut score = |hint: Option<&'static str>, tokens: &[u32]| {
        let candidates = cache.turn(hint, 0, |saved_hint, (saved, _)| {
            match_score(saved, tokens, true, hint.is_some() && hint == *saved_hint)
        });
        candidates.checkpoint().map(|(meta, _)| *meta)
    };
    assert_eq!(score(None, &[1, 2, 4, 5]), Some((&[1, 2, 4][..], None)));
    assert_eq!(score(a, &[1, 2, 3, 5]), Some((&[1, 2, 3][..], a)));
    assert_eq!(score(None, &[1, 2, 3, 5]), Some((&[1, 2, 3][..], b)));
    assert_eq!(score(b, &[1, 2, 4, 5]), Some((&[1, 2, 4][..], None)));
    assert_eq!(score(a, &[1, 2, 3]), Some((&[1, 2][..], None)));
    assert_eq!(score(a, &[1, 2, 9, 5]), Some((&[1, 2][..], None)));
    assert_eq!(score(a, &[1, 9, 3, 5]), None);
    assert_eq!(score(a, &[9, 1, 2, 3, 5]), None);
}

#[test]
fn cancelled_foreign_capture_preserves_source_and_does_not_publish_candidate() {
    let mut p = cache(24, 3, Some(8));
    save(&mut p, "A", &[11; 4], 0);
    p.maintain(secs(10));
    save(&mut p, "B", &[22; 4], 10);
    let mut foreign = p.turn("C", 0, |hint, _| (*hint == "A").then_some(()));
    foreign.used();
    assert!(foreign
        .capture(4, 16, || Ok::<_, io::Error>(Some((
            456,
            Words(vec![33; 8])
        ))))
        .unwrap());
    drop(foreign);
    assert!(turn(&mut p, "C").checkpoint().is_none());
    let source = turn(&mut p, "A");
    let (meta, backing) = source.checkpoint().unwrap();
    let mut words = [0; 4];
    disk(backing).read(0, &mut words).unwrap();
    assert_eq!((*meta, words), (123, [11; 4]));
}

#[test]
fn expiry_refresh_requires_successful_reuse() {
    let mut p = cache(64, 3, Some(128));
    save(&mut p, "A", &[11, 12], 5);
    save(&mut p, "B", &[13, 14], 10);
    let ttl = |_: &u32| Some(secs(300));
    let mut failed = turn(&mut p, "A");
    failed.used();
    drop(failed);
    let hit_not_used = turn(&mut p, "A");
    hit_not_used.complete(secs(250));
    revisit(&mut p, "B", 200);
    assert_eq!(p.next_expiry(ttl), Some(secs(305)));
    p.expire(secs(305), ttl);
    assert!(turn(&mut p, "A").checkpoint().is_none());
    assert!(turn(&mut p, "B").checkpoint().is_some());
    assert_eq!(p.next_expiry(ttl), Some(secs(500)));
    p.expire(secs(500), ttl);
    assert!(turn(&mut p, "B").checkpoint().is_none());
}
