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

/// A claim on one key that already counts as used, as a serial turn does.
fn turn<K: Eq + Clone, M, R: Payload>(
    cache: &mut Parking<K, M, R>,
    key: K,
    key_bytes: u64,
) -> Claim<K, M, R> {
    let mut claim = cache.claim(key, key_bytes);
    claim.used();
    claim
}

fn save(cache: &mut Parking<&'static str, u32, Words>, key: &'static str, words: &[u16], at: u64) {
    let mut claim = turn(cache, key, 0);
    assert!(claim
        .capture(cache, 4, size_of_val(words) as u64, || Ok::<_, io::Error>(
            Some((123, Words(words.to_vec())))
        ))
        .unwrap());
    claim.complete(cache, secs(at));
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
    let a = turn(&mut p, "A", 0);
    let (meta, backing) = a.checkpoint().unwrap();
    assert_eq!(*meta, 123);
    let mut bits = [0; 3];
    disk(backing).read(0, &mut bits).unwrap();
    assert_eq!(bits, [0x8000, 0x7d01, 0xffff]);
    drop(a); // cancelled: A is still oldest when a session must be evicted
    save(&mut p, "C", &[1], 11);
    assert!(turn(&mut p, "A", 0).checkpoint().is_none());
    turn(&mut p, "B", 0).complete(&mut p, secs(12));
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
        p.entries.iter().map(|v| v.key).collect::<Vec<_>>(),
        ["A", "B"]
    );
    assert_eq!((p.ram_bytes(), p.disk_bytes()), (16, 8));
    save(&mut p, "C", &[33; 4], 0);
    assert!(turn(&mut p, "A", 0).checkpoint().is_none());
    assert_eq!(
        p.entries.iter().map(|v| v.key).collect::<Vec<_>>(),
        ["B", "C"]
    );
    turn(&mut p, "B", 0).complete(&mut p, secs(1)); // revisit disk B without allocating another host copy
    p.maintain(secs(10)); // C is older than B and cannot evict it from disk
    assert!(turn(&mut p, "C", 0).checkpoint().is_none());
    let b = turn(&mut p, "B", 0);
    let mut words = [0; 4];
    disk(b.checkpoint().unwrap().1).read(0, &mut words).unwrap();
    assert_eq!(words, [22; 4]);
}

#[test]
fn partial_capture_cancellation_and_unusable_paths_do_not_publish_state() {
    let mut p = cache(8, 1, None);
    let mut a = turn(&mut p, "A", 0);
    assert!(!a
        .capture(&mut p, 4, 6, || -> io::Result<Option<(u32, Words)>> {
            panic!("must reject before allocation")
        })
        .unwrap());
    assert!(a
        .capture(&mut p, 4, 4, || Err::<Option<(u32, Words)>, _>(
            io::Error::other("test copy fault")
        ))
        .is_err());
    assert!(a.checkpoint().is_none());
    assert!(a
        .capture(&mut p, 4, 4, || Ok::<_, io::Error>(Some((
            123,
            Words(vec![1, 2])
        ))))
        .unwrap());
    drop(a);
    assert!(turn(&mut p, "A", 0).checkpoint().is_none());
    assert_eq!(p.ram_bytes(), 0);
    assert_eq!(p.next_deadline(), None);
    p.limits.disk = Some(Disk {
        dir: "/dev/null".into(),
        bytes: 128,
        after: secs(10),
    });
    save(&mut p, "A", &[3], 0);
    p.maintain(secs(10));
    assert!(turn(&mut p, "A", 0).checkpoint().is_none());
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
    let a = turn(&mut p, "A", 0);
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
    let mut a = turn(&mut p, "A", 0);
    assert_eq!(a.payload_budget(&p), 8);
    assert!(!a
        .capture(&mut p, 4, 6, || -> io::Result<_> {
            panic!("must charge the old entry")
        })
        .unwrap());
    assert!(a
        .capture(&mut p, 4, 4, || Err::<_, _>(io::Error::other("copy fault")))
        .is_err());
    a.discard();
    assert!(a
        .capture(&mut p, 4, 4, || Ok::<_, io::Error>(Some((
            456,
            Words(vec![5, 6])
        ))))
        .unwrap());
    assert_eq!(*a.checkpoint().unwrap().0, 123);
    drop(a);
    let mut a = turn(&mut p, "A", 0);
    assert_eq!(*a.checkpoint().unwrap().0, 123);
    assert!(a
        .capture(&mut p, 4, 4, || Ok::<_, io::Error>(Some((
            456,
            Words(vec![5, 6])
        ))))
        .unwrap());
    a.complete(&mut p, secs(2));
    assert_eq!(p.ram_bytes(), 8);
    assert_eq!(*turn(&mut p, "A", 0).checkpoint().unwrap().0, 456);
}

#[test]
fn cancelled_capture_cannot_indirectly_evict_its_parked_disk_entry() {
    let mut p = cache(24, 3, Some(8));
    save(&mut p, "A", &[11; 4], 0);
    p.maintain(secs(10));
    save(&mut p, "B", &[22; 4], 10);
    let mut a = turn(&mut p, "A", 0);
    assert!(!a
        .capture(&mut p, 4, 16, || Ok::<_, io::Error>(None))
        .unwrap());
    drop(a);
    let a = turn(&mut p, "A", 0);
    let mut words = [0; 4];
    disk(a.checkpoint().unwrap().1).read(0, &mut words).unwrap();
    assert_eq!(words, [11; 4]);
}

fn candidate(
    parking: &mut Parking<&'static str, u32, Words>,
    claim: &mut Claim<&'static str, u32, Words>,
    tag: u32,
    words: &[u16],
) -> bool {
    claim
        .capture(parking, 4, size_of_val(words) as u64, || {
            Ok::<_, io::Error>(Some((tag, Words(words.to_vec()))))
        })
        .unwrap()
}

#[test]
fn claims_share_immutable_source_without_doubling_charge() {
    let mut p = cache(36, 2, Some(64));
    save(&mut p, "A", &[9; 4], 1);
    let mut older = p.claim("A", 0);
    let mut newer = p.claim("A", 0);
    assert!(older.revision() < newer.revision());
    assert_eq!(older.source_revision(), newer.source_revision());
    assert_eq!(p.ram_bytes(), 12);
    assert_eq!(p.next_deadline(), None);
    assert!(candidate(&mut p, &mut older, 1, &[11; 4]));
    assert!(candidate(&mut p, &mut newer, 2, &[22; 4]));
    assert_eq!(p.ram_bytes(), 36);
    assert!(newer.complete(&mut p, secs(3)));
    assert_eq!(*older.checkpoint().unwrap().0, 123);
    assert_eq!(p.ram_bytes(), 36);
    assert!(!older.complete(&mut p, secs(4)));
    assert_eq!(p.ram_bytes(), 12);
    assert_eq!(*p.claim("A", 0).checkpoint().unwrap().0, 2);
}

#[test]
fn eviction_of_newer_publication_does_not_open_fence_to_older_candidate() {
    let mut p = cache(36, 1, None);
    let mut old = p.claim("A", 0);
    let mut new = p.claim("A", 0);
    assert!(candidate(&mut p, &mut old, 1, &[1]));
    assert!(candidate(&mut p, &mut new, 2, &[2]));
    assert!(new.complete(&mut p, secs(1)));
    save(&mut p, "B", &[3], 2);
    assert!(p.claim("A", 0).checkpoint().is_none());
    assert!(!old.complete(&mut p, secs(3)));
    assert!(p.claim("A", 0).checkpoint().is_none());
    assert_eq!(p.ram_bytes(), 6);
}

#[test]
fn lookup_identity_is_not_the_destination_and_pinned_disk_stays_charged() {
    let mut p = cache(36, 2, Some(8));
    save(&mut p, "A", &[9; 4], 1);
    p.maintain(secs(11));
    let detached = p.claim_by("new-dest", 0, |key, meta| (*key == "A").then_some(*meta));
    let mut writer = p.claim_by("new-dest", 0, |_, meta| Some(*meta));
    assert_eq!(detached.source_revision(), writer.source_revision());
    assert!(candidate(&mut p, &mut writer, 456, &[5, 6]));
    assert!(writer.complete(&mut p, secs(12)));
    assert_eq!(*p.claim("A", 0).checkpoint().unwrap().0, 123);
    assert_eq!(*p.claim("new-dest", 0).checkpoint().unwrap().0, 456);
    assert_eq!(p.disk_bytes(), 8);
    let mut invalidator = p.claim("A", 0);
    invalidator.discard();
    assert!(!invalidator.complete(&mut p, secs(13)));
    assert!(p.claim("A", 0).checkpoint().is_none());
    assert_eq!(
        p.disk_bytes(),
        8,
        "retired image is still live in its claimant"
    );
    drop(detached);
    assert_eq!(p.disk_bytes(), 0);
}

#[test]
fn under_pressure_capture_declines_rather_than_evict_pinned_request() {
    let mut p = cache(20, 1, None);
    save(&mut p, "running", &[9; 4], 1);
    let busy = p.claim("running", 0);
    let mut unrelated = p.claim("other", 0);
    assert_eq!(unrelated.payload_budget(&p), 8);
    assert!(!candidate(&mut p, &mut unrelated, 20, &[1, 2, 3]));
    assert!(candidate(&mut p, &mut unrelated, 20, &[1, 2]));
    assert!(
        !unrelated.complete(&mut p, secs(2)),
        "session cap cannot evict pinned source"
    );
    assert_eq!(p.ram_bytes(), 12);
    assert!(busy.checkpoint().is_some());
}

#[test]
fn distinct_turn_keeps_same_hint_images_and_can_read_by_content_under_other_hint() {
    let mut p = cache(64, 3, None);
    for tag in [1, 2] {
        let mut turn = p.claim_distinct("hint-a", 0, |_, _: &u32| None::<usize>);
        assert!(turn
            .capture(&mut p, 4, 2, || Ok::<_, io::Error>(Some((
                tag,
                Words(vec![tag as u16])
            ))))
            .unwrap());
        turn.complete(&mut p, secs(tag as u64));
    }
    let score_one = |_: &&str, tag: &u32| (*tag == 1).then_some(1);
    let mut b = p.claim_distinct("hint-b", 0, score_one);
    assert_eq!(*b.checkpoint().unwrap().0, 1);
    b.used();
    assert!(candidate(&mut p, &mut b, 3, &[3]));
    assert!(b.complete(&mut p, secs(3)));
    assert_eq!(
        p.entries
            .iter()
            .map(|e| (e.key, e.image.metadata))
            .collect::<Vec<_>>(),
        [("hint-a", 2), ("hint-a", 1), ("hint-b", 3)]
    );
    assert_eq!(
        *p.claim_distinct("no-hint", 0, score_one)
            .checkpoint()
            .unwrap()
            .0,
        1
    );
}

#[test]
fn distinct_recency_requires_restoration_and_a_completed_response() {
    let mut p = cache(64, 2, Some(64));
    save(&mut p, "source", &[1], 1);
    let choose = |_: &&str, _: &u32| Some(());
    assert!(!p
        .claim_distinct("other", 0, choose)
        .complete(&mut p, secs(2)));
    let mut cancelled = p.claim_distinct("other", 0, choose);
    cancelled.used();
    drop(cancelled);
    assert_eq!(p.next_deadline(), Some(secs(11)));
    let mut restored = p.claim_distinct("other", 0, choose);
    restored.used();
    restored.complete(&mut p, secs(4));
    assert_eq!(p.next_deadline(), Some(secs(14)));
}

#[test]
fn distinct_pinned_reader_does_not_change_scoped_fence_or_block_its_own_serial_retirement() {
    let mut p = cache(64, 1, None);
    let mut a = p.claim_distinct("same-hint", 0, |_, _: &u32| None::<usize>);
    assert!(candidate(&mut p, &mut a, 1, &[1]));
    assert!(a.complete(&mut p, secs(1)));
    let mut b = p.claim_distinct("same-hint", 0, |_, _: &u32| Some(()));
    b.used();
    assert!(candidate(&mut p, &mut b, 2, &[2]));
    assert!(
        b.complete(&mut p, secs(2)),
        "own pin may release when the request completes"
    );
    assert_eq!(p.entries[0].image.metadata, 2);
}

#[test]
fn expired_selected_entry_remains_charged_only_to_existing_claim() {
    let mut p = cache(64, 2, None);
    save(&mut p, "A", &[11, 12], 5);
    let ttl = |_: &u32| Some(secs(300));
    let match_a = |key: &&str, _: &u32| (*key == "A").then_some(());
    let mut leased = p.claim_distinct("fork", 0, match_a);
    let charge = p.ram_bytes();
    assert_eq!(p.next_expiry(ttl), Some(secs(305)));
    p.expire(secs(305), ttl);
    assert_eq!(p.next_expiry(ttl), None);
    assert!(p.claim_distinct("new", 0, match_a).checkpoint().is_none());
    assert_eq!(p.ram_bytes(), charge);
    assert!(leased.checkpoint().is_some());
    leased.used();
    assert!(!leased.complete(&mut p, secs(310)));
    assert!(p.claim_distinct("new", 0, match_a).checkpoint().is_none());
    assert_eq!(p.ram_bytes(), 0);
}

#[test]
fn expiry_refresh_requires_successful_reuse() {
    let mut p = cache(64, 3, Some(128));
    save(&mut p, "A", &[11, 12], 5);
    save(&mut p, "B", &[13, 14], 10);
    let ttl = |_: &u32| Some(secs(300));
    let match_key = |wanted| move |key: &&str, _: &u32| (*key == wanted).then_some(());
    let mut failed = p.claim_distinct("A", 0, match_key("A"));
    failed.used();
    drop(failed);
    p.claim_distinct("A", 0, match_key("A"))
        .complete(&mut p, secs(250));
    let mut used = p.claim_distinct("B", 0, match_key("B"));
    used.used();
    used.complete(&mut p, secs(200));
    assert_eq!(p.next_expiry(ttl), Some(secs(305)));
    p.expire(secs(305), ttl);
    assert!(p
        .claim_distinct("A", 0, match_key("A"))
        .checkpoint()
        .is_none());
    assert!(p
        .claim_distinct("B", 0, match_key("B"))
        .checkpoint()
        .is_some());
    assert_eq!(p.next_expiry(ttl), Some(secs(500)));
    p.expire(secs(500), ttl);
    assert!(p
        .claim_distinct("B", 0, match_key("B"))
        .checkpoint()
        .is_none());
}

#[test]
fn content_selects_longest_complete_checkpoint_across_scopes() {
    use crate::gpu::serve::prefix::match_score;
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
        let mut claim = cache.claim_distinct(hint, 0, |_, _: &(&[u32], Option<&str>)| None::<()>);
        assert!(claim
            .capture(&mut cache, size_of_val(tokens) as u64, 2, || Ok::<
                _,
                io::Error,
            >(
                Some(((tokens, hint), Words(vec![0])))
            ))
            .unwrap());
        claim.complete(&mut cache, secs(1));
    }
    let mut score = |hint: Option<&'static str>, tokens: &[u32]| {
        let candidates = cache.claim_distinct(hint, 0, |saved_hint, (saved, _)| {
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
    let mut foreign = p.claim_distinct("C", 0, |hint, _| (*hint == "A").then_some(()));
    foreign.used();
    assert!(foreign
        .capture(&mut p, 4, 16, || Ok::<_, io::Error>(Some((
            456,
            Words(vec![33; 8])
        ))))
        .unwrap());
    drop(foreign);
    assert!(p
        .claim_distinct("C", 0, |hint, _| (*hint == "C").then_some(()))
        .checkpoint()
        .is_none());
    let source = p.claim_distinct("A", 0, |hint, _| (*hint == "A").then_some(()));
    let (meta, backing) = source.checkpoint().unwrap();
    let mut words = [0; 4];
    disk(backing).read(0, &mut words).unwrap();
    assert_eq!((*meta, words), (123, [11; 4]));
}

type BranchParking = Parking<&'static str, Vec<u32>, Words>;

fn branch_claim(
    p: &mut BranchParking,
    scope: &'static str,
    tokens: &[u32],
) -> Claim<&'static str, Vec<u32>, Words> {
    p.claim_by(scope, 0, |hint, saved| {
        super::super::prefix::match_score(saved, tokens, true, *hint == scope)
    })
}

fn branch_seed(
    p: &mut BranchParking,
    claim: &mut Claim<&'static str, Vec<u32>, Words>,
    tokens: &[u32],
) -> bool {
    claim
        .capture(p, size_of_val(tokens) as u64, 8, || {
            Ok::<_, io::Error>(Some((tokens.to_vec(), Words(vec![0; 4]))))
        })
        .unwrap()
}

fn branch_publish(
    p: &mut BranchParking,
    claim: Claim<&'static str, Vec<u32>, Words>,
    at: u64,
) -> bool {
    claim.complete_with_anchor(p, secs(at), |saved, tip| {
        crate::gpu::prompt_prefix::strict_match(saved, tip)
    })
}

#[test]
fn fork_children_use_the_older_anchor_and_parent_append_uses_the_tip() {
    let mut p = BranchParking::new(Limits {
        sessions: 4,
        ram_bytes: 128,
        disk: None,
    });
    let mut root = branch_claim(&mut p, "parent", &[1, 2]);
    assert!(branch_seed(&mut p, &mut root, &[1, 2]));
    assert!(branch_publish(&mut p, root, 1));
    let mut parent = branch_claim(&mut p, "parent", &[1, 2, 3]);
    assert_eq!(parent.checkpoint().unwrap().0, &[1, 2]);
    parent.used();
    assert!(branch_seed(&mut p, &mut parent, &[1, 2, 3]));
    assert!(branch_publish(&mut p, parent, 2));
    let mut sibling = branch_claim(&mut p, "sibling", &[1, 2, 4]);
    let mut child = branch_claim(&mut p, "child", &[1, 2, 5]);
    assert_eq!(child.source_revision(), sibling.source_revision());
    assert_eq!(child.checkpoint().unwrap().0, &[1, 2]);
    child.used();
    assert!(branch_seed(&mut p, &mut child, &[1, 2, 5]));
    assert!(branch_publish(&mut p, child, 3));
    sibling.used();
    assert!(branch_seed(&mut p, &mut sibling, &[1, 2, 4]));
    drop(sibling); // Cancel after capture, before publication.
    assert_eq!(p.ram_bytes(), 56);
    assert_eq!(
        branch_claim(&mut p, "sibling", &[1, 2, 4, 9])
            .checkpoint()
            .unwrap()
            .0,
        &[1, 2]
    );
    assert_eq!(
        branch_claim(&mut p, "child", &[1, 2, 5, 9])
            .checkpoint()
            .unwrap()
            .0,
        &[1, 2, 5]
    );
    assert_eq!(
        branch_claim(&mut p, "parent", &[1, 2, 3, 9])
            .checkpoint()
            .unwrap()
            .0,
        &[1, 2, 3]
    );
    let mut replace = branch_claim(&mut p, "parent", &[1, 2, 6]);
    assert!(branch_seed(&mut p, &mut replace, &[1, 2, 6]));
    assert!(branch_publish(&mut p, replace, 4));
    assert_eq!(
        branch_claim(&mut p, "parent", &[1, 2, 3, 9])
            .checkpoint()
            .unwrap()
            .0,
        &[1, 2]
    );
    assert_eq!(
        branch_claim(&mut p, "parent", &[1, 2, 6, 9])
            .checkpoint()
            .unwrap()
            .0,
        &[1, 2, 6]
    );
    assert_eq!(p.entries.len(), 3);
    assert_eq!(p.ram_bytes(), 56);
}

#[test]
fn optional_older_anchor_does_not_take_an_unavailable_slot_or_displace_a_claim() {
    for (sessions, ram) in [(1, 96), (2, 36)] {
        let mut p = BranchParking::new(Limits {
            sessions,
            ram_bytes: ram,
            disk: None,
        });
        let mut root = branch_claim(&mut p, "a", &[1, 2]);
        assert!(branch_seed(&mut p, &mut root, &[1, 2]));
        assert!(branch_publish(&mut p, root, 1));
        let mut tip = branch_claim(&mut p, "a", &[1, 2, 3]);
        assert_eq!(tip.payload_budget(&p), ram - 16);
        assert!(branch_seed(&mut p, &mut tip, &[1, 2, 3]));
        assert!(branch_publish(&mut p, tip, 2));
        assert!(p.ram_bytes() <= ram && p.entries.len() <= sessions);
        if sessions == 1 {
            assert!(branch_claim(&mut p, "fork", &[1, 2, 4])
                .checkpoint()
                .is_none());
        } else {
            let read = branch_claim(&mut p, "fork", &[1, 2, 4]);
            assert_eq!(read.checkpoint().unwrap().0, &[1, 2]);
            let mut cold = branch_claim(&mut p, "elsewhere", &[8, 9]);
            assert!(branch_seed(&mut p, &mut cold, &[8, 9]));
            assert!(branch_publish(&mut p, cold, 3));
            assert_eq!(read.checkpoint().unwrap().0, &[1, 2]);
            assert_eq!(p.ram_bytes(), 32);
        }
    }
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
#[test]
fn companion_uses_slack_and_shares_target_claim_lifetime() {
    let mut p = cache(24, 2, None);
    save(&mut p, "B", &[1, 2], 0);
    let mut a = turn(&mut p, "A", 0);
    assert!(a.capture(&mut p, 4, 4, || Ok::<_, io::Error>(Some((123, Words(vec![3, 4]))))).unwrap());
    assert!(!a.attach(&p, 9, |_| -> io::Result<bool> { panic!("must not evict a target") }).unwrap());
    assert!(a.attach(&p, 8, |meta| { *meta = 456; Ok::<_, io::Error>(true) }).unwrap());
    assert_eq!(p.ram_bytes(), 24);
    assert!(a.complete(&mut p, secs(1)));
    assert!(turn(&mut p, "B", 0).checkpoint().is_some());
    let held = turn(&mut p, "A", 0);
    assert_eq!(*held.checkpoint().unwrap().0, 456);
    p.expire(secs(2), |m| (*m == 456).then_some(secs(1)));
    assert!(turn(&mut p, "A", 0).checkpoint().is_none());
    assert_eq!(p.ram_bytes(), 24);
    drop(held);
    assert_eq!(p.ram_bytes(), 8);
}
