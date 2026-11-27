const MIN_PREFIX: usize = 512;

pub(super) fn strict_match(saved: &[u32], tokens: &[u32]) -> bool {
    saved.len() < tokens.len() && tokens.starts_with(saved)
}

pub(super) fn boundary(
    tokens: usize,
    width: usize,
    budget: u64,
    state_bytes: impl Fn(usize) -> usize,
) -> usize {
    // Search only complete native chunks and never consume the final prompt token.
    let mut high = tokens.saturating_sub(1) / width;
    let mut low = 0;
    while low < high {
        let mid = (low + high).div_ceil(2);
        let pos = mid * width;
        if (state_bytes(pos) as u64 + (pos * size_of::<u32>()) as u64) <= budget {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    let pos = low * width;
    if pos >= MIN_PREFIX {
        pos
    } else {
        0
    }
}
