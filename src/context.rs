/// Geometric token storage grows only for the requested positions and their readout slot.
pub(crate) fn grow_tape(current: usize, required: usize, limit: usize) -> Option<usize> {
    if required > limit {
        return None;
    }
    Some(if required <= current {
        current
    } else {
        required.max(current.saturating_mul(2)).min(limit)
    })
}

#[cfg(any(test, all(target_os = "macos", feature = "metal")))]
pub(crate) fn dense_row_limit(words_per_row: usize, bytes_per_word: usize, buffer: usize) -> usize {
    (u32::MAX as usize / words_per_row).min(buffer / (words_per_row * bytes_per_word))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_storage_follows_demand_not_the_limit() {
        let limit = i32::MAX as usize;
        assert_eq!(grow_tape(65, 15, limit), Some(65));
        assert_eq!(grow_tape(65, 66, limit), Some(130));
        assert_eq!(grow_tape(65, 66, 66), Some(66));
        assert_eq!(grow_tape(65, 67, 66), None);
    }

    #[test]
    fn metal_dense_limit_respects_shader_and_device_bytes() {
        let words = 8 * 2 * 8 * 128;
        assert_eq!(dense_row_limit(words, 2, 1 << 30), 32_768);
        assert_eq!(dense_row_limit(words, 2, 32 << 30), 262_143);
    }
}
