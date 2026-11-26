pub(crate) const N_PHYS: usize = 24;
pub(crate) const LOOP_START: usize = 6;
pub(crate) const LOOP_END: usize = 18;
pub(crate) const N_PASS: usize = 3;
pub(crate) const BLOCK: usize = 6;
pub(crate) const N_SLOT: usize = N_PHYS + (N_PASS - 1) * (LOOP_END - LOOP_START);

pub(crate) fn physical_layer(slot: usize) -> usize {
    if slot < N_PHYS {
        slot
    } else {
        LOOP_START + (slot - N_PHYS) % (LOOP_END - LOOP_START)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Visit {
    pub layer: usize,
    pub slot: usize,
}

fn loop_visits(pass: usize) -> impl Iterator<Item = Visit> {
    let first = if pass == 0 {
        LOOP_START
    } else {
        N_PHYS + (pass - 1) * (LOOP_END - LOOP_START)
    };
    (LOOP_START..LOOP_END)
        .enumerate()
        .map(move |(offset, layer)| Visit {
            layer,
            slot: first + offset,
        })
}

#[cfg(any(test, all(target_os = "macos", feature = "metal")))]
pub(crate) fn execution_slots() -> impl Iterator<Item = usize> {
    (0..LOOP_START)
        .chain((0..N_PASS).flat_map(loop_visits).map(|v| v.slot))
        .chain(LOOP_END..N_PHYS)
}

pub(crate) fn execute<E>(
    mut dispatch: impl FnMut(
        Visit,
        usize,
        &mut Vec<usize>,
        Option<(usize, usize)>,
        &[usize],
    ) -> Result<usize, E>,
) -> Result<(usize, Vec<usize>), E> {
    let mut blocks = Vec::new();
    let mut current = 0;
    for layer in 0..LOOP_START {
        current = dispatch(
            Visit { layer, slot: layer },
            current,
            &mut blocks,
            None,
            &[],
        )?;
    }
    let prelude = current;
    let prelude_blocks = blocks.clone();
    let mut message: Option<(usize, usize)> = None;
    for pass in 0..N_PASS {
        if message.is_some() {
            current = prelude;
            blocks.clone_from(&prelude_blocks);
        }
        let pin;
        let pinned: &[_] = if let Some((first, last)) = message {
            pin = [prelude, first, last];
            &pin
        } else {
            std::slice::from_ref(&prelude)
        };
        for visit in loop_visits(pass) {
            current = dispatch(visit, current, &mut blocks, message, pinned)?;
        }
        message = Some((blocks[prelude_blocks.len() + 1], current));
    }
    for layer in LOOP_END..N_PHYS {
        current = dispatch(
            Visit { layer, slot: layer },
            current,
            &mut blocks,
            None,
            &[],
        )?;
    }
    Ok((current, blocks))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    #[test]
    fn traversal_keeps_cache_identity_and_previous_pass_messages() {
        let mut slots = Vec::new();
        let mut pass_entries = Vec::new();
        let (last, blocks) = execute(|visit, input, blocks, message, pinned| {
            assert_eq!(visit.layer, physical_layer(visit.slot));
            slots.push(visit.slot);
            if visit.layer == LOOP_START {
                pass_entries.push((input, blocks.clone(), message, pinned.to_vec()));
            }
            if visit.layer % BLOCK == 0 {
                blocks.push(input);
            }
            Ok::<_, Infallible>(100 + visit.slot)
        })
        .unwrap();
        assert_eq!(
            slots,
            (0..18).chain(24..48).chain(18..24).collect::<Vec<_>>()
        );
        assert_eq!(slots, execution_slots().collect::<Vec<_>>());
        assert_eq!(
            pass_entries,
            [
                (105, vec![0], None, vec![105]),
                (105, vec![0], Some((111, 117)), vec![105, 111, 117]),
                (105, vec![0], Some((129, 135)), vec![105, 129, 135]),
            ]
        );
        assert_eq!((last, blocks), (123, vec![0, 105, 141, 147]));
    }
}
