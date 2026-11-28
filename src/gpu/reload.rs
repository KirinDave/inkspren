use super::driver::{self, Buffer, Error, Stream, OOM_STATUS as OOM};
use super::model::RuntimeModel;
use super::{Engine, Result};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(PartialEq, Eq)]
pub(super) struct PlacementKey {
    file: (u64, u64, u64),
    modified: (i64, i64),
    changed: (i64, i64),
    pci: PathBuf,
    set_bytes: Vec<usize>,
}

impl PlacementKey {
    pub(super) fn new(model: &RuntimeModel, pci: &Path) -> Result<Self> {
        let file = model.g.opened_metadata()?;
        Ok(Self {
            file: (file.dev(), file.ino(), file.len()),
            modified: (file.mtime(), file.mtime_nsec()),
            changed: (file.ctime(), file.ctime_nsec()),
            pci: pci.to_owned(),
            set_bytes: model.weights.iter().map(|set| set.size()).collect(),
        })
    }
}

pub(super) struct Hint {
    key: PlacementKey,
    resident: Vec<bool>,
}

impl Hint {
    pub(super) fn new(key: PlacementKey, resident: Vec<bool>) -> Self {
        Self { key, resident }
    }

    pub(super) fn compatible(&self, key: &PlacementKey) -> Option<&[bool]> {
        (&self.key == key && self.resident.iter().any(|&set| set)).then_some(&self.resident)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Placement<'a> {
    Untracked,
    Chat(Option<&'a Hint>),
}

impl<'a> Placement<'a> {
    pub(super) fn plan(self, model: &RuntimeModel, pci: &Path) -> Result<Option<PlacementKey>> {
        match self {
            Self::Chat(_) if !model.uses_packed_iq() => Ok(Some(PlacementKey::new(model, pci)?)),
            _ => Ok(None),
        }
    }

    pub(super) fn previous(self, key: Option<&PlacementKey>) -> Option<&'a [bool]> {
        match self {
            Self::Chat(Some(hint)) => hint.compatible(key?),
            _ => None,
        }
    }
}

pub(super) fn retire(engine: Engine) -> Result<()> {
    let stream = Arc::clone(&engine.device.stream);
    drop(engine);
    drain(&stream)
}

pub(super) fn drain(stream: &Stream) -> Result<()> {
    stream.synchronize()?;
    stream.context().check_err()?;
    Ok(())
}

pub(super) fn after_failure(
    error: Box<dyn std::error::Error>,
    stream: &Stream,
) -> Box<dyn std::error::Error> {
    match drain(stream) {
        Ok(()) => error,
        Err(cleanup) => {
            format!("reload failed: {error}; stream retirement failed: {cleanup}").into()
        }
    }
}

fn allocation<T>(result: std::result::Result<T, Error>) -> std::result::Result<Option<T>, Error> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.0 == OOM => Ok(None),
        Err(error) => Err(error),
    }
}

pub(super) fn optional_weight(stream: &Arc<Stream>, size: usize) -> Result<Option<Buffer<u8>>> {
    let ctx = stream.context();
    ctx.bind_to_thread()?;
    // Only the direct malloc result may be downgraded to a staged set.
    driver::check_before_alloc(ctx)?;
    let raw = if ctx.has_async_alloc() {
        driver::malloc_async(stream, size)
    } else {
        driver::malloc_sync(size)
    };
    let Some(raw) = allocation(raw)? else {
        driver::acknowledge_oom(ctx)?;
        drain(stream)?;
        return Ok(None);
    };
    // The raw allocation belongs to this stream and matches Buffer's free API.
    // The caller fills it before making it available to kernels.
    match unsafe { driver::upgrade_ptr(stream, raw, size) } {
        Ok(buffer) => Ok(Some(buffer)),
        Err(error) => {
            if ctx.has_async_alloc() {
                driver::free_async(stream, raw)?;
            } else {
                driver::free_sync(raw)?;
            }
            Err(error.into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> PlacementKey {
        PlacementKey {
            file: (1, 2, 16),
            modified: (3, 4),
            changed: (5, 6),
            pci: "0000:03:00.0".into(),
            set_bytes: vec![32, 64],
        }
    }

    #[test]
    fn recovery_requires_the_open_file_device_and_layout() {
        let hint = Hint::new(key(), vec![false, true]);
        let placement = Placement::Chat(Some(&hint));
        assert_eq!(placement.previous(Some(&key())), Some(&[false, true][..]));
        for changed in [
            PlacementKey {
                file: (1, 3, 16),
                ..key()
            },
            PlacementKey {
                modified: (3, 9),
                ..key()
            },
            PlacementKey {
                changed: (6, 6),
                ..key()
            },
            PlacementKey {
                pci: "0000:04:00.0".into(),
                ..key()
            },
            PlacementKey {
                set_bytes: vec![64, 32],
                ..key()
            },
        ] {
            assert!(placement.previous(Some(&changed)).is_none());
        }
        assert!(placement.previous(None).is_none());
        assert!(Hint::new(key(), vec![false, false])
            .compatible(&key())
            .is_none());
    }

    #[test]
    fn only_direct_allocation_oom_is_optional() {
        let fatal = driver::INVALID_VALUE_STATUS;
        assert_eq!(allocation(Ok(7)).unwrap(), Some(7));
        assert_eq!(allocation::<u8>(Err(Error(OOM))).unwrap(), None);
        assert_eq!(allocation::<u8>(Err(Error(fatal))).unwrap_err().0, fatal);
    }
}
