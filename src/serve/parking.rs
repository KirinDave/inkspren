use std::{path::PathBuf, time::Duration};

const MIB: u64 = 1 << 20;

pub(crate) struct Limits {
    pub(crate) ram_bytes: u64,
    pub(crate) sessions: usize,
    pub(crate) disk: Option<Disk>,
}

pub(crate) struct Disk {
    pub(crate) dir: PathBuf,
    pub(crate) bytes: u64,
    pub(crate) after: Duration,
}

pub(crate) struct Options {
    pub(crate) ram_mib: u64,
    pub(crate) sessions: usize,
    pub(crate) device_after_s: u64,
    pub(crate) disk_dir: Option<PathBuf>,
    pub(crate) disk_mib: u64,
    pub(crate) disk_after_s: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            ram_mib: 512,
            sessions: 8,
            device_after_s: 60,
            disk_dir: None,
            disk_mib: 2048,
            disk_after_s: 900,
        }
    }
}

impl Options {
    pub(crate) fn device_idle_after(&self) -> crate::Result<Option<Duration>> {
        if self.device_after_s > 365 * 24 * 60 * 60 {
            return Err("--parking-device-after must be no more than one year in seconds".into());
        }
        Ok((self.device_after_s != 0).then(|| Duration::from_secs(self.device_after_s)))
    }

    pub(crate) fn limits(&self) -> crate::Result<Limits> {
        let ram_bytes = self
            .ram_mib
            .checked_mul(MIB)
            .ok_or("parking RAM limit overflow")?;
        let disk = match self.disk_dir.as_ref() {
            None => None,
            Some(dir) => {
                if self.disk_after_s > 365 * 24 * 60 * 60 {
                    return Err(
                        "--parking-disk-after must be no more than one year in seconds".into(),
                    );
                }
                let bytes = self
                    .disk_mib
                    .checked_mul(MIB)
                    .ok_or("parking disk limit overflow")?;
                Some(Disk {
                    dir: dir.clone(),
                    bytes,
                    after: Duration::from_secs(self.disk_after_s),
                })
            }
        };
        if self.sessions > 64 {
            return Err("--parking-sessions must be in 0..=64".into());
        }
        Ok(Limits {
            ram_bytes,
            sessions: self.sessions,
            disk,
        })
    }
}
