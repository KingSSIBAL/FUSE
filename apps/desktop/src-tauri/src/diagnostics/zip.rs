//! Deflate-compressed PKZIP writer with `flate2::Crc` and atomic sibling temp-file rename.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use flate2::write::DeflateEncoder;
use flate2::{Compression, Crc};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_ZIP_SEQ: AtomicU64 = AtomicU64::new(0);

fn dos_datetime_from_epoch(epoch_secs: u64) -> (u16, u16) {
    let dt = time::OffsetDateTime::from_unix_timestamp(i64::try_from(epoch_secs).unwrap_or(0))
        .unwrap_or(time::OffsetDateTime::UNIX_EPOCH);
    let yr = u16::try_from(dt.year().clamp(1980, 2107) - 1980).unwrap_or(0);
    let dos_date = (yr << 9) | (u16::from(u8::from(dt.month())) << 5) | u16::from(dt.day());
    let dos_time =
        (u16::from(dt.hour()) << 11) | (u16::from(dt.minute()) << 5) | u16::from(dt.second() / 2);
    (dos_time, dos_date)
}

struct ZipEntryMeta<'a> {
    name: &'a [u8],
    name_len: u16,
    crc32: u32,
    compressed_len: u32,
    uncompressed_len: u32,
    local_header_offset: u32,
}

fn push_zip_common_header(
    archive: &mut Vec<u8>,
    dos_time: u16,
    dos_date: u16,
    meta: &ZipEntryMeta<'_>,
) {
    archive.extend_from_slice(&20_u16.to_le_bytes()); // version needed: 2.0
    archive.extend_from_slice(&0x0800_u16.to_le_bytes()); // UTF-8 filename flag
    archive.extend_from_slice(&8_u16.to_le_bytes()); // Deflate
    archive.extend_from_slice(&dos_time.to_le_bytes());
    archive.extend_from_slice(&dos_date.to_le_bytes());
    archive.extend_from_slice(&meta.crc32.to_le_bytes());
    archive.extend_from_slice(&meta.compressed_len.to_le_bytes());
    archive.extend_from_slice(&meta.uncompressed_len.to_le_bytes());
    archive.extend_from_slice(&meta.name_len.to_le_bytes());
    archive.extend_from_slice(&0_u16.to_le_bytes()); // extra len
}

fn write_atomic_file(output_path: &Path, data: &[u8]) -> io::Result<()> {
    let file_name = output_path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing output filename"))?
        .to_string_lossy();
    let seq = TMP_ZIP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path =
        output_path.with_file_name(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));

    let write_and_rename = || -> io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(data)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp_path, output_path)
    };
    if let Err(err) = write_and_rename() {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

// ponytail: classic 32-bit PKZIP (<4 GiB total, <65535 entries); upgrade to ZIP64 if support bundles ever exceed 4 GiB.
pub(super) fn write_deflate_zip(
    output_path: &Path,
    entries: &[(String, Vec<u8>)],
    epoch_secs: u64,
) -> io::Result<()> {
    if let Some(parent) = output_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let (dos_time, dos_date) = dos_datetime_from_epoch(epoch_secs);
    let mut archive = Vec::new();
    let mut cd_entries = Vec::with_capacity(entries.len());

    for (name, data) in entries {
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZIP entry name too long"))?;
        let uncompressed_len = u32::try_from(data.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZIP entry too large"))?;
        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(data)?;
        let compressed = encoder.finish()?;
        let compressed_len = u32::try_from(compressed.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "ZIP compressed entry too large")
        })?;
        let local_header_offset = u32::try_from(archive.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "ZIP archive offset overflow")
        })?;
        let mut crc = Crc::new();
        crc.update(data);
        let meta = ZipEntryMeta {
            name: name_bytes,
            name_len,
            crc32: crc.sum(),
            compressed_len,
            uncompressed_len,
            local_header_offset,
        };

        archive.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        push_zip_common_header(&mut archive, dos_time, dos_date, &meta);
        archive.extend_from_slice(meta.name);
        archive.extend_from_slice(&compressed);
        cd_entries.push(meta);
    }

    let cd_offset = u32::try_from(archive.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "ZIP central dir offset overflow",
        )
    })?;
    for meta in &cd_entries {
        archive.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        archive.extend_from_slice(&20_u16.to_le_bytes()); // version made by
        push_zip_common_header(&mut archive, dos_time, dos_date, meta);
        archive.extend_from_slice(&[0_u8; 10]); // comment len, disk start, internal/external attrs
        archive.extend_from_slice(&meta.local_header_offset.to_le_bytes());
        archive.extend_from_slice(meta.name);
    }

    let cd_end = u32::try_from(archive.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZIP central dir size overflow"))?;
    let entry_count = u16::try_from(cd_entries.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZIP too many entries"))?;

    archive.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    archive.extend_from_slice(&[0_u8; 4]); // disk number + central dir start disk
    archive.extend_from_slice(&entry_count.to_le_bytes());
    archive.extend_from_slice(&entry_count.to_le_bytes());
    archive.extend_from_slice(&(cd_end - cd_offset).to_le_bytes());
    archive.extend_from_slice(&cd_offset.to_le_bytes());
    archive.extend_from_slice(&0_u16.to_le_bytes()); // comment len

    write_atomic_file(output_path, &archive)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_zip_dir(label: &str) -> io::Result<PathBuf> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "fuse_zip_unit_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn dos_datetime_from_epoch_packs_bits_and_clamps_bounds() {
        assert_eq!(dos_datetime_from_epoch(315_532_800), (0x0000, 0x0021));
        assert_eq!(dos_datetime_from_epoch(1_784_468_738), (0x6DB3, 0x5CF3));
        assert_eq!(dos_datetime_from_epoch(0), (0x0000, 0x0021));
        assert_eq!(
            dos_datetime_from_epoch(4_417_977_600),
            (0x0000, (127 << 9) | (1 << 5) | 1)
        );
        assert_eq!(dos_datetime_from_epoch(u64::MAX), (0x0000, 0x0021));
    }

    #[test]
    fn write_deflate_zip_replaces_atomically_and_cleans_up_tmp_on_error() -> io::Result<()> {
        let dir = unique_zip_dir("atomic")?;
        let res = (|| -> io::Result<()> {
            let target = dir.join("bundle.zip");
            fs::write(&target, b"corrupt_previous_contents")?;
            write_deflate_zip(
                &target,
                &[("manifest.json".to_string(), b"{}".to_vec())],
                1_784_468_738,
            )?;
            let bytes = fs::read(&target)?;
            assert!(bytes.starts_with(&0x0403_4b50_u32.to_le_bytes()));

            // Renaming onto an existing directory fails; verify sibling .tmp is cleaned up.
            let bad_dir_target = dir.join("collision_dir.zip");
            fs::create_dir_all(&bad_dir_target)?;
            assert!(write_deflate_zip(&bad_dir_target, &[], 1_784_468_738).is_err());

            let leftover_tmps: Vec<_> = fs::read_dir(&dir)?
                .filter_map(Result::ok)
                .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
                .collect();
            assert!(
                leftover_tmps.is_empty(),
                "unexpected leftover temp files: {leftover_tmps:?}"
            );
            Ok(())
        })();
        let _ = fs::remove_dir_all(&dir);
        res
    }
}
