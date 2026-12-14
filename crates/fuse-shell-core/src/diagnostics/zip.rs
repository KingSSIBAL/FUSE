//! Deflate-compressed PKZIP writer with `flate2::Crc` and atomic sibling temp-file rename.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use flate2::write::DeflateEncoder;
use flate2::{Compression, Crc};
use rand::RngCore;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_ZIP_SEQ: AtomicU64 = AtomicU64::new(0);
const TMP_CREATE_MAX_ATTEMPTS: usize = 16;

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

const RENAME_MAX_ATTEMPTS: usize = 5;
const RENAME_RETRY_BASE_DELAY: std::time::Duration = std::time::Duration::from_millis(25);

fn is_transient_windows_rename_error(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::PermissionDenied || matches!(err.raw_os_error(), Some(5 | 32))
}

fn rename_with_retry_using(
    max_attempts: usize,
    base_delay: std::time::Duration,
    mut op: impl FnMut() -> io::Result<()>,
) -> io::Result<()> {
    let attempts = max_attempts.max(1);
    for attempt in 1..=attempts {
        match op() {
            Ok(()) => return Ok(()),
            Err(err) if attempt < attempts && is_transient_windows_rename_error(&err) => {
                if !base_delay.is_zero() {
                    let mult = u32::try_from(attempt).unwrap_or(u32::MAX);
                    std::thread::sleep(base_delay.saturating_mul(mult));
                }
            }
            Err(err) => return Err(err),
        }
    }
    unreachable!("attempts >= 1 always returns inside loop")
}

fn create_unique_tmp_file_with(
    output_path: &Path,
    file_name: &str,
    mut next_tag: impl FnMut() -> String,
) -> io::Result<(PathBuf, File)> {
    for _ in 0..TMP_CREATE_MAX_ATTEMPTS {
        let tag = next_tag();
        let tmp_path = output_path.with_file_name(format!(".{file_name}.{tag}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((tmp_path, file)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "failed to create unique temporary zip file",
    ))
}

fn write_atomic_file(output_path: &Path, data: &[u8]) -> io::Result<()> {
    let file_name = output_path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing output filename"))?
        .to_string_lossy();
    let pid = std::process::id();
    let (tmp_path, mut f) = create_unique_tmp_file_with(output_path, &file_name, || {
        let seq = TMP_ZIP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut rng = rand::rng();
        let n1 = rng.next_u64();
        let n2 = rng.next_u64();
        format!("{pid}.{seq}.{n1:016x}{n2:016x}")
    })?;

    let write_and_rename = || -> io::Result<()> {
        f.write_all(data)?;
        f.sync_all()?;
        drop(f);
        rename_with_retry_using(RENAME_MAX_ATTEMPTS, RENAME_RETRY_BASE_DELAY, || {
            fs::rename(&tmp_path, output_path)
        })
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

    #[test]
    fn rename_with_retry_handles_transient_locks_non_retryable_errors_and_exhaustion() {
        let mut calls = 0usize;
        let ok = rename_with_retry_using(5, std::time::Duration::ZERO, || {
            calls += 1;
            if calls < 3 {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "transient AV lock",
                ))
            } else {
                Ok(())
            }
        });
        assert!(ok.is_ok());
        assert_eq!(calls, 3);

        let mut sharing_calls = 0usize;
        let ok_sharing = rename_with_retry_using(5, std::time::Duration::ZERO, || {
            sharing_calls += 1;
            if sharing_calls == 1 {
                Err(io::Error::from_raw_os_error(32))
            } else {
                Ok(())
            }
        });
        assert!(ok_sharing.is_ok());
        assert_eq!(sharing_calls, 2);

        let mut non_retry_calls = 0usize;
        let err_nf = rename_with_retry_using(5, std::time::Duration::ZERO, || {
            non_retry_calls += 1;
            Err(io::Error::new(io::ErrorKind::NotFound, "missing"))
        });
        assert_eq!(
            err_nf.err().map(|e| e.kind()),
            Some(io::ErrorKind::NotFound)
        );
        assert_eq!(non_retry_calls, 1);

        let mut exhaust_calls = 0usize;
        let err_exhaust = rename_with_retry_using(5, std::time::Duration::ZERO, || {
            exhaust_calls += 1;
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "still locked",
            ))
        });
        assert_eq!(
            err_exhaust.err().map(|e| e.kind()),
            Some(io::ErrorKind::PermissionDenied)
        );
        assert_eq!(exhaust_calls, 5);

        let mut delayed_calls = 0usize;
        let ok_delayed = rename_with_retry_using(3, std::time::Duration::from_millis(1), || {
            delayed_calls += 1;
            if delayed_calls == 1 {
                Err(io::Error::from_raw_os_error(5))
            } else {
                Ok(())
            }
        });
        assert!(ok_delayed.is_ok());
        assert_eq!(delayed_calls, 2);
    }

    #[test]
    fn f021_create_unique_tmp_file_refuses_clobber_retries_and_handles_exhaustion() -> io::Result<()>
    {
        let dir = unique_zip_dir("create_new")?;
        let res = (|| -> io::Result<()> {
            let target = dir.join("bundle.zip");
            let collided = dir.join(".bundle.zip.collide.tmp");
            fs::write(&collided, b"untouched_existing_target")?;

            let mut tags = ["collide", "fresh_unique"].into_iter();
            let (created_path, mut file) =
                create_unique_tmp_file_with(&target, "bundle.zip", || {
                    tags.next().unwrap_or("fallback").to_string()
                })?;
            file.write_all(b"new_zip_bytes")?;
            drop(file);

            assert_eq!(created_path, dir.join(".bundle.zip.fresh_unique.tmp"));
            assert_eq!(
                fs::read(&collided)?,
                b"untouched_existing_target",
                "create_new(true) must never overwrite pre-existing colliding file"
            );

            // Exhausting all attempts on colliding names returns AlreadyExists without clobbering.
            let err = create_unique_tmp_file_with(&target, "bundle.zip", || "collide".to_string());
            assert_eq!(
                err.err().map(|e| e.kind()),
                Some(io::ErrorKind::AlreadyExists)
            );
            assert_eq!(fs::read(&collided)?, b"untouched_existing_target");
            Ok(())
        })();
        let _ = fs::remove_dir_all(&dir);
        res
    }

    #[test]
    fn write_deflate_zip_rejects_missing_filename_and_overlong_entry_name() -> io::Result<()> {
        let missing = write_atomic_file(Path::new(""), b"abc");
        assert_eq!(
            missing.err().map(|e| e.kind()),
            Some(io::ErrorKind::InvalidInput)
        );

        let dir = unique_zip_dir("long_name")?;
        let target = dir.join("overlong.zip");
        let long_name = "a".repeat(usize::from(u16::MAX) + 1);
        let err = write_deflate_zip(&target, &[(long_name, b"x".to_vec())], 1_784_468_738);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(
            err.err().map(|e| e.kind()),
            Some(io::ErrorKind::InvalidData)
        );
        Ok(())
    }

    fn parse_and_inflate_zip(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
        use flate2::read::DeflateDecoder;
        use std::io::Read as _;

        if bytes.len() < 22 {
            return Err("zip shorter than EOCD".to_string());
        }
        let eocd_off = bytes.len() - 22;
        if &bytes[eocd_off..eocd_off + 4] != b"PK\x05\x06" {
            return Err("missing EOCD signature".to_string());
        }
        let entry_count = usize::from(u16::from_le_bytes([
            bytes[eocd_off + 8],
            bytes[eocd_off + 9],
        ]));
        let cd_size = usize::try_from(u32::from_le_bytes([
            bytes[eocd_off + 12],
            bytes[eocd_off + 13],
            bytes[eocd_off + 14],
            bytes[eocd_off + 15],
        ]))
        .map_err(|_| "cd_size overflow".to_string())?;
        let cd_offset = usize::try_from(u32::from_le_bytes([
            bytes[eocd_off + 16],
            bytes[eocd_off + 17],
            bytes[eocd_off + 18],
            bytes[eocd_off + 19],
        ]))
        .map_err(|_| "cd_offset overflow".to_string())?;
        if cd_offset.checked_add(cd_size) != Some(eocd_off) {
            return Err("cd_size mismatch".to_string());
        }

        let mut pos = cd_offset;
        let mut out = Vec::with_capacity(entry_count);
        for _ in 0..entry_count {
            if pos + 46 > eocd_off || &bytes[pos..pos + 4] != b"PK\x01\x02" {
                return Err("bad central dir header".to_string());
            }
            let expected_crc = u32::from_le_bytes([
                bytes[pos + 16],
                bytes[pos + 17],
                bytes[pos + 18],
                bytes[pos + 19],
            ]);
            let comp_len = usize::try_from(u32::from_le_bytes([
                bytes[pos + 20],
                bytes[pos + 21],
                bytes[pos + 22],
                bytes[pos + 23],
            ]))
            .map_err(|_| "comp_len overflow".to_string())?;
            let uncomp_len = usize::try_from(u32::from_le_bytes([
                bytes[pos + 24],
                bytes[pos + 25],
                bytes[pos + 26],
                bytes[pos + 27],
            ]))
            .map_err(|_| "uncomp_len overflow".to_string())?;
            let name_len = usize::from(u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]));
            let local_off = usize::try_from(u32::from_le_bytes([
                bytes[pos + 42],
                bytes[pos + 43],
                bytes[pos + 44],
                bytes[pos + 45],
            ]))
            .map_err(|_| "local_off overflow".to_string())?;
            let name = String::from_utf8(bytes[pos + 46..pos + 46 + name_len].to_vec())
                .map_err(|e| e.to_string())?;
            pos += 46 + name_len;

            if local_off + 30 + name_len + comp_len > cd_offset
                || &bytes[local_off..local_off + 4] != b"PK\x03\x04"
            {
                return Err("bad local header".to_string());
            }
            let comp_start = local_off + 30 + name_len;
            let comp_slice = &bytes[comp_start..comp_start + comp_len];
            let mut dec = DeflateDecoder::new(comp_slice);
            let mut inflated = Vec::with_capacity(uncomp_len);
            dec.read_to_end(&mut inflated).map_err(|e| e.to_string())?;
            if inflated.len() != uncomp_len {
                return Err("uncompressed length mismatch".to_string());
            }
            let mut crc = Crc::new();
            crc.update(&inflated);
            if crc.sum() != expected_crc {
                return Err("crc32 mismatch".to_string());
            }
            out.push((name, inflated));
        }
        Ok(out)
    }

    #[test]
    fn create_unique_tmp_file_with_returns_non_collision_errors_immediately() {
        let missing = std::env::temp_dir()
            .join(format!("fuse_nonexistent_zip_dir_{}", std::process::id()))
            .join("nested")
            .join("out.zip");
        let mut calls = 0usize;
        let result = create_unique_tmp_file_with(&missing, "out.zip", || {
            calls += 1;
            format!("tag_{calls}")
        });
        let Err(err) = result else {
            panic!("expected NotFound error for missing parent directory");
        };
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert_eq!(calls, 1);
    }

    fn zip_proptest_config() -> proptest::prelude::ProptestConfig {
        let cases = std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(128);
        proptest::prelude::ProptestConfig {
            cases,
            ..proptest::prelude::ProptestConfig::default()
        }
    }

    proptest::proptest! {
        #![proptest_config(zip_proptest_config())]

        #[test]
        fn prop_dos_datetime_from_epoch_produces_valid_bitfields(epoch_secs in proptest::prelude::any::<u64>()) {
            let (dos_time, dos_date) = dos_datetime_from_epoch(epoch_secs);
            let sec_half = dos_time & 0x1F;
            let minute = (dos_time >> 5) & 0x3F;
            let hour = (dos_time >> 11) & 0x1F;
            let day = dos_date & 0x1F;
            let month = (dos_date >> 5) & 0x0F;
            let year_off = (dos_date >> 9) & 0x7F;
            proptest::prop_assert!(sec_half <= 29);
            proptest::prop_assert!(minute <= 59);
            proptest::prop_assert!(hour <= 23);
            proptest::prop_assert!((1..=31).contains(&day));
            proptest::prop_assert!((1..=12).contains(&month));
            proptest::prop_assert!(year_off <= 127);
            if epoch_secs < 315_532_800 {
                proptest::prop_assert_eq!(year_off, 0);
            }
        }

        #[test]
        fn prop_write_deflate_zip_roundtrips_arbitrary_entries(
            entries in proptest::collection::vec(
                ("[A-Za-z0-9_./-]{1,24}", proptest::collection::vec(proptest::prelude::any::<u8>(), 0..=256)),
                0..=6,
            ),
            epoch_secs in proptest::prelude::any::<u64>(),
        ) {
            let dir = unique_zip_dir("prop_rt")
                .map_err(|e| proptest::test_runner::TestCaseError::fail(e.to_string()))?;
            let zip_path = dir.join("roundtrip.zip");
            let write_res = write_deflate_zip(&zip_path, &entries, epoch_secs);
            let read_res = write_res.and_then(|()| fs::read(&zip_path));
            let _ = fs::remove_dir_all(&dir);
            let raw = read_res.map_err(|e| proptest::test_runner::TestCaseError::fail(e.to_string()))?;
            let decoded = parse_and_inflate_zip(&raw)
                .map_err(proptest::test_runner::TestCaseError::fail)?;
            proptest::prop_assert_eq!(decoded, entries);
        }
    }
}
