use crate::geometry::{build_dvd_payload_bit_offsets, SpiralGeometry};
use crate::models::{
    DiscMediaType, RenderSettings, CD_BYTES_PER_SECTOR, CD_SECTORS_PER_SECOND, DVD_BYTES_PER_SECTOR,
    DVD_CHANNEL_BITS_PER_SECTOR, DVD_CLUSTERED_BYTE, DVD_DISPERSED_BYTE, DvdDsvMode,
    DVD_WRITESAFE_BRIGHT, DVD_WRITESAFE_DARK_L1, DVD_WRITESAFE_DARK_L2, ISO9660_HEADER_SECTORS,
};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;

pub struct DvdScrambler { keystreams: [[u8; DVD_BYTES_PER_SECTOR]; 16] }
impl DvdScrambler {
    const PRESETS: [u16; 16] = [0x0001, 0x5500, 0x0002, 0x2A00, 0x0004, 0x5400, 0x0008, 0x2800, 0x0010, 0x5000, 0x0020, 0x2001, 0x0040, 0x4002, 0x0080, 0x0005];
    pub fn new() -> Self {
        let mut keystreams = [[0u8; DVD_BYTES_PER_SECTOR]; 16];
        for (p, &preset) in Self::PRESETS.iter().enumerate() {
            let mut reg = preset;
            for k in 0..DVD_BYTES_PER_SECTOR {
                keystreams[p][k] = (reg & 0xFF) as u8;
                for _ in 0..8 { let fb = ((reg >> 14) ^ (reg >> 10)) & 1; reg = ((reg << 1) & 0x7FFF) | fb; }
            }
        }
        Self { keystreams }
    }
    #[inline]
    pub fn keystream_for_lba(&self, lba: usize) -> &[u8; DVD_BYTES_PER_SECTOR] { &self.keystreams[(lba >> 4) & 0x0F] }
}

const DVD_WORDS_PER_SECTOR: usize = DVD_BYTES_PER_SECTOR / 4;

struct PreXoredDvdLut {
    dark_u32: Vec<[u32; DVD_WORDS_PER_SECTOR]>,
    bright_u32: Vec<[u32; DVD_WORDS_PER_SECTOR]>,
}

impl PreXoredDvdLut {
    fn new(scrambler: &DvdScrambler, dsv_mode: DvdDsvMode) -> Self {
        let mut dark_u32 = vec![[0u32; DVD_WORDS_PER_SECTOR]; 64];
        let mut bright_u32 = vec![[0u32; DVD_WORDS_PER_SECTOR]; 64];
        for p in 0..16usize {
            let ks = &scrambler.keystreams[p];
            for lba_mod4 in 0..4usize {
                let slot = (p << 2) | lba_mod4;
                for q in 0..DVD_WORDS_PER_SECTOR {
                    let mut db = [0u8; 4];
                    let mut bb = [0u8; 4];
                    for b in 0..4usize {
                        let k = (q << 2) + b;
                        let (q_dark, q_bright) = match dsv_mode {
                            DvdDsvMode::Off => (DVD_DISPERSED_BYTE, DVD_CLUSTERED_BYTE),
                            DvdDsvMode::WriteSafeL1 => {
                                if (k & 3) == 0 {
                                    let idx = (lba_mod4.wrapping_add(k >> 2)) & 3;
                                    (DVD_WRITESAFE_DARK_L1[idx], DVD_WRITESAFE_BRIGHT[idx])
                                } else {
                                    (DVD_DISPERSED_BYTE, DVD_CLUSTERED_BYTE)
                                }
                            }
                            DvdDsvMode::WriteSafeL2 => {
                                let qb = if (k & 3) == 0 {
                                    DVD_WRITESAFE_BRIGHT[(lba_mod4.wrapping_add(k >> 2)) & 3]
                                } else {
                                    DVD_CLUSTERED_BYTE
                                };
                                let qd = if (k & 1) == 0 {
                                    DVD_WRITESAFE_DARK_L2[(lba_mod4.wrapping_add(k >> 1)) & 3]
                                } else {
                                    DVD_DISPERSED_BYTE
                                };
                                (qd, qb)
                            }
                        };
                        db[b] = q_dark ^ ks[k];
                        bb[b] = q_bright ^ ks[k];
                    }
                    dark_u32[slot][q] = u32::from_ne_bytes(db);
                    bright_u32[slot][q] = u32::from_ne_bytes(bb);
                }
            }
        }
        Self { dark_u32, bright_u32 }
    }

    #[inline(always)]
    fn rows_for_lba(&self, lba: usize) -> (&[u32; DVD_WORDS_PER_SECTOR], &[u32; DVD_WORDS_PER_SECTOR]) {
        let slot = (((lba >> 4) & 0x0F) << 2) | (lba & 3);
        (&self.dark_u32[slot], &self.bright_u32[slot])
    }
}

fn pack_tone_bitset(tone_grid: &[u8]) -> Vec<u64> {
    let words = (tone_grid.len() + 63) >> 6;
    let mut bits = vec![0u64; words];
    bits.par_iter_mut().enumerate().for_each(|(w_idx, word)| {
        let base = w_idx << 6;
        let end = (base + 64).min(tone_grid.len());
        let mut acc = 0u64;
        for i in base..end {
            if tone_grid[i] >= 128 {
                acc |= 1u64 << (i - base);
            }
        }
        *word = acc;
    });
    bits
}

pub fn build_minimal_iso9660_header(volume_label: &str, total_sectors: u32) -> Vec<u8> {
    let mut buf = vec![0u8; ISO9660_HEADER_SECTORS * DVD_BYTES_PER_SECTOR];
    let label: String = volume_label.to_ascii_uppercase().chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).take(32).collect();
    let label = if label.is_empty() { "LASER_DISC_ART" } else { &label };
    let fill_ascii = |b: &mut [u8], off: usize, len: usize, text: &str| {
        for x in &mut b[off..off + len] { *x = b' '; }
        let n = text.len().min(len);
        b[off..off + n].copy_from_slice(&text.as_bytes()[..n]);
    };
    let wb16 = |b: &mut [u8], o: usize, v: u16| { b[o..o + 2].copy_from_slice(&v.to_le_bytes()); b[o + 2..o + 4].copy_from_slice(&v.to_be_bytes()); };
    let wb32 = |b: &mut [u8], o: usize, v: u32| { b[o..o + 4].copy_from_slice(&v.to_le_bytes()); b[o + 4..o + 8].copy_from_slice(&v.to_be_bytes()); };

    let pvd = 16 * 2048;
    buf[pvd] = 0x01; buf[pvd + 1..pvd + 6].copy_from_slice(b"CD001"); buf[pvd + 6] = 0x01;
    fill_ascii(&mut buf, pvd + 8, 32, "LASERDISCART");
    fill_ascii(&mut buf, pvd + 40, 32, label);
    wb32(&mut buf, pvd + 80, total_sectors); wb16(&mut buf, pvd + 120, 1); wb16(&mut buf, pvd + 124, 1); wb16(&mut buf, pvd + 128, 2048); wb32(&mut buf, pvd + 132, 10);
    buf[pvd + 140..pvd + 144].copy_from_slice(&18u32.to_le_bytes());
    buf[pvd + 148..pvd + 152].copy_from_slice(&19u32.to_be_bytes());
    let root = pvd + 156;
    buf[root] = 34; wb32(&mut buf, root + 2, 20); wb32(&mut buf, root + 10, 2048);
    buf[root + 18..root + 25].copy_from_slice(&[126, 12, 12, 0, 0, 0, 0]);
    buf[root + 25] = 0x02; wb16(&mut buf, root + 28, 1); buf[root + 32] = 1;
    fill_ascii(&mut buf, pvd + 190, 128, label);
    fill_ascii(&mut buf, pvd + 318, 128, "LASERDISCART RUST ENGINE");
    fill_ascii(&mut buf, pvd + 446, 128, "PLDS DU-8A5LH / IMGBURN");
    fill_ascii(&mut buf, pvd + 574, 128, "LASERDISCART 6.0");
    buf[pvd + 813..pvd + 829].copy_from_slice(b"2026121200000000");
    buf[pvd + 830..pvd + 846].copy_from_slice(b"2026121200000000");
    buf[pvd + 881] = 0x01;
    let term = 17 * 2048; buf[term] = 0xFF; buf[term + 1..term + 6].copy_from_slice(b"CD001"); buf[term + 6] = 0x01;
    let lp = 18 * 2048; buf[lp] = 1; buf[lp + 2..lp + 6].copy_from_slice(&20u32.to_le_bytes()); buf[lp + 6..lp + 8].copy_from_slice(&1u16.to_le_bytes());
    let mp = 19 * 2048; buf[mp] = 1; buf[mp + 2..mp + 6].copy_from_slice(&20u32.to_be_bytes()); buf[mp + 6..mp + 8].copy_from_slice(&1u16.to_be_bytes());
    let rd = 20 * 2048;
    for (idx, id) in [(0usize, 0x00u8), (34usize, 0x01u8)] {
        let o = rd + idx; buf[o] = 34; wb32(&mut buf, o + 2, 20); wb32(&mut buf, o + 10, 2048);
        buf[o + 18..o + 25].copy_from_slice(&[126, 12, 12, 0, 0, 0, 0]);
        buf[o + 25] = 0x02; wb16(&mut buf, o + 28, 1); buf[o + 32] = 1; buf[o + 33] = id;
    }
    buf
}

const DVD_SUB: usize = 16;

struct DvdChordMap {
    seg_ranges: [(usize, usize); DVD_SUB],
    seg_t: [f32; DVD_WORDS_PER_SECTOR],
}

impl DvdChordMap {
    fn new() -> Self {
        let bit_offsets = build_dvd_payload_bit_offsets();
        let mut seg_t = [0.0f32; DVD_WORDS_PER_SECTOR];
        let mut seg_ranges = [(0usize, 0usize); DVD_SUB];
        let mut seg_idx = [0usize; DVD_WORDS_PER_SECTOR];
        let scale = (DVD_SUB as f64) / (DVD_CHANNEL_BITS_PER_SECTOR as f64);
        for q in 0..DVD_WORDS_PER_SECTOR {
            let pos = ((bit_offsets[q * 4 + 2] as f64) * scale).min((DVD_SUB as f64) - 1e-6);
            let s = (pos as usize).min(DVD_SUB - 1);
            seg_idx[q] = s;
            seg_t[q] = (pos - (s as f64)) as f32;
        }
        let mut cur = 0usize;
        for s in 0..DVD_SUB {
            let start = cur;
            while cur < DVD_WORDS_PER_SECTOR && seg_idx[cur] == s { cur += 1; }
            seg_ranges[s] = (start, cur);
        }
        Self { seg_ranges, seg_t }
    }
}

#[inline(always)]
fn render_dvd_sector_fast(
    sector_out: &mut [u8],
    lba: usize,
    geometry: &SpiralGeometry,
    sector_length_mm: f64,
    half_grid_rounded: f32,
    inv_outer_r: f64,
    grid_size: usize,
    grid_shift: Option<u32>,
    tone_bits: &[u64],
    dsv_lut: &PreXoredDvdLut,
    chord_map: &DvdChordMap,
) {
    let (dark_row, bright_row) = dsv_lut.rows_for_lba(lba);
    let sector_start_mm = (lba as f64) * sector_length_mm;
    let (r0, th0) = geometry.arc_length_to_polar(sector_start_mm);
    let (r1, th1) = geometry.arc_length_to_polar(sector_start_mm + sector_length_mm);

    let dr = (r1 - r0) * (inv_outer_r / (DVD_SUB as f64));
    let mut r_px = r0 * inv_outer_r;
    let dth = (th1 - th0) / (DVD_SUB as f64);
    let (mut s_th, mut c_th) = th0.sin_cos();
    let (sd, cd) = dth.sin_cos();

    let mut cx = [0.0f32; DVD_SUB + 1];
    let mut cy = [0.0f32; DVD_SUB + 1];
    for s in 0..=DVD_SUB {
        cx[s] = half_grid_rounded + (r_px * c_th) as f32;
        cy[s] = half_grid_rounded + (r_px * s_th) as f32;
        let next_c = c_th * cd - s_th * sd;
        let next_s = s_th * cd + c_th * sd;
        c_th = next_c;
        s_th = next_s;
        r_px += dr;
    }

    if let Some(shift) = grid_shift {
        let gsz = grid_size;
        for s in 0..DVD_SUB {
            let (q_start, q_end) = chord_map.seg_ranges[s];
            let x0 = cx[s];
            let dx = cx[s + 1] - x0;
            let y0 = cy[s];
            let dy = cy[s + 1] - y0;
            for q in q_start..q_end {
                let t = chord_map.seg_t[q];
                let fx = x0 + t * dx;
                let fy = y0 + t * dy;
                let px = fx as i32 as usize;
                let py = fy as i32 as usize;
                let word = if (px | py) < gsz {
                    let idx = (py << shift) | px;
                    if ((tone_bits[idx >> 6] >> (idx & 63)) & 1) != 0 { bright_row[q] } else { dark_row[q] }
                } else {
                    dark_row[q]
                };
                let off = q << 2;
                sector_out[off..off + 4].copy_from_slice(&word.to_ne_bytes());
            }
        }
    } else {
        let gsz = grid_size;
        for s in 0..DVD_SUB {
            let (q_start, q_end) = chord_map.seg_ranges[s];
            let x0 = cx[s];
            let dx = cx[s + 1] - x0;
            let y0 = cy[s];
            let dy = cy[s + 1] - y0;
            for q in q_start..q_end {
                let t = chord_map.seg_t[q];
                let fx = x0 + t * dx;
                let fy = y0 + t * dy;
                let px = fx as i32 as usize;
                let py = fy as i32 as usize;
                let word = if px < gsz && py < gsz {
                    let idx = py * gsz + px;
                    if ((tone_bits[idx >> 6] >> (idx & 63)) & 1) != 0 { bright_row[q] } else { dark_row[q] }
                } else {
                    dark_row[q]
                };
                let off = q << 2;
                sector_out[off..off + 4].copy_from_slice(&word.to_ne_bytes());
            }
        }
    }
}

pub fn generate_dvd_iso(
    output_path: &Path, tone_grid: &[u8], grid_size: usize, media_type: DiscMediaType,
    settings: &RenderSettings, progress_num: &Arc<AtomicU64>, progress_den: &Arc<AtomicU64>, cancel_flag: &Arc<AtomicBool>,
) -> Result<(), String> {
    let res = generate_dvd_iso_inner(output_path, tone_grid, grid_size, media_type, settings, progress_num, progress_den, cancel_flag);
    if res.is_err() {
        let _ = std::fs::remove_file(output_path);
    }
    res
}

fn generate_dvd_iso_inner(
    output_path: &Path, tone_grid: &[u8], grid_size: usize, media_type: DiscMediaType,
    settings: &RenderSettings, progress_num: &Arc<AtomicU64>, progress_den: &Arc<AtomicU64>, cancel_flag: &Arc<AtomicBool>,
) -> Result<(), String> {
    let geometry = SpiralGeometry::new(media_type, settings);
    let scrambler = DvdScrambler::new();
    let dsv_lut = PreXoredDvdLut::new(&scrambler, settings.dvd_dsv_mode);
    let chord_map = DvdChordMap::new();
    let tone_bits = pack_tone_bitset(tone_grid);

    let sector_length_mm = (DVD_CHANNEL_BITS_PER_SECTOR as f64) * (settings.channel_bit_length_nm * 1e-6);
    let max_sectors = settings.usable_sectors.min(settings.total_sectors);
    let raw_target = ((max_sectors as f64) * (settings.coverage_percent.clamp(10.0, 100.0) as f64) / 100.0) as usize;
    let target_sectors = ((raw_target / 16) * 16).max(64);
    progress_den.store(target_sectors as u64, Ordering::Relaxed);
    progress_num.store(0, Ordering::Relaxed);

    let file = File::create(output_path).map_err(|e| format!("Не удалось создать ISO: {e}"))?;
    let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, file);
    let start_lba = if settings.include_iso9660 {
        let hdr = build_minimal_iso9660_header(&settings.volume_label, target_sectors as u32);
        writer.write_all(&hdr).map_err(|e| format!("Ошибка записи ISO9660: {e}"))?;
        ISO9660_HEADER_SECTORS
    } else { 0 };

    let half_grid = (grid_size as f64) * 0.5;
    let half_grid_rounded = (half_grid + 0.5) as f32;
    let inv_outer_r = half_grid / geometry.r_out;
    let grid_shift = if grid_size.is_power_of_two() { Some(grid_size.trailing_zeros()) } else { None };

    const BATCH: usize = 4096;
    const RING_SLOTS: usize = 4;
    let (tx_full, rx_full) = mpsc::sync_channel::<(Vec<u8>, usize)>(RING_SLOTS);
    let (tx_empty, rx_empty) = mpsc::sync_channel::<Vec<u8>>(RING_SLOTS);
    for _ in 0..RING_SLOTS {
        let _ = tx_empty.send(vec![0u8; BATCH * DVD_BYTES_PER_SECTOR]);
    }

    let writer_handle = thread::spawn(move || -> Result<(), String> {
        while let Ok((buf, valid_bytes)) = rx_full.recv() {
            writer.write_all(&buf[..valid_bytes]).map_err(|e| format!("Ошибка записи ISO: {e}"))?;
            let _ = tx_empty.send(buf);
        }
        writer.flush().map_err(|e| format!("Ошибка сброса буфера: {e}"))?;
        Ok(())
    });

    let mut lba_base = start_lba;
    let mut gen_err: Option<String> = None;

    while lba_base < target_sectors {
        if cancel_flag.load(Ordering::Relaxed) {
            gen_err = Some("Операция отменена пользователем.".to_string());
            break;
        }
        let mut buf = match rx_empty.recv() {
            Ok(b) => b,
            Err(_) => {
                gen_err = Some("Поток записи ISO завершился с ошибкой.".to_string());
                break;
            }
        };
        let count = BATCH.min(target_sectors - lba_base);
        let valid_bytes = count * DVD_BYTES_PER_SECTOR;
        let active = &mut buf[..valid_bytes];
        active.par_chunks_mut(DVD_BYTES_PER_SECTOR).enumerate().for_each(|(i, sector_out)| {
            render_dvd_sector_fast(
                sector_out, lba_base + i, &geometry, sector_length_mm,
                half_grid_rounded, inv_outer_r, grid_size, grid_shift,
                &tone_bits, &dsv_lut, &chord_map,
            );
        });
        if tx_full.send((buf, valid_bytes)).is_err() {
            gen_err = Some("Поток записи ISO прерван.".to_string());
            break;
        }
        lba_base += count;
        progress_num.store(lba_base as u64, Ordering::Relaxed);
    }

    drop(tx_full);
    let io_res = writer_handle
        .join()
        .unwrap_or_else(|_| Err("Аварийное завершение потока записи ISO.".to_string()));
    if let Some(e) = gen_err { return Err(e); }
    io_res
}

pub struct CdCircPreCompensator { rings: [[u8; 128]; 24], head: usize }
impl CdCircPreCompensator {
    const PRE_DELAYS: [usize; 24] = [
        107, 102, 99, 94, 45, 40, 37, 32, 91, 86, 83, 78,
        29, 24, 21, 16, 75, 70, 67, 62, 13, 8, 5, 0,
    ];
    pub fn new() -> Self { Self { rings: [[0xAAu8; 128]; 24], head: 0 } }
    #[inline]
    pub fn process_frame(&mut self, desired: &[u8], out: &mut [u8]) {
        for lane in 0..24 {
            let d = Self::PRE_DELAYS[lane];
            if d == 0 { out[lane] = desired[lane]; }
            else { self.rings[lane][(self.head + d) & 127] = desired[lane]; out[lane] = self.rings[lane][self.head]; }
        }
        self.head = (self.head + 1) & 127;
    }
}

pub fn generate_cd_bin_cue(
    cue_path: &Path, tone_grid: &[u8], grid_size: usize, settings: &RenderSettings,
    progress_num: &Arc<AtomicU64>, progress_den: &Arc<AtomicU64>, cancel_flag: &Arc<AtomicBool>,
) -> Result<(), String> {
    let bin_path: PathBuf = cue_path.with_extension("bin");
    let res = generate_cd_bin_cue_inner(cue_path, &bin_path, tone_grid, grid_size, settings, progress_num, progress_den, cancel_flag);
    if res.is_err() {
        let _ = std::fs::remove_file(&bin_path);
        let _ = std::fs::remove_file(cue_path);
    }
    res
}

fn generate_cd_bin_cue_inner(
    cue_path: &Path, bin_path: &Path, tone_grid: &[u8], grid_size: usize, settings: &RenderSettings,
    progress_num: &Arc<AtomicU64>, progress_den: &Arc<AtomicU64>, cancel_flag: &Arc<AtomicBool>,
) -> Result<(), String> {
    const TWO: [u8; 2] = [0xAA, 0x0D];
    const FOUR: [u8; 4] = [0xAA, 0x63, 0x10, 0x0D];
    const CD_SUB: usize = 8;
    let bin_name = bin_path.file_name().and_then(|s| s.to_str()).unwrap_or("laser_art_cd.bin");
    let geometry = SpiralGeometry::new(DiscMediaType::CdR, settings);
    let sector_length_mm = settings.linear_velocity_mm_s / CD_SECTORS_PER_SECOND;
    let max_sectors = settings.usable_sectors.min(settings.total_sectors);
    let target_sectors = (((max_sectors as f64) * (settings.coverage_percent.clamp(10.0, 100.0) as f64) / 100.0) as usize).max(150);
    progress_den.store(target_sectors as u64, Ordering::Relaxed);
    progress_num.store(0, Ordering::Relaxed);

    let file = File::create(bin_path).map_err(|e| format!("Не удалось создать BIN: {e}"))?;
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, file);
    let mut circ = if settings.use_circ_precomp { Some(CdCircPreCompensator::new()) } else { None };
    let half_grid = (grid_size as f64) * 0.5;
    let half_grid_rounded = (half_grid + 0.5) as f32;
    let inv_outer_r = half_grid / geometry.r_out;
    let cd_four_level = settings.cd_four_level;

    let mut seg_t = [0.0f32; CD_BYTES_PER_SECTOR];
    let mut seg_ranges = [(0usize, 0usize); CD_SUB];
    let mut seg_idx = [0usize; CD_BYTES_PER_SECTOR];
    for k in 0..CD_BYTES_PER_SECTOR {
        let pos = ((k as f64 + 0.5) / (CD_BYTES_PER_SECTOR as f64)) * (CD_SUB as f64);
        let s = (pos as usize).min(CD_SUB - 1);
        seg_idx[k] = s;
        seg_t[k] = (pos - (s as f64)) as f32;
    }
    let mut cur = 0usize;
    for s in 0..CD_SUB {
        let start = cur;
        while cur < CD_BYTES_PER_SECTOR && seg_idx[cur] == s { cur += 1; }
        seg_ranges[s] = (start, cur);
    }

    const CD_BATCH: usize = 2048;
    let mut raw_batch = vec![0u8; CD_BATCH * CD_BYTES_PER_SECTOR];
    let mut out_batch = vec![0u8; CD_BATCH * CD_BYTES_PER_SECTOR];
    let mut lba_base = 0usize;

    while lba_base < target_sectors {
        if cancel_flag.load(Ordering::Relaxed) {
            return Err("Операция отменена пользователем.".to_string());
        }
        let count = CD_BATCH.min(target_sectors - lba_base);
        let active_raw = &mut raw_batch[..count * CD_BYTES_PER_SECTOR];
        active_raw.par_chunks_mut(CD_BYTES_PER_SECTOR).enumerate().for_each(|(i, sector_raw)| {
            let lba = lba_base + i;
            let start_mm = (lba as f64) * sector_length_mm;
            let (r0, th0) = geometry.arc_length_to_polar(start_mm);
            let (r1, th1) = geometry.arc_length_to_polar(start_mm + sector_length_mm);
            let dr = (r1 - r0) * (inv_outer_r / (CD_SUB as f64));
            let mut r_px = r0 * inv_outer_r;
            let dth = (th1 - th0) / (CD_SUB as f64);
            let (mut s_th, mut c_th) = th0.sin_cos();
            let (sd, cd) = dth.sin_cos();
            let mut cx = [0.0f32; CD_SUB + 1];
            let mut cy = [0.0f32; CD_SUB + 1];
            for s in 0..=CD_SUB {
                cx[s] = half_grid_rounded + (r_px * c_th) as f32;
                cy[s] = half_grid_rounded + (r_px * s_th) as f32;
                let nc = c_th * cd - s_th * sd;
                let ns = s_th * cd + c_th * sd;
                c_th = nc; s_th = ns; r_px += dr;
            }
            for s in 0..CD_SUB {
                let (k_start, k_end) = seg_ranges[s];
                let x0 = cx[s]; let dx = cx[s + 1] - x0;
                let y0 = cy[s]; let dy = cy[s + 1] - y0;
                for k in k_start..k_end {
                    let t = seg_t[k];
                    let fx = x0 + t * dx;
                    let fy = y0 + t * dy;
                    let px = fx as i32 as usize;
                    let py = fy as i32 as usize;
                    let tone = if px < grid_size && py < grid_size { tone_grid[py * grid_size + px] } else { 0 };
                    sector_raw[k] = if cd_four_level { FOUR[(tone >> 6) as usize] } else if tone >= 128 { TWO[1] } else { TWO[0] };
                }
            }
        });

        if let Some(ref mut c) = circ {
            let active_out = &mut out_batch[..count * CD_BYTES_PER_SECTOR];
            for s in 0..count {
                let base = s * CD_BYTES_PER_SECTOR;
                for f in 0..98 {
                    let off = base + f * 24;
                    c.process_frame(&active_raw[off..off + 24], &mut active_out[off..off + 24]);
                }
            }
            writer.write_all(active_out).map_err(|e| format!("Ошибка записи BIN: {e}"))?;
        } else {
            writer.write_all(active_raw).map_err(|e| format!("Ошибка записи BIN: {e}"))?;
        }
        lba_base += count;
        progress_num.store(lba_base as u64, Ordering::Relaxed);
    }
    writer.flush().map_err(|e| format!("Ошибка сброса буфера BIN: {e}"))?;
    let cue = format!("FILE \"{bin_name}\" BINARY\r\n  TRACK 01 AUDIO\r\n    INDEX 01 00:00:00\r\n");
    std::fs::write(cue_path, cue.as_bytes()).map_err(|e| format!("Ошибка записи CUE: {e}"))?;
    progress_num.store(target_sectors as u64, Ordering::Relaxed);
    Ok(())
}

pub fn launch_imgburn(image_path: &Path, media_type: DiscMediaType) -> Result<String, String> {
    let mut candidates: Vec<PathBuf> = vec![
        PathBuf::from(r"C:\Program Files (x86)\ImgBurn\ImgBurn.exe"),
        PathBuf::from(r"C:\Program Files\ImgBurn\ImgBurn.exe"),
    ];
    if let Ok(pf86) = std::env::var("ProgramFiles(x86)") {
        candidates.push(PathBuf::from(pf86).join("ImgBurn").join("ImgBurn.exe"));
    }
    if let Ok(pf) = std::env::var("ProgramFiles") {
        candidates.push(PathBuf::from(pf).join("ImgBurn").join("ImgBurn.exe"));
    }
    let exe = candidates
        .into_iter()
        .find(|p| p.exists())
        .ok_or_else(|| "ImgBurn не найден в Program Files. Откройте файл вручную в ImgBurn → «Write image file to disc».".to_string())?;
    let speed = if media_type == DiscMediaType::CdR { "8x" } else { "4x" };
    Command::new(&exe)
        .args(["/MODE", "WRITE", "/SRC"])
        .arg(image_path)
        .args(["/SPEED", speed, "/VERIFY", "NO"])
        .spawn()
        .map_err(|e| format!("Не удалось запустить ImgBurn: {e}"))?;
    Ok(format!("ImgBurn запущен ({speed}, без верификации) с образом {}", image_path.display()))
}

pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    pub fn new() -> Self {
        Self { state: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19], buf: [0u8; 64], buf_len: 0, total_bits: 0 }
    }
    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 { w[i] = u32::from_be_bytes([block[4*i], block[4*i+1], block[4*i+2], block[4*i+3]]); }
        for i in 16..64 {
            let s0 = w[i-15].rotate_right(7) ^ w[i-15].rotate_right(18) ^ (w[i-15] >> 3);
            let s1 = w[i-2].rotate_right(17) ^ w[i-2].rotate_right(19) ^ (w[i-2] >> 10);
            w[i] = w[i-16].wrapping_add(s0).wrapping_add(w[i-7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(Self::K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g; g = f; f = e; e = d.wrapping_add(t1); d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        let add = [a, b, c, d, e, f, g, h];
        for i in 0..8 { self.state[i] = self.state[i].wrapping_add(add[i]); }
    }
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 { let blk = self.buf; self.compress(&blk); self.buf_len = 0; }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64]; blk.copy_from_slice(&data[..64]); self.compress(&blk); data = &data[64..];
        }
        if !data.is_empty() { self.buf[..data.len()].copy_from_slice(data); self.buf_len = data.len(); }
    }
    pub fn finalize_hex(mut self) -> String {
        let bits = self.total_bits;
        self.buf[self.buf_len] = 0x80; self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] { *b = 0; }
            let blk = self.buf; self.compress(&blk); self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] { *b = 0; }
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let blk = self.buf; self.compress(&blk);
        let mut out = String::with_capacity(64);
        for word in self.state { out.push_str(&format!("{word:08x}")); }
        out
    }
}

pub fn merge_android_parts(
    input_path: &Path, output_path: &Path,
    progress_num: &Arc<AtomicU64>, progress_den: &Arc<AtomicU64>, cancel_flag: &Arc<AtomicBool>,
) -> Result<PathBuf, String> {
    let res = merge_android_parts_inner(input_path, output_path, progress_num, progress_den, cancel_flag);
    if res.is_err() { let _ = std::fs::remove_file(output_path); }
    res
}

fn merge_android_parts_inner(
    input_path: &Path, output_path: &Path,
    progress_num: &Arc<AtomicU64>, progress_den: &Arc<AtomicU64>, cancel_flag: &Arc<AtomicBool>,
) -> Result<PathBuf, String> {
    use std::collections::HashMap;
    use std::io::Read;
    let parent = input_path.parent().unwrap_or_else(|| Path::new("."));
    let mut part_specs: Vec<(PathBuf, Option<String>)> = Vec::new();
    let is_cd_bin: bool;
    let ext_lower = input_path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext_lower == "ldajoin" {
        let text = std::fs::read_to_string(input_path).map_err(|e| format!("Не удалось прочитать манифест: {e}"))?;
        let mut map = HashMap::new();
        for line in text.lines() { if let Some((k, v)) = line.split_once('=') { map.insert(k.trim().to_string(), v.trim().to_string()); } }
        let total_parts: usize = map.get("total_parts").and_then(|s| s.parse().ok())
            .ok_or_else(|| "В манифесте .ldajoin отсутствует корректное поле total_parts.".to_string())?;
        is_cd_bin = map.get("format").map(|s| s == "cd_bin").unwrap_or(false);
        let base_name = map.get("base_name").cloned().unwrap_or_else(|| "laser_art.iso".to_string());
        for i in 1..=total_parts {
            let fname = map.get(&format!("part_{i}_file")).cloned().unwrap_or_else(|| format!("{base_name}.part{i:03}"));
            let sha = map.get(&format!("part_{i}_sha256")).cloned().filter(|s| s.len() == 64);
            part_specs.push((parent.join(fname), sha));
        }
    } else {
        let fname = input_path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let prefix = fname.rfind(".part").map(|idx| &fname[..idx])
            .ok_or_else(|| "Выберите файл манифеста .ldajoin или первую часть .part001.".to_string())?;
        is_cd_bin = prefix.to_ascii_lowercase().ends_with(".bin");
        for i in 1..=999usize {
            let cand = parent.join(format!("{prefix}.part{i:03}"));
            if cand.exists() { part_specs.push((cand, None)); } else { break; }
        }
    }
    if part_specs.is_empty() { return Err("Не найдено ни одной части образа для объединения.".to_string()); }
    let mut total_bytes = 0u64;
    for (p, _) in &part_specs {
        let meta = std::fs::metadata(p).map_err(|_| format!("Отсутствует часть образа: {}. Перенесите все части в одну папку и повторите.", p.file_name().and_then(|s| s.to_str()).unwrap_or("?")))?;
        total_bytes += meta.len();
    }
    progress_den.store(total_bytes.max(1), Ordering::Relaxed);
    progress_num.store(0, Ordering::Relaxed);
    let out_file = File::create(output_path).map_err(|e| format!("Не удалось создать итоговый образ: {e}"))?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, out_file);
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let mut written_total = 0u64;
    for (idx, (part_path, expected_sha)) in part_specs.iter().enumerate() {
        let mut f = File::open(part_path).map_err(|e| format!("Ошибка открытия {}: {e}", part_path.display()))?;
        let mut hasher = Sha256::new();
        loop {
            if cancel_flag.load(Ordering::Relaxed) { return Err("Объединение отменено пользователем.".to_string()); }
            let n = f.read(&mut buf).map_err(|e| format!("Ошибка чтения части {}: {e}", idx + 1))?;
            if n == 0 { break; }
            hasher.update(&buf[..n]);
            writer.write_all(&buf[..n]).map_err(|e| format!("Ошибка записи итогового образа: {e}"))?;
            written_total += n as u64;
            progress_num.store(written_total, Ordering::Relaxed);
        }
        if let Some(exp) = expected_sha {
            let got = hasher.finalize_hex();
            if !got.eq_ignore_ascii_case(exp) {
                return Err(format!("Повреждена часть {} ({}): несовпадение SHA-256.", idx + 1, part_path.file_name().and_then(|s| s.to_str()).unwrap_or("?")));
            }
        }
    }
    writer.flush().map_err(|e| format!("Ошибка сброса буфера: {e}"))?;
    if is_cd_bin {
        let cue_path = output_path.with_extension("cue");
        let bin_name = output_path.file_name().and_then(|s| s.to_str()).unwrap_or("laser_art_cd.bin");
        let cue = format!("FILE \"{bin_name}\" BINARY\r\n  TRACK 01 AUDIO\r\n    INDEX 01 00:00:00\r\n");
        std::fs::write(&cue_path, cue).map_err(|e| format!("Не удалось создать CUE: {e}"))?;
        Ok(cue_path)
    } else {
        Ok(output_path.to_path_buf())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{build_dvd_payload_bit_offsets, SpiralGeometry};
    use crate::models::{builtin_presets, RenderSettings};
    #[test]
    fn test_ecma267_scrambler_vectors() {
        let sc = DvdScrambler::new();
        assert_eq!(&sc.keystream_for_lba(0)[..8], &[0x01, 0x00, 0x22, 0x04, 0x04, 0x88, 0x98, 0x02]);
        assert_eq!(sc.keystream_for_lba(0), sc.keystream_for_lba(15));
        assert_ne!(sc.keystream_for_lba(0), sc.keystream_for_lba(16));
    }
    #[test]
    fn test_dvd_bit_offsets() {
        let offs = build_dvd_payload_bit_offsets();
        assert_eq!(offs[0], 232);
        assert_eq!(offs[2047], 35480);
    }
    #[test]
    fn test_writesafe_tables_include_dsv_selectable_bytes() {
        assert!(DVD_WRITESAFE_DARK_L1.iter().any(|&b| b <= 87));
        assert_eq!(DVD_WRITESAFE_BRIGHT, [0x90, 0x94, 0x98, 0x9D]);
        assert_eq!(DVD_WRITESAFE_DARK_L1, [0x3B, 0x3C, 0x63, 0x64]);
        assert_eq!(DVD_WRITESAFE_DARK_L2, [0x58, 0x5D, 0xB0, 0xB7]);
    }
    #[test]
    fn test_arita_dvdrw_preset_geometry() {
        let presets = builtin_presets();
        let arita = &presets[0];
        assert_eq!(arita.id, "arita-dvdrw-ricohjpn-w11-01");
        assert_eq!(arita.total_sectors, 2_295_104);
        assert_eq!(arita.total_sectors % 16, 0);
        let s = RenderSettings::from_preset(arita);
        let g = SpiralGeometry::new(arita.media_type, &s);
        assert!((g.avg_pitch_um() - 0.7400).abs() < 0.0005);
        for frac in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
            let l = g.total_length_mm * frac;
            let (r_fast, th_fast) = g.arc_length_to_polar(l);
            let (r_exact, th_exact) = g.arc_length_to_polar_exact(l);
            assert!((r_fast - r_exact).abs() < 1e-3);
            assert!((th_fast - th_exact).abs() < 1e-2);
        }
    }
    #[test]
    fn test_fast_dvd_renderer_matches_exact_trig() {
        let presets = builtin_presets();
        let arita = &presets[0];
        let mut s = RenderSettings::from_preset(arita);
        s.dvd_dsv_mode = DvdDsvMode::WriteSafeL1;
        let geometry = SpiralGeometry::new(arita.media_type, &s);
        let scrambler = DvdScrambler::new();
        let dsv_lut = PreXoredDvdLut::new(&scrambler, s.dvd_dsv_mode);
        let chord_map = DvdChordMap::new();
        let bit_offsets = build_dvd_payload_bit_offsets();
        let grid_size = 512usize;
        let mut tone_grid = vec![0u8; grid_size * grid_size];
        for y in 0..grid_size {
            for x in 0..grid_size {
                if x >= grid_size / 2 { tone_grid[y * grid_size + x] = 255; }
            }
        }
        let tone_bits = pack_tone_bitset(&tone_grid);
        let sector_length_mm = (DVD_CHANNEL_BITS_PER_SECTOR as f64) * (s.channel_bit_length_nm * 1e-6);
        let half_grid = (grid_size as f64) * 0.5;
        let half_grid_rounded = (half_grid + 0.5) as f32;
        let inv_outer_r = half_grid / geometry.r_out;

        for lba in [100usize, 100_000usize, 1_000_000usize] {
            let mut fast_sector = [0u8; DVD_BYTES_PER_SECTOR];
            render_dvd_sector_fast(
                &mut fast_sector, lba, &geometry, sector_length_mm,
                half_grid_rounded, inv_outer_r, grid_size, Some(grid_size.trailing_zeros()),
                &tone_bits, &dsv_lut, &chord_map,
            );
            let ks = scrambler.keystream_for_lba(lba);
            let start_mm = (lba as f64) * sector_length_mm;
            let mut matches = 0usize;
            for k in 0..DVD_BYTES_PER_SECTOR {
                let len_mm = start_mm + (bit_offsets[k] as f64) * (s.channel_bit_length_nm * 1e-6);
                let (r, th) = geometry.arc_length_to_polar_exact(len_mm);
                let (sin_th, cos_th) = th.sin_cos();
                let fx = half_grid + (r * inv_outer_r) * cos_th + 0.5;
                let fy = half_grid + (r * inv_outer_r) * sin_th + 0.5;
                let px = fx as i32 as usize;
                let py = fy as i32 as usize;
                let bright = px < grid_size && py < grid_size && tone_grid[py * grid_size + px] >= 128;
                let q = if (k & 3) == 0 {
                    let idx = ((lba & 3).wrapping_add(k >> 2)) & 3;
                    if bright { DVD_WRITESAFE_BRIGHT[idx] } else { DVD_WRITESAFE_DARK_L1[idx] }
                } else if bright {
                    DVD_CLUSTERED_BYTE
                } else {
                    DVD_DISPERSED_BYTE
                };
                if fast_sector[k] == (q ^ ks[k]) { matches += 1; }
            }
            assert!(matches * 100 >= DVD_BYTES_PER_SECTOR * 99, "lba {lba}: {matches}/2048");
        }
    }
    #[test]
    fn test_circ_alignment() {
        let mut comp = CdCircPreCompensator::new();
        let mut out = [0u8; 24];
        let mut seen = vec![[0u8; 24]; 120];
        for f in 0..120 { comp.process_frame(&[(f as u8).wrapping_add(1); 24], &mut out); seen[f] = out; }
        assert_eq!(seen[0][23], 1);
        assert_eq!(seen[107][0], 1);
        assert_eq!(seen[102][1], 1);
    }
    #[test]
    fn test_sha256_and_android_part_merge() {
        let mut h = Sha256::new(); h.update(b"abc");
        assert_eq!(h.finalize_hex(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        let dir = std::env::temp_dir().join("lda_merge_test");
        let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir_all(&dir).unwrap();
        let p1 = vec![0x92u8; 4096]; let p2 = vec![0xA5u8; 2048];
        let mut h1 = Sha256::new(); h1.update(&p1); let s1 = h1.finalize_hex();
        let mut h2 = Sha256::new(); h2.update(&p2); let s2 = h2.finalize_hex();
        std::fs::write(dir.join("art.iso.part001"), &p1).unwrap();
        std::fs::write(dir.join("art.iso.part002"), &p2).unwrap();
        let m_path = dir.join("art.ldajoin");
        std::fs::write(&m_path, format!("format=dvd_iso\nbase_name=art.iso\ntotal_parts=2\npart_1_file=art.iso.part001\npart_1_sha256={s1}\npart_2_file=art.iso.part002\npart_2_sha256={s2}\n")).unwrap();
        let out_path = dir.join("merged.iso");
        let res = merge_android_parts(&m_path, &out_path, &Arc::new(AtomicU64::new(0)), &Arc::new(AtomicU64::new(1)), &Arc::new(AtomicBool::new(false))).expect("merge failed");
        assert_eq!(res, out_path);
        assert_eq!(std::fs::read(&out_path).unwrap().len(), 6144);
        let _ = std::fs::remove_dir_all(&dir);
    }
                                                                   }
