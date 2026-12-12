#[derive(Debug, Clone)]
pub struct CalibrationProgress {
    pub fraction: f32,
    pub stage: String,
}

#[derive(Debug, Clone)]
pub struct CalibrationResult {
    pub drive_model: String,
    pub rpm: f64,
    pub steps_used: usize,
    pub total_sectors: usize,
    pub inner_radius_mm: f64,
    pub outer_radius_mm: f64,
    pub pitch_um: f64,
    pub pitch_linear: f64,
    pub pitch_quadratic: f64,
    pub pitch_cubic: f64,
    pub residual_rms_deg: f64,
}

pub const DVD_CHANNEL_BITS_PER_SECTOR: usize = 38_688;
pub const DVD_BYTES_PER_SECTOR: usize = 2048;
pub const CD_BYTES_PER_SECTOR: usize = 2352;
pub const CD_SECTORS_PER_SECOND: f64 = 75.0;
pub const DVD_CLUSTERED_BYTE: u8 = 0x92;
pub const DVD_DISPERSED_BYTE: u8 = 0xA5;
// EFMPlus DSV-selectable control bytes (must be <= 87 = 0x57 per ECMA-267 Annex G!)
pub const DVD_DSV_CLUSTERED_BYTE: u8 = 0x24; // 36 <= 87, alternates DSV while preserving clustered optical density
pub const DVD_DSV_DISPERSED_BYTE: u8 = 0x55; // 85 <= 87, alternates DSV while preserving dispersed optical density
pub const ISO9660_HEADER_SECTORS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscMediaType { DvdMinusR, DvdPlusR, CdR }
impl DiscMediaType { pub fn is_dvd(self) -> bool { !matches!(self, DiscMediaType::CdR) } }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DitheringMode { FloydSteinberg, Atkinson, Bayer4x4, Threshold }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewMode { RealisticSurface, BinaryMask }

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct DiscPreset {
    pub id: &'static str, pub name: &'static str, pub media_type: DiscMediaType,
    pub total_sectors: usize, pub usable_sectors: usize, pub inner_radius_mm: f64, pub outer_radius_mm: f64,
    pub channel_bit_length_nm: f64, pub linear_velocity_mm_s: f64,
    pub pitch_linear: f64, pub pitch_quadratic: f64, pub pitch_cubic: f64, pub notes: &'static str,
}

pub fn builtin_presets() -> Vec<DiscPreset> {
    vec![
        DiscPreset {
            id: "akita-dvdrw-ricohjpn-w11-01",
            name: "Akita (DVD+RW, RICOHJPN-W11-01)",
            media_type: DiscMediaType::DvdPlusR,
            total_sectors: 2_295_104,
            usable_sectors: 2_295_104,
            inner_radius_mm: 24.0,
            outer_radius_mm: 58.005291,
            channel_bit_length_nm: 133.33,
            linear_velocity_mm_s: 0.0,
            pitch_linear: 0.0,
            pitch_quadratic: 0.0,
            pitch_cubic: 0.0,
            notes: "Ваш диск Akita DVD+RW (RICOHJPN-W11-01, 2 295 104 сектора). Перед прожигом фото выполните «Автокалибровку диска в приводе» — это устранит спиральное смазывание в круги.",
        },
        DiscPreset { id: "verbatim-dvdr-azo-43533", name: "Verbatim DVD-R AZO (43533) — лучший контраст", media_type: DiscMediaType::DvdMinusR, total_sectors: 2_297_888, usable_sectors: 2_297_888, inner_radius_mm: 23.9914606277, outer_radius_mm: 57.9648936579, channel_bit_length_nm: 133.33, linear_velocity_mm_s: 0.0, pitch_linear: -3.9256854319227684e-5, pitch_quadratic: 6.964795915429915e-5, pitch_cubic: -4.670918950137523e-5, notes: "Откалиброванный профиль для тёмно-фиолетового красителя AZO. Скорость ImgBurn: 4x." },
        DiscPreset { id: "standard-dvdr-12cm", name: "Стандартный DVD-R 12 см (ECMA-359, 4.7 ГБ)", media_type: DiscMediaType::DvdMinusR, total_sectors: 2_298_496, usable_sectors: 2_297_888, inner_radius_mm: 24.0, outer_radius_mm: 58.0, channel_bit_length_nm: 133.33, linear_velocity_mm_s: 0.0, pitch_linear: 0.0, pitch_quadratic: 0.0, pitch_cubic: 0.0, notes: "Номинальная геометрия ECMA-359. Рекомендуется автокалибровка." },
        DiscPreset { id: "standard-dvdplusr-12cm", name: "Стандартный DVD+R 12 см (ECMA-349, 4.7 ГБ)", media_type: DiscMediaType::DvdPlusR, total_sectors: 2_295_104, usable_sectors: 2_295_104, inner_radius_mm: 24.0, outer_radius_mm: 57.95, channel_bit_length_nm: 133.33, linear_velocity_mm_s: 0.0, pitch_linear: 0.0, pitch_quadratic: 0.0, pitch_cubic: 0.0, notes: "Точный лимит секторов DVD+R (2 295 104, кратно 16)." },
        DiscPreset { id: "ritek-dvdr-eseries", name: "Ritek DVD-R E-Series (RITEKF1)", media_type: DiscMediaType::DvdMinusR, total_sectors: 2_298_496, usable_sectors: 2_297_888, inner_radius_mm: 23.98, outer_radius_mm: 57.92, channel_bit_length_nm: 133.33, linear_velocity_mm_s: 0.0, pitch_linear: 0.0, pitch_quadratic: 0.0, pitch_cubic: 0.0, notes: "Носители Ritek F1; оптимальная скорость — 4x." },
        DiscPreset { id: "verbatim-cdr-azo-80", name: "Verbatim CD-R 80 мин AZO (700 МБ, Audio DAO)", media_type: DiscMediaType::CdR, total_sectors: 359_849, usable_sectors: 359_849, inner_radius_mm: 24.8, outer_radius_mm: 57.8, channel_bit_length_nm: 0.0, linear_velocity_mm_s: 1200.0, pitch_linear: 0.0, pitch_quadratic: 0.0, pitch_cubic: 0.0, notes: "Экспорт BIN+CUE (Red Book CD-DA) с прекомпенсацией CIRC." },
        DiscPreset { id: "standard-cdr-80", name: "Стандартный CD-R 80 мин (700 МБ, Audio DAO)", media_type: DiscMediaType::CdR, total_sectors: 359_849, usable_sectors: 359_849, inner_radius_mm: 24.8, outer_radius_mm: 58.0, channel_bit_length_nm: 0.0, linear_velocity_mm_s: 1200.0, pitch_linear: 0.0, pitch_quadratic: 0.0, pitch_cubic: 0.0, notes: "Скорость в ImgBurn: 8x или 10x, режим DAO/SAO." },
    ]
}

#[derive(Debug, Clone)]
pub struct RenderSettings {
    pub brightness: f32, pub contrast: f32, pub gamma: f32, pub invert: bool,
    pub dithering: DitheringMode, pub cd_four_level: bool, pub calibration_mode: bool,
    pub inner_radius_mm: f64, pub outer_radius_mm: f64, pub total_sectors: usize, pub usable_sectors: usize,
    pub channel_bit_length_nm: f64, pub linear_velocity_mm_s: f64,
    pub pitch_linear: f64, pub pitch_quadratic: f64, pub pitch_cubic: f64,
    pub coverage_percent: f32, pub use_dsv_bridge: bool, pub include_iso9660: bool,
    pub volume_label: String, pub use_circ_precomp: bool,
}

impl RenderSettings {
    pub fn from_preset(p: &DiscPreset) -> Self {
        Self {
            brightness: 0.0, contrast: 10.0, gamma: 1.0, invert: false,
            dithering: DitheringMode::FloydSteinberg, cd_four_level: false, calibration_mode: false,
            inner_radius_mm: p.inner_radius_mm, outer_radius_mm: p.outer_radius_mm,
            total_sectors: p.total_sectors, usable_sectors: p.usable_sectors,
            channel_bit_length_nm: p.channel_bit_length_nm, linear_velocity_mm_s: p.linear_velocity_mm_s,
            pitch_linear: p.pitch_linear, pitch_quadratic: p.pitch_quadratic, pitch_cubic: p.pitch_cubic,
            coverage_percent: 100.0, use_dsv_bridge: true, include_iso9660: true,
            volume_label: "AKITA_DISC_ART".to_string(), use_circ_precomp: true,
        }
    }
    pub fn apply_preset(&mut self, p: &DiscPreset) {
        self.inner_radius_mm = p.inner_radius_mm; self.outer_radius_mm = p.outer_radius_mm;
        self.total_sectors = p.total_sectors; self.usable_sectors = p.usable_sectors;
        self.channel_bit_length_nm = p.channel_bit_length_nm; self.linear_velocity_mm_s = p.linear_velocity_mm_s;
        self.pitch_linear = p.pitch_linear; self.pitch_quadratic = p.pitch_quadratic; self.pitch_cubic = p.pitch_cubic;
    }
}
