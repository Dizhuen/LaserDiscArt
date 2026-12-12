#[derive(Debug, Clone)]
pub struct CalibrationProgress {
    pub fraction: f32,
    pub stage: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationPatternMode {
    MultiZoneSpokes,
    CoarsePitchSweep,
    VerificationGrid,
}

impl CalibrationPatternMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::MultiZoneSpokes => "Этап 2B: Двухгармоническая мишень Vernier v7.0 (m=2 + m=8 + клин)",
            Self::CoarsePitchSweep => "Этап 2A: Веер поиска шага v7.0 (исправленный, 8 колец)",
            Self::VerificationGrid => "Этап 2C: Проверочная сетка 1:1 (0.5° + контраст)",
        }
    }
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
    pub phase_corr_knots: Vec<(f64, f64)>,
}

pub const DVD_CHANNEL_BITS_PER_SECTOR: usize = 38_688;
pub const DVD_BYTES_PER_SECTOR: usize = 2048;
pub const CD_BYTES_PER_SECTOR: usize = 2352;
pub const CD_SECTORS_PER_SECOND: f64 = 75.0;
pub const DVD_CLUSTERED_BYTE: u8 = 0x92;
pub const DVD_DISPERSED_BYTE: u8 = 0xA5;
pub const DVD_WRITESAFE_BRIGHT: [u8; 4] = [0x90, 0x94, 0x98, 0x9D];
pub const DVD_WRITESAFE_DARK_L1: [u8; 4] = [0x3B, 0x3C, 0x63, 0x64];
pub const DVD_WRITESAFE_DARK_L2: [u8; 4] = [0x58, 0x5D, 0xB0, 0xB7];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DvdDsvMode {
    Off,
    WriteSafeL1,
    WriteSafeL2,
}
pub const ISO9660_HEADER_SECTORS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscMediaType { DvdMinusR, DvdPlusR, CdR }
impl DiscMediaType { pub fn is_dvd(self) -> bool { !matches!(self, DiscMediaType::CdR) } }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DitheringMode {
    FloydSteinberg,
    Atkinson,
    Stucki,
    JarvisJudiceNinke,
    Sierra,
    Burkes,
    Bayer4x4,
    Bayer8x8,
    BlueNoise,
    Threshold,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewMode { RealisticSurface, BinaryMask }

#[derive(Debug, Clone, PartialEq)]
pub struct ImageEffects {
    pub auto_levels: bool,
    pub clahe_strength: f32,
    pub unsharp_amount: f32,
    pub clarity_amount: f32,
    pub dot_gain_comp: f32,
    pub s_curve_strength: f32,
    pub silhouette_outline_px: f32,
    pub silhouette_outline_light: bool,
    pub detail_outline_strength: f32,
    pub detail_outline_threshold: f32,
    pub detail_outline_only: bool,
    pub dog_ink_strength: f32,
    pub edge_glow_strength: f32,
    pub bilateral_smooth: f32,
    pub gaussian_blur: f32,
    pub median_denoise: bool,
    pub posterize_levels: u8,
    pub emboss_strength: f32,
    pub engraving_strength: f32,
    pub concentric_halftone: f32,
    pub pop_art_dots: f32,
    pub solarize_threshold: f32,
    pub ring_vignette: f32,
    pub morphology_delta: i8,
}

impl Default for ImageEffects {
    fn default() -> Self {
        Self {
            auto_levels: false, clahe_strength: 0.0, unsharp_amount: 0.0, clarity_amount: 0.0,
            dot_gain_comp: 0.0, s_curve_strength: 0.0, silhouette_outline_px: 0.0, silhouette_outline_light: true,
            detail_outline_strength: 0.0, detail_outline_threshold: 0.14, detail_outline_only: false,
            dog_ink_strength: 0.0, edge_glow_strength: 0.0, bilateral_smooth: 0.0, gaussian_blur: 0.0,
            median_denoise: false, posterize_levels: 0, emboss_strength: 0.0, engraving_strength: 0.0,
            concentric_halftone: 0.0, pop_art_dots: 0.0, solarize_threshold: 0.0, ring_vignette: 0.0, morphology_delta: 0,
        }
    }
}

impl ImageEffects {
    pub fn preset_dvd_photo_master() -> Self {
        Self {
            auto_levels: true, clahe_strength: 0.45, unsharp_amount: 0.85, clarity_amount: 0.35,
            dot_gain_comp: 0.16, s_curve_strength: 0.28, bilateral_smooth: 0.25, ..Self::default()
        }
    }
    pub fn preset_anime_outline() -> Self {
        Self {
            auto_levels: true, unsharp_amount: 0.55, bilateral_smooth: 0.55, silhouette_outline_px: 3.0,
            silhouette_outline_light: true, detail_outline_strength: 0.65, detail_outline_threshold: 0.12,
            dot_gain_comp: 0.12, ..Self::default()
        }
    }
    pub fn preset_engraving_sketch() -> Self {
        Self {
            auto_levels: true, bilateral_smooth: 0.35, dog_ink_strength: 0.85, engraving_strength: 0.45, ..Self::default()
        }
    }
}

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
            id: "arita-dvdrw-ricohjpn-w11-01",
            name: "Arita 4X DVD+RW (Ritek / RICOHJPN-W11-01)",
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
            notes: "Arita 4X DVD+RW (Ritek, MID: RICOHJPN-W11-01, фазоизменяемый слой AgInSbTe, 2 295 104 сектора, 2.4x/4x CLV). Рекомендуется многоступенчатая калибровка v5.0, экспорт 4096×4096 и запись на 4x (или 2.4x).",
        },
        DiscPreset { id: "verbatim-dvdr-azo-43533", name: "Verbatim DVD-R AZO (43533) — лучший контраст", media_type: DiscMediaType::DvdMinusR, total_sectors: 2_297_888, usable_sectors: 2_297_888, inner_radius_mm: 23.9914606277, outer_radius_mm: 57.9648936579, channel_bit_length_nm: 133.33, linear_velocity_mm_s: 0.0, pitch_linear: -3.9256854319227684e-5, pitch_quadratic: 6.964795915429915e-5, pitch_cubic: -4.670918950137523e-5, notes: "Откалиброванный профиль для тёмно-фиолетового красителя AZO. Скорость ImgBurn: 4x." },
        DiscPreset { id: "standard-dvdr-12cm", name: "Стандартный DVD-R 12 см (ECMA-359, 4.7 ГБ)", media_type: DiscMediaType::DvdMinusR, total_sectors: 2_298_496, usable_sectors: 2_297_888, inner_radius_mm: 24.0, outer_radius_mm: 58.0, channel_bit_length_nm: 133.33, linear_velocity_mm_s: 0.0, pitch_linear: 0.0, pitch_quadratic: 0.0, pitch_cubic: 0.0, notes: "Номинальная геометрия ECMA-359. Рекомендуется Студия калибровки v5.0." },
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
    pub calibration_pattern: CalibrationPatternMode,
    pub pitch_sweep_span_pct: f64,
    pub effects: ImageEffects,
    pub export_resolution: usize,
    pub inner_radius_mm: f64, pub outer_radius_mm: f64, pub total_sectors: usize, pub usable_sectors: usize,
    pub channel_bit_length_nm: f64, pub linear_velocity_mm_s: f64,
    pub pitch_linear: f64, pub pitch_quadratic: f64, pub pitch_cubic: f64,
    pub phase_corr_knots: Vec<(f64, f64)>,
    pub coverage_percent: f32, pub dvd_dsv_mode: DvdDsvMode, pub include_iso9660: bool,
    pub volume_label: String, pub use_circ_precomp: bool,
}

impl RenderSettings {
    pub fn from_preset(p: &DiscPreset) -> Self {
        Self {
            brightness: 0.0, contrast: 10.0, gamma: 1.0, invert: false,
            dithering: DitheringMode::Atkinson, cd_four_level: false, calibration_mode: false,
            calibration_pattern: CalibrationPatternMode::MultiZoneSpokes,
            pitch_sweep_span_pct: 0.16,
            effects: ImageEffects::preset_dvd_photo_master(),
            export_resolution: 4096,
            inner_radius_mm: p.inner_radius_mm, outer_radius_mm: p.outer_radius_mm,
            total_sectors: p.total_sectors, usable_sectors: p.usable_sectors,
            channel_bit_length_nm: p.channel_bit_length_nm, linear_velocity_mm_s: p.linear_velocity_mm_s,
            pitch_linear: p.pitch_linear, pitch_quadratic: p.pitch_quadratic, pitch_cubic: p.pitch_cubic,
            phase_corr_knots: Vec::new(),
            coverage_percent: 100.0, dvd_dsv_mode: DvdDsvMode::WriteSafeL1, include_iso9660: true,
            volume_label: "ARITA_DISC_ART".to_string(), use_circ_precomp: true,
        }
    }
    pub fn apply_preset(&mut self, p: &DiscPreset) {
        self.inner_radius_mm = p.inner_radius_mm; self.outer_radius_mm = p.outer_radius_mm;
        self.total_sectors = p.total_sectors; self.usable_sectors = p.usable_sectors;
        self.channel_bit_length_nm = p.channel_bit_length_nm; self.linear_velocity_mm_s = p.linear_velocity_mm_s;
        self.pitch_linear = p.pitch_linear; self.pitch_quadratic = p.pitch_quadratic; self.pitch_cubic = p.pitch_cubic;
        self.phase_corr_knots.clear();
    }
}
