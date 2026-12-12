use crate::calibration::{
    detect_optical_drives, load_saved_calibration, run_auto_calibration, save_calibration_file,
};
use crate::calibration_studio::CalibrationStudioState;
use crate::encoding::{generate_cd_bin_cue, generate_dvd_iso, launch_imgburn, merge_android_parts};
use crate::geometry::SpiralGeometry;
use crate::imaging::{build_fast_gray_grid, build_tone_grid, DiscMaskLut, ImageLayer, SourcePhoto};
use crate::models::{
    builtin_presets, CalibrationProgress, CalibrationResult, DiscPreset, DitheringMode, DvdDsvMode,
    ImageEffects, PreviewMode, RenderSettings,
};
use eframe::egui;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const FAST_PREVIEW_SIZE: usize = 320;
const HQ_PREVIEW_SIZE: usize = 540;
#[allow(dead_code)]
const EXPORT_SIZE: usize = 4096;
const HQ_DEBOUNCE_MS: u64 = 280;

struct ExportJob {
    progress_num: Arc<AtomicU64>,
    progress_den: Arc<AtomicU64>,
    cancel_flag: Arc<AtomicBool>,
    result: Arc<Mutex<Option<Result<PathBuf, String>>>>,
}

struct CalibrationJob {
    progress: Arc<Mutex<CalibrationProgress>>,
    cancel_flag: Arc<AtomicBool>,
    result: Arc<Mutex<Option<Result<CalibrationResult, String>>>>,
}

pub struct LaserDiscApp {
    presets: Vec<DiscPreset>,
    selected_preset: usize,
    settings: RenderSettings,
    preview_mode: PreviewMode,

    layers: Vec<ImageLayer>,
    selected_layer: Option<usize>,
    next_layer_id: u64,

    preview_texture: Option<egui::TextureHandle>,
    fast_lut: Option<DiscMaskLut>,
    hq_lut: Option<DiscMaskLut>,
    fast_dirty: bool,
    hq_pending: bool,
    is_hq_shown: bool,
    last_edit_time: Instant,

    optical_drives: Vec<String>,
    selected_drive: usize,
    calibration_job: Option<CalibrationJob>,
    last_cal_summary: Option<String>,
    cal_studio: CalibrationStudioState,

    status_text: String,
    last_generated_path: Option<PathBuf>,
    export_job: Option<ExportJob>,
}

impl LaserDiscApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        configure_windows_cyrillic_font(&cc.egui_ctx);
        let presets = builtin_presets();
        let mut settings = RenderSettings::from_preset(&presets[0]);
        let optical_drives = detect_optical_drives();

        let mut last_cal_summary = None;
        let mut status_text = "Готово. Добавьте фото или запустите автокалибровку диска в приводе.".to_string();
        if let Some(saved) = load_saved_calibration() {
            settings.inner_radius_mm = saved.inner_radius_mm;
            settings.outer_radius_mm = saved.outer_radius_mm;
            if saved.total_sectors >= 200_000 {
                settings.total_sectors = saved.total_sectors;
                settings.usable_sectors = saved.total_sectors;
            }
            settings.channel_bit_length_nm = 133.33;
            settings.pitch_linear = saved.pitch_linear;
            settings.pitch_quadratic = saved.pitch_quadratic;
            settings.pitch_cubic = saved.pitch_cubic;
            settings.phase_corr_knots = saved.phase_corr_knots.clone();
            let summary = format!(
                "Загружена калибровка: r_in={:.5} мм, r_out={:.5} мм, шаг={:.5} мкм (RMS {:.2}°)",
                saved.inner_radius_mm, saved.outer_radius_mm, saved.pitch_um, saved.residual_rms_deg
            );
            status_text = summary.clone();
            last_cal_summary = Some(summary);
        }

        Self {
            presets,
            selected_preset: 0,
            settings,
            preview_mode: PreviewMode::RealisticSurface,
            layers: Vec::new(),
            selected_layer: None,
            next_layer_id: 1,
            preview_texture: None,
            fast_lut: None,
            hq_lut: None,
            fast_dirty: true,
            hq_pending: true,
            is_hq_shown: false,
            last_edit_time: Instant::now() - Duration::from_secs(1),
            optical_drives,
            selected_drive: 0,
            calibration_job: None,
            last_cal_summary,
            cal_studio: CalibrationStudioState::default(),
            status_text,
            last_generated_path: None,
            export_job: None,
        }
    }

    fn current_preset(&self) -> &DiscPreset {
        &self.presets[self.selected_preset]
    }

    fn mark_dirty(&mut self) {
        self.fast_dirty = true;
        self.hq_pending = true;
        self.last_edit_time = Instant::now();
    }

    fn add_photos(&mut self, paths: Vec<PathBuf>) {
        let mut added = 0usize;
        let mut last_err = None;
        for path in paths {
            match image::open(&path) {
                Ok(img) => {
                    let rgba_img = img.to_rgba8();
                    let (w, h) = rgba_img.dimensions();
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("photo").to_string();
                    let id = self.next_layer_id;
                    self.next_layer_id += 1;
                    self.layers.push(ImageLayer {
                        id,
                        name,
                        photo: Arc::new(SourcePhoto { width: w as usize, height: h as usize, rgba: rgba_img.into_raw() }),
                        visible: true,
                        scale: 1.0,
                        offset_x: 0.0,
                        offset_y: 0.0,
                        rotation_deg: 0.0,
                        mirror_horizontal: false,
                        opacity: 1.0,
                    });
                    self.selected_layer = Some(self.layers.len() - 1);
                    added += 1;
                }
                Err(e) => last_err = Some(format!("Ошибка открытия {}: {e}", path.display())),
            }
        }
        if added > 0 {
            self.settings.calibration_mode = false;
            self.mark_dirty();
            self.status_text = format!("Добавлено изображений: {added}. Всего слоёв на диске: {}.", self.layers.len());
        } else if let Some(err) = last_err {
            self.status_text = err;
        }
    }

    fn ensure_lut<'a>(slot: &'a mut Option<DiscMaskLut>, size: usize, media: crate::models::DiscMediaType, s: &RenderSettings) -> &'a DiscMaskLut {
        let rebuild = match slot {
            Some(l) => !l.matches(size, media, s),
            None => true,
        };
        if rebuild {
            *slot = Some(DiscMaskLut::build(size, media, s));
        }
        slot.as_ref().unwrap()
    }

    fn rebuild_preview(&mut self, ctx: &egui::Context, high_quality: bool) {
        let media = self.current_preset().media_type;
        let size = if high_quality { HQ_PREVIEW_SIZE } else { FAST_PREVIEW_SIZE };
        let grid = if high_quality {
            build_tone_grid(&self.layers, size, media, &self.settings)
        } else {
            build_fast_gray_grid(&self.layers, size, &self.settings)
        };
        let lut = if high_quality {
            Self::ensure_lut(&mut self.hq_lut, size, media, &self.settings)
        } else {
            Self::ensure_lut(&mut self.fast_lut, size, media, &self.settings)
        };
        let rgba = lut.render_rgba(&grid, self.preview_mode);
        let color_img = egui::ColorImage::from_rgba_unmultiplied([size, size], &rgba);
        self.preview_texture = Some(ctx.load_texture("disc_preview", color_img, egui::TextureOptions::LINEAR));
        self.fast_dirty = false;
        self.is_hq_shown = high_quality;
        if high_quality {
            self.hq_pending = false;
        }
    }

    fn start_auto_calibration(&mut self) {
        if self.optical_drives.is_empty() {
            self.optical_drives = detect_optical_drives();
        }
        let Some(drive) = self.optical_drives.get(self.selected_drive).cloned() else {
            self.status_text = "Оптический привод не найден. Подключите привод и нажмите «Обновить».".to_string();
            return;
        };
        let progress = Arc::new(Mutex::new(CalibrationProgress {
            fraction: 0.0,
            stage: format!("Подключение к приводу {drive}..."),
        }));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let result = Arc::new(Mutex::new(None));
        let (p_arc, c_arc, r_arc) = (Arc::clone(&progress), Arc::clone(&cancel_flag), Arc::clone(&result));
        let fallback_sectors = self.settings.total_sectors;

        self.status_text = format!("⚡ Авто-калибровка приводом (22-ступенчатая SCSI-лестница) {drive}...");
        self.calibration_job = Some(CalibrationJob { progress, cancel_flag, result });

        thread::spawn(move || {
            let outcome = run_auto_calibration(&drive, fallback_sectors, &p_arc, &c_arc);
            if let Ok(mut guard) = r_arc.lock() {
                *guard = Some(outcome);
            }
        });
    }
    fn start_merge_android_parts(&mut self) {
        let Some(in_path) = rfd::FileDialog::new()
            .set_title("Выберите манифест .ldajoin или первую часть .part001")
            .add_filter("Манифест или части LaserDiscArt", &["ldajoin", "part001"])
            .pick_file()
        else { return; };
        let fname_lower = in_path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        let is_cd = fname_lower.contains(".bin.");
        let default_out = if is_cd { "laser_art_cd.bin" } else { "laser_art_dvd.iso" };
        let Some(out_path) = rfd::FileDialog::new()
            .set_title(if is_cd { "Сохранить итоговый образ CD (.bin)" } else { "Сохранить итоговый образ DVD (.iso)" })
            .set_file_name(default_out)
            .add_filter(if is_cd { "Образ CD BIN" } else { "Образ DVD ISO" }, if is_cd { &["bin"] } else { &["iso"] })
            .save_file()
        else { return; };

        let progress_num = Arc::new(AtomicU64::new(0));
        let progress_den = Arc::new(AtomicU64::new(1));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let result = Arc::new(Mutex::new(None));
        let (p_num, p_den, c_flag, res_arc) = (Arc::clone(&progress_num), Arc::clone(&progress_den), Arc::clone(&cancel_flag), Arc::clone(&result));
        self.status_text = "Объединение частей образа с Android (проверка SHA-256)...".to_string();
        self.export_job = Some(ExportJob { progress_num, progress_den, cancel_flag, result });

        thread::spawn(move || {
            let outcome = merge_android_parts(&in_path, &out_path, &p_num, &p_den, &c_flag);
            if let Ok(mut guard) = res_arc.lock() {
                *guard = Some(outcome);
            }
        });
    }


    fn start_export(&mut self) {
        if self.layers.is_empty() && !self.settings.calibration_mode {
            self.status_text = "Сначала добавьте хотя бы одно изображение или включите режим калибровочного диска.".to_string();
            return;
        }
        let media = self.current_preset().media_type;
        let is_dvd = media.is_dvd();
        let default_name = match (self.settings.calibration_mode, is_dvd) {
            (true, true) => "calibration_dvd.iso",
            (true, false) => "calibration_cd.cue",
            (false, true) => "laser_art_dvd.iso",
            (false, false) => "laser_art_cd.cue",
        };
        let Some(out_path) = rfd::FileDialog::new()
            .set_title(if is_dvd { "Сохранить образ DVD (.iso)" } else { "Сохранить образ CD Audio (.cue + .bin)" })
            .set_file_name(default_name)
            .add_filter(if is_dvd { "Образ DVD ISO" } else { "Образ CD CUE Sheet" }, if is_dvd { &["iso"] } else { &["cue"] })
            .save_file()
        else { return; };

        let progress_num = Arc::new(AtomicU64::new(0));
        let progress_den = Arc::new(AtomicU64::new(1));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let result = Arc::new(Mutex::new(None));
        let (p_num, p_den, c_flag, res_arc) = (Arc::clone(&progress_num), Arc::clone(&progress_den), Arc::clone(&cancel_flag), Arc::clone(&result));
        let layers_clone = self.layers.clone();
        let settings_clone = self.settings.clone();
        let path_clone = out_path.clone();
        let exp_sz = self.settings.export_resolution.clamp(1024, 4096);

        self.status_text = format!("Композиция слоёв {exp_sz}×{exp_sz} и многопоточная генерация образа (Rayon)...");
        self.export_job = Some(ExportJob { progress_num, progress_den, cancel_flag, result });

        thread::spawn(move || {
            let exp_sz = settings_clone.export_resolution.clamp(1024, 4096);
            let tone = build_tone_grid(&layers_clone, exp_sz, media, &settings_clone);
            let outcome = if is_dvd {
                generate_dvd_iso(&path_clone, &tone, exp_sz, media, &settings_clone, &p_num, &p_den, &c_flag)
            } else {
                generate_cd_bin_cue(&path_clone, &tone, exp_sz, &settings_clone, &p_num, &p_den, &c_flag)
            };
            if let Ok(mut guard) = res_arc.lock() {
                *guard = Some(outcome.map(|()| path_clone));
            }
        });
    }
}

impl eframe::App for LaserDiscApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
        if !dropped.is_empty() {
            self.add_photos(dropped);
        }

        let mut finished_export = None;
        if let Some(ref job) = self.export_job {
            ctx.request_repaint();
            if let Ok(mut guard) = job.result.lock() { finished_export = guard.take(); }
        }
        if let Some(res) = finished_export {
            self.export_job = None;
            match res {
                Ok(path) => { self.status_text = format!("Готово! Образ сохранён: {}", path.display()); self.last_generated_path = Some(path); }
                Err(err) => self.status_text = err,
            }
        }

        let mut finished_cal = None;
        let mut cal_stage_live = None;
        if let Some(ref job) = self.calibration_job {
            ctx.request_repaint();
            if let Ok(p) = job.progress.lock() { cal_stage_live = Some(p.stage.clone()); }
            if let Ok(mut guard) = job.result.lock() { finished_cal = guard.take(); }
        }
        if let Some(stage) = cal_stage_live {
            self.status_text = stage;
        }
        if let Some(res) = finished_cal {
            self.calibration_job = None;
            match res {
                Ok(cal) => {
                    self.settings.inner_radius_mm = cal.inner_radius_mm;
                    self.settings.outer_radius_mm = cal.outer_radius_mm;
                    if cal.total_sectors >= 200_000 {
                        self.settings.total_sectors = cal.total_sectors;
                        self.settings.usable_sectors = cal.total_sectors;
                    }
                    self.settings.channel_bit_length_nm = 133.33;
                    self.settings.pitch_linear = cal.pitch_linear;
                    self.settings.pitch_quadratic = cal.pitch_quadratic;
                    self.settings.pitch_cubic = cal.pitch_cubic;
                    self.settings.phase_corr_knots = cal.phase_corr_knots.clone();
                    let _ = save_calibration_file(&cal);
                    let summary = format!(
                        "Калибровка применена ({}, {:.0} об/мин, {} точек): r_in={:.5} мм, r_out={:.5} мм, шаг={:.5} мкм, RMS={:.2}°",
                        cal.drive_model, cal.rpm, cal.steps_used, cal.inner_radius_mm, cal.outer_radius_mm, cal.pitch_um, cal.residual_rms_deg
                    );
                    self.last_cal_summary = Some(summary.clone());
                    self.status_text = summary;
                    self.mark_dirty();
                }
                Err(err) => {
                    self.status_text = err;
                }
            }
        }

        let pointer_down = ctx.input(|i| i.pointer.any_down());
        if self.fast_dirty {
            self.rebuild_preview(ctx, false);
        }
        if self.hq_pending {
            if !pointer_down && self.last_edit_time.elapsed() >= Duration::from_millis(HQ_DEBOUNCE_MS) {
                self.rebuild_preview(ctx, true);
            } else {
                ctx.request_repaint_after(Duration::from_millis(50));
            }
        }

        let is_busy = self.export_job.is_some() || self.calibration_job.is_some();
        let media = self.current_preset().media_type;
        let is_dvd = media.is_dvd();

        egui::TopBottomPanel::top("header").show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.heading("LaserDiscArt v10.0 (Rust) — Лазерный прожиг фото на CD/DVD");
                    let mode_tag = if self.is_hq_shown { "Полный предпросмотр (с дизерингом)" } else { "Быстрый предпросмотр (без дизеринга)" };
                    ui.label(egui::RichText::new(format!("PLDS DVD+-RW DU-8A5LH • Калибровка v10.0 (SCSI-лестница + 1-клик фото) • Ultra-HD 4096px • {mode_tag}")).small().weak());
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let lbl = if self.preview_mode == PreviewMode::RealisticSurface { "Вид: Поверхность диска" } else { "Вид: Ч/Б маска лазера" };
                    if ui.button(lbl).clicked() {
                        self.preview_mode = if self.preview_mode == PreviewMode::RealisticSurface { PreviewMode::BinaryMask } else { PreviewMode::RealisticSurface };
                        self.mark_dirty();
                    }
                    if ui.add_enabled(!is_busy, egui::Button::new("+ Добавить фото...")).clicked() {
                        if let Some(paths) = rfd::FileDialog::new()
                            .set_title("Выберите одно или несколько изображений")
                            .add_filter("Изображения", &["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"])
                            .pick_files()
                        {
                            self.add_photos(paths);
                        }
                    }
                });
            });
            ui.add_space(4.0);
        });

        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(&self.status_text);
                if let Some(ref job) = self.export_job {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Отмена").clicked() { job.cancel_flag.store(true, Ordering::Relaxed); }
                        let num = job.progress_num.load(Ordering::Relaxed) as f32;
                        let den = job.progress_den.load(Ordering::Relaxed).max(1) as f32;
                        ui.add(egui::ProgressBar::new((num / den).clamp(0.0, 1.0)).desired_width(240.0).show_percentage());
                    });
                } else if let Some(ref job) = self.calibration_job {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Отмена").clicked() { job.cancel_flag.store(true, Ordering::Relaxed); }
                        let frac = job.progress.lock().map(|p| p.fraction).unwrap_or(0.0);
                        ui.add(egui::ProgressBar::new(frac.clamp(0.0, 1.0)).desired_width(240.0).show_percentage());
                    });
                }
            });
            ui.add_space(4.0);
        });

        egui::SidePanel::left("left_panel").exact_width(340.0).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add_space(4.0);
                ui.strong("1. Носитель и пресет диска");
                let prev = self.selected_preset;
                egui::ComboBox::from_id_salt("preset_combo").width(315.0).selected_text(self.presets[self.selected_preset].name).show_ui(ui, |ui| {
                    for (idx, p) in self.presets.iter().enumerate() { ui.selectable_value(&mut self.selected_preset, idx, p.name); }
                });
                if self.selected_preset != prev {
                    let p = self.presets[self.selected_preset].clone();
                    self.settings.apply_preset(&p);
                    self.mark_dirty();
                }
                ui.label(egui::RichText::new(self.current_preset().notes).small().weak());

                ui.add_space(8.0);
                ui.strong("2. Автокалибровка по приводу (без фото)");
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.label(egui::RichText::new("Вставьте уже записанный диск (любые данные, даже неудачный прожиг) в привод и нажмите кнопку. Универсальный зональный алгоритм работает на любых приводах (CAV, P-CAV, Z-CLV и CLV).").small().weak());
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label("Привод:");
                        if self.optical_drives.is_empty() {
                            ui.label("не найден");
                        } else {
                            let cur = self.optical_drives.get(self.selected_drive).cloned().unwrap_or_default();
                            egui::ComboBox::from_id_salt("drive_combo").width(90.0).selected_text(cur).show_ui(ui, |ui| {
                                for (i, d) in self.optical_drives.iter().enumerate() {
                                    ui.selectable_value(&mut self.selected_drive, i, d);
                                }
                            });
                        }
                        if ui.add_enabled(!is_busy, egui::Button::new("Обновить")).clicked() {
                            self.optical_drives = detect_optical_drives();
                            self.selected_drive = 0;
                        }
                    });
                    ui.add_space(4.0);
                    if ui.add_enabled(!is_busy && is_dvd, egui::Button::new(egui::RichText::new("⚡ Авто-калибровка приводом (22-ступенчатая SCSI-лестница)").strong()).min_size(egui::vec2(300.0, 30.0))).clicked() {
                        self.start_auto_calibration();
                    }
                    ui.add_space(4.0);
                    if ui.add_enabled(!is_busy, egui::Button::new(egui::RichText::new("📷 Студия калибровки v10.0 (1-клик по фото + мишени)").strong().color(egui::Color32::from_rgb(120, 225, 255))).min_size(egui::vec2(300.0, 32.0))).clicked() {
                        self.cal_studio.open = true;
                    }
                    if let Some(ref summary) = self.last_cal_summary {
                        ui.add_space(3.0);
                        ui.label(egui::RichText::new(summary).small().color(egui::Color32::from_rgb(130, 225, 160)));
                    }
                });

                ui.add_space(6.0);
                let geo = SpiralGeometry::new(media, &self.settings);
                let size_mb = (self.settings.usable_sectors as f64) * (self.settings.coverage_percent as f64 / 100.0) * (if is_dvd { 2048.0 } else { 2352.0 }) / 1_048_576.0;
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.label(format!("Формат: {}", if is_dvd { "ISO (2048 Б/сектор)" } else { "BIN+CUE Audio DAO" }));
                    ui.label(format!("Средний шаг: {:.5} мкм", geo.avg_pitch_um()));
                    ui.label(format!("Витков: ~{:.0} • Длина: {:.2} км", geo.estimated_turns(), geo.total_length_mm / 1e6));
                    ui.label(format!("Размер образа: ~{:.0} МБ", size_mb));
                });

                ui.add_space(8.0);
                ui.strong("3. Геометрия спирали и проверочный узор");
                if ui.checkbox(&mut self.settings.calibration_mode, "Режим калибровочной мишени v10.0").changed() { self.mark_dirty(); }
                let mut changed = false;
                egui::Grid::new("geo_grid").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                    ui.label("Внутр. радиус (мм):");
                    changed |= ui.add(egui::DragValue::new(&mut self.settings.inner_radius_mm).speed(0.002).range(15.0..=45.0).max_decimals(6)).changed();
                    ui.end_row();
                    ui.label("Внеш. радиус (мм):");
                    changed |= ui.add(egui::DragValue::new(&mut self.settings.outer_radius_mm).speed(0.002).range(35.0..=59.5).max_decimals(6)).changed();
                    ui.end_row();
                    ui.label("Всего секторов:");
                    if ui.add(egui::DragValue::new(&mut self.settings.total_sectors).speed(1000).range(1000..=3_000_000)).changed() {
                        self.settings.usable_sectors = self.settings.total_sectors;
                        changed = true;
                    }
                    ui.end_row();
                    if is_dvd {
                        ui.label("Длина бита (нм):");
                        changed |= ui.add(egui::DragValue::new(&mut self.settings.channel_bit_length_nm).speed(0.01).range(120.0..=150.0).max_decimals(4)).changed();
                    } else {
                        ui.label("Скорость CLV (мм/с):");
                        changed |= ui.add(egui::DragValue::new(&mut self.settings.linear_velocity_mm_s).speed(1.0).range(1000.0..=1500.0).max_decimals(2)).changed();
                    }
                    ui.end_row();
                });
                ui.label(egui::RichText::new("Кубический дрейф шага (p1, p2, p3):").small().weak());
                ui.horizontal(|ui| {
                    changed |= ui.add(egui::DragValue::new(&mut self.settings.pitch_linear).speed(1e-6).max_decimals(7)).changed();
                    changed |= ui.add(egui::DragValue::new(&mut self.settings.pitch_quadratic).speed(1e-6).max_decimals(7)).changed();
                    changed |= ui.add(egui::DragValue::new(&mut self.settings.pitch_cubic).speed(1e-6).max_decimals(7)).changed();
                });
                if changed { self.mark_dirty(); }
                ui.add_space(6.0);
                ui.label(egui::RichText::new("Примечание: для доступа к приводу (SCSI FUA) запускайте программу от имени администратора. Результат сохраняется автоматически.").small().weak());
            });
        });

        egui::SidePanel::right("right_panel").exact_width(350.0).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.strong(format!("4. Слои изображений ({})", self.layers.len()));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if !self.layers.is_empty() && ui.small_button("Очистить").clicked() {
                            self.layers.clear();
                            self.selected_layer = None;
                            self.mark_dirty();
                        }
                    });
                });

                let mut changed = false;
                let mut move_up: Option<usize> = None;
                let mut move_down: Option<usize> = None;
                let mut remove_idx: Option<usize> = None;

                egui::Frame::group(ui.style()).show(ui, |ui| {
                    if self.layers.is_empty() {
                        ui.label(egui::RichText::new("Нет слоёв. Нажмите «+ Добавить фото...» или перетащите сразу несколько файлов.").small().weak());
                    } else {
                        egui::ScrollArea::vertical().id_salt("layers_scroll").max_height(130.0).show(ui, |ui| {
                            for idx in (0..self.layers.len()).rev() {
                                let is_sel = self.selected_layer == Some(idx);
                                ui.horizontal(|ui| {
                                    changed |= ui.checkbox(&mut self.layers[idx].visible, "").changed();
                                    let short_name = if self.layers[idx].name.chars().count() > 20 {
                                        format!("{}…", self.layers[idx].name.chars().take(19).collect::<String>())
                                    } else {
                                        self.layers[idx].name.clone()
                                    };
                                    if ui.selectable_label(is_sel, short_name).clicked() {
                                        self.selected_layer = Some(idx);
                                    }
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if ui.small_button("✕").clicked() { remove_idx = Some(idx); }
                                        if idx > 0 && ui.small_button("▼").clicked() { move_down = Some(idx); }
                                        if idx + 1 < self.layers.len() && ui.small_button("▲").clicked() { move_up = Some(idx); }
                                    });
                                });
                            }
                        });
                    }
                });

                if let Some(i) = move_up {
                    self.layers.swap(i, i + 1);
                    if self.selected_layer == Some(i) { self.selected_layer = Some(i + 1); }
                    changed = true;
                } else if let Some(i) = move_down {
                    self.layers.swap(i, i - 1);
                    if self.selected_layer == Some(i) { self.selected_layer = Some(i - 1); }
                    changed = true;
                } else if let Some(i) = remove_idx {
                    self.layers.remove(i);
                    self.selected_layer = if self.layers.is_empty() { None } else { Some(i.min(self.layers.len() - 1)) };
                    changed = true;
                }

                if let Some(sel) = self.selected_layer {
                    if let Some(layer) = self.layers.get_mut(sel) {
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new(format!("Активный слой: {}", layer.name)).small().strong());
                        changed |= ui.add(egui::Slider::new(&mut layer.scale, 0.15..=3.5).text("Масштаб")).changed();
                        changed |= ui.add(egui::Slider::new(&mut layer.rotation_deg, -180.0..=180.0).text("Поворот (°)")).changed();
                        changed |= ui.add(egui::Slider::new(&mut layer.opacity, 0.05..=1.0).text("Прозрачность")).changed();
                        ui.horizontal(|ui| {
                            if ui.button("Сбросить слой").clicked() {
                                layer.scale = 1.0; layer.rotation_deg = 0.0;
                                layer.offset_x = 0.0; layer.offset_y = 0.0;
                                layer.mirror_horizontal = false; layer.opacity = 1.0;
                                changed = true;
                            }
                            changed |= ui.checkbox(&mut layer.mirror_horizontal, "Отразить").changed();
                        });
                    }
                }

                ui.add_space(8.0);
                ui.strong("5. Дизеринг (10 алгоритмов) и тон");
                egui::ComboBox::from_id_salt("dither_combo").width(325.0).selected_text(match self.settings.dithering {
                    DitheringMode::Atkinson => "Atkinson (чёткие детали, реком.)",
                    DitheringMode::Stucki => "Stucki (гладкие фотоградиенты)",
                    DitheringMode::JarvisJudiceNinke => "Jarvis-Judice-Ninke (мягкий диффуз)",
                    DitheringMode::FloydSteinberg => "Floyd-Steinberg (классика для фото)",
                    DitheringMode::Sierra => "Sierra (сбалансированный)",
                    DitheringMode::Burkes => "Burkes (быстрый градиент)",
                    DitheringMode::BlueNoise => "Blue Noise (без артефактов)",
                    DitheringMode::Bayer8x8 => "Bayer 8×8 (упорядоченный растр)",
                    DitheringMode::Bayer4x4 => "Bayer 4×4 (крупный растр)",
                    DitheringMode::Threshold => "Бинарный порог (логотипы)",
                }).show_ui(ui, |ui| {
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::Atkinson, "Atkinson (чёткие детали, реком.)").changed();
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::Stucki, "Stucki (гладкие фотоградиенты)").changed();
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::JarvisJudiceNinke, "Jarvis-Judice-Ninke (мягкий диффуз)").changed();
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::FloydSteinberg, "Floyd-Steinberg (классика для фото)").changed();
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::Sierra, "Sierra (сбалансированный)").changed();
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::Burkes, "Burkes (быстрый градиент)").changed();
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::BlueNoise, "Blue Noise (без артефактов)").changed();
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::Bayer8x8, "Bayer 8×8 (упорядоченный растр)").changed();
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::Bayer4x4, "Bayer 4×4 (крупный растр)").changed();
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::Threshold, "Бинарный порог (логотипы)").changed();
                });
                changed |= ui.add(egui::Slider::new(&mut self.settings.brightness, -80.0..=80.0).text("Яркость")).changed();
                changed |= ui.add(egui::Slider::new(&mut self.settings.contrast, -80.0..=80.0).text("Контраст")).changed();
                changed |= ui.add(egui::Slider::new(&mut self.settings.gamma, 0.3..=2.5).text("Гамма")).changed();
                changed |= ui.checkbox(&mut self.settings.invert, "Инвертировать цвета").changed();
                if !is_dvd { changed |= ui.checkbox(&mut self.settings.cd_four_level, "CD-R: 4 градации (0x0D/10/63/AA)").changed(); }

                ui.add_space(8.0);
                ui.strong("6. Эффекты и оптический мастеринг (21 эффект)");
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("Макс. DVD+RW").clicked() {
                        self.settings.effects = ImageEffects::preset_dvd_photo_master();
                        changed = true;
                    }
                    if ui.small_button("Аниме/Аутлайн").clicked() {
                        self.settings.effects = ImageEffects::preset_anime_outline();
                        changed = true;
                    }
                    if ui.small_button("Гравюра DoG").clicked() {
                        self.settings.effects = ImageEffects::preset_engraving_sketch();
                        changed = true;
                    }
                    if ui.small_button("Сброс").clicked() {
                        self.settings.effects = ImageEffects::default();
                        changed = true;
                    }
                });

                egui::CollapsingHeader::new("Оптический мастеринг (6)").default_open(true).show(ui, |ui| {
                    let fx = &mut self.settings.effects;
                    changed |= ui.checkbox(&mut fx.auto_levels, "Авто-уровни (Auto-Levels)").changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.clahe_strength, 0.0..=1.0).text("CLAHE")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.unsharp_amount, 0.0..=2.5).text("Резкость (Unsharp)")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.clarity_amount, -1.0..=1.5).text("Чёткость (Clarity)")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.dot_gain_comp, -0.4..=0.5).text("Растискивание")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.s_curve_strength, 0.0..=1.0).text("S-кривая")).changed();
                });

                egui::CollapsingHeader::new("Аутлайны и контуры (4)").default_open(true).show(ui, |ui| {
                    let fx = &mut self.settings.effects;
                    changed |= ui.add(egui::Slider::new(&mut fx.silhouette_outline_px, 0.0..=12.0).text("Силуэт (пкс)")).changed();
                    changed |= ui.checkbox(&mut fx.silhouette_outline_light, "Светлый контур силуэта").changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.detail_outline_strength, 0.0..=1.5).text("Обводка деталей")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.detail_outline_threshold, 0.02..=0.45).text("Порог деталей")).changed();
                    changed |= ui.checkbox(&mut fx.detail_outline_only, "Только контуры деталей").changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.dog_ink_strength, 0.0..=1.0).text("Тушь (DoG Ink)")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.edge_glow_strength, 0.0..=1.0).text("Свечение краёв")).changed();
                });

                egui::CollapsingHeader::new("Сглаживание и шумоподавление (3)").show(ui, |ui| {
                    let fx = &mut self.settings.effects;
                    changed |= ui.add(egui::Slider::new(&mut fx.bilateral_smooth, 0.0..=1.0).text("Билатеральное")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.gaussian_blur, 0.0..=6.0).text("Размытие Гаусса")).changed();
                    changed |= ui.checkbox(&mut fx.median_denoise, "Медианный фильтр 3×3").changed();
                });

                egui::CollapsingHeader::new("Художественные и растровые (8)").show(ui, |ui| {
                    let fx = &mut self.settings.effects;
                    changed |= ui.add(egui::Slider::new(&mut fx.posterize_levels, 0..=8).text("Постеризация")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.emboss_strength, 0.0..=1.0).text("Тиснение (Emboss)")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.engraving_strength, 0.0..=1.0).text("Гравюра")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.concentric_halftone, 0.0..=1.0).text("Концентр. растр")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.pop_art_dots, 0.0..=1.0).text("Поп-арт точки")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.solarize_threshold, 0.0..=0.95).text("Соляризация")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.ring_vignette, -1.0..=1.0).text("Кольц. виньетка")).changed();
                    changed |= ui.add(egui::Slider::new(&mut fx.morphology_delta, -2..=2).text("Морфология")).changed();
                });

                ui.add_space(8.0);
                ui.strong("7. Экспорт образа для ImgBurn");
                egui::ComboBox::from_id_salt("export_res_combo")
                    .width(325.0)
                    .selected_text(if self.settings.export_resolution >= 4096 {
                        "4096×4096 Ultra-HD (28 мкм/пкс)"
                    } else {
                        "2048×2048 Стандарт (57 мкм/пкс)"
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.settings.export_resolution, 4096, "4096×4096 Ultra-HD (28 мкм/пкс)");
                        ui.selectable_value(&mut self.settings.export_resolution, 2048, "2048×2048 Стандарт (57 мкм/пкс)");
                    });
                changed |= ui.add(egui::Slider::new(&mut self.settings.coverage_percent, 15.0..=100.0).text("Охват диска (%)")).changed();
                if is_dvd {
                    egui::ComboBox::from_id_salt("dsv_combo")
                        .width(325.0)
                        .selected_text(match self.settings.dvd_dsv_mode {
                            DvdDsvMode::WriteSafeL1 => "DVD DSV: WriteSafe 1 (баланс для DVD+RW)",
                            DvdDsvMode::Off => "DVD DSV: Выкл. (макс. контраст 0x92/0xA5)",
                            DvdDsvMode::WriteSafeL2 => "DVD DSV: WriteSafe 2 (макс. читаемость)",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.settings.dvd_dsv_mode, DvdDsvMode::WriteSafeL1, "DVD DSV: WriteSafe 1 (баланс для DVD+RW)");
                            ui.selectable_value(&mut self.settings.dvd_dsv_mode, DvdDsvMode::Off, "DVD DSV: Выкл. (макс. контраст 0x92/0xA5)");
                            ui.selectable_value(&mut self.settings.dvd_dsv_mode, DvdDsvMode::WriteSafeL2, "DVD DSV: WriteSafe 2 (макс. читаемость)");
                        });
                    ui.checkbox(&mut self.settings.include_iso9660, "DVD: заголовок ISO9660 (метка тома)");
                    ui.horizontal(|ui| { ui.label("Метка:"); ui.text_edit_singleline(&mut self.settings.volume_label); });
                } else {
                    ui.checkbox(&mut self.settings.use_circ_precomp, "CD: прекомпенсация CIRC (ECMA-130)");
                }
                if changed { self.mark_dirty(); }

                ui.add_space(10.0);
                if ui.add_enabled(!is_busy, egui::Button::new(egui::RichText::new("Создать образ для ImgBurn...").strong()).min_size(egui::vec2(325.0, 36.0))).clicked() {
                    self.start_export();
                }
                ui.add_space(6.0);
                if ui.add_enabled(!is_busy, egui::Button::new("Объединить части с Android (.ldajoin / .part001)...").min_size(egui::vec2(325.0, 30.0))).clicked() {
                    self.start_merge_android_parts();
                }
                ui.add_space(6.0);
                if ui.add_enabled(!is_busy && self.last_generated_path.is_some(), egui::Button::new("Открыть последний образ в ImgBurn").min_size(egui::vec2(325.0, 30.0))).clicked() {
                    if let Some(ref p) = self.last_generated_path {
                        match launch_imgburn(p, media) { Ok(m) | Err(m) => self.status_text = m }
                    }
                }
            });
        });

        let (studio_changed, studio_msg) = self.cal_studio.show(ctx, media, &mut self.settings);
        if studio_changed {
            self.mark_dirty();
        }
        if let Some(msg) = studio_msg {
            self.last_cal_summary = Some(msg.clone());
            self.status_text = msg;
        }
        egui::CentralPanel::default().show(ctx, |ui| {
            let avail = ui.available_size();
            let side = avail.x.min(avail.y).max(200.0);
            ui.centered_and_justified(|ui| {
                if let Some(ref tex) = self.preview_texture {
                    let resp = ui.add(egui::Image::new((tex.id(), egui::vec2(side, side))).sense(egui::Sense::drag()));
                    if !self.settings.calibration_mode {
                        if let Some(sel) = self.selected_layer {
                            if let Some(layer) = self.layers.get_mut(sel) {
                                let mut moved = false;
                                if resp.dragged() {
                                    let d = resp.drag_delta();
                                    layer.offset_x = (layer.offset_x + d.x / (side * 0.5)).clamp(-1.8, 1.8);
                                    layer.offset_y = (layer.offset_y + d.y / (side * 0.5)).clamp(-1.8, 1.8);
                                    moved = true;
                                }
                                if resp.hovered() {
                                    let scroll = ui.input(|i| i.raw_scroll_delta.y);
                                    if scroll.abs() > 0.1 {
                                        let factor = if scroll > 0.0 { 1.07 } else { 1.0 / 1.07 };
                                        layer.scale = (layer.scale * factor).clamp(0.15, 3.5);
                                        moved = true;
                                    }
                                }
                                if moved { self.mark_dirty(); }
                            }
                        }
                    }
                }
            });
        });
    }
}

fn configure_windows_cyrillic_font(ctx: &egui::Context) {
    for path in [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"] {
        if let Ok(bytes) = std::fs::read(path) {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert("win_ui".to_owned(), egui::FontData::from_owned(bytes));
            fonts.families.entry(egui::FontFamily::Proportional).or_default().insert(0, "win_ui".to_owned());
            ctx.set_fonts(fonts);
            return;
        }
    }
}
