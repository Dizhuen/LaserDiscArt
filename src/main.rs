#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use crate::calibration::{
    detect_optical_drives, load_saved_calibration, run_cav_auto_calibration,
    save_calibration_file, CalibrationProgress, CalibrationResult,
};
use crate::core::{
    builtin_presets, generate_cd_bin_cue, generate_dvd_iso, launch_imgburn,
    DiscPreset, DitheringMode, PreviewMode, RenderSettings, SpiralGeometry,
};
use crate::imaging::{
    build_fast_gray_grid, build_tone_grid, DiscMaskLut, ImageLayer, SourcePhoto,
};
use eframe::egui;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const FAST_PREVIEW_SIZE: usize = 320;
const HQ_PREVIEW_SIZE: usize = 540;
const EXPORT_SIZE: usize = 2048;
const HQ_DEBOUNCE_MS: u64 = 280;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LaserDiscArt v1.2 (Rust) — Генератор образов и автокалибровка / PLDS DU-8A5LH")
            .with_inner_size([1340.0, 860.0])
            .with_min_inner_size([1060.0, 700.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native("LaserDiscArt", options, Box::new(|cc| Ok(Box::new(LaserDiscApp::new(cc)))))
}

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

struct LaserDiscApp {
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

    status_text: String,
    last_generated_path: Option<PathBuf>,
    export_job: Option<ExportJob>,
}

impl LaserDiscApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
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
            settings.total_sectors = saved.total_sectors;
            settings.usable_sectors = saved.total_sectors;
            settings.channel_bit_length_nm = saved.channel_bit_length_nm;
            settings.pitch_linear = saved.pitch_linear;
            settings.pitch_quadratic = saved.pitch_quadratic;
            settings.pitch_cubic = saved.pitch_cubic;
            let summary = format!(
                "Загружена калибровка: r_in={:.5} мм, r_out={:.5} мм, шаг={:.5} мкм (точность {:.2}°)",
                saved.inner_radius_mm, saved.outer_radius_mm, saved.pitch_um, saved.rms_deg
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

    fn ensure_lut<'a>(slot: &'a mut Option<DiscMaskLut>, size: usize, media: crate::core::DiscMediaType, s: &RenderSettings) -> &'a DiscMaskLut {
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

        self.status_text = format!("Автокалибровка диска в приводе {drive} (CAV-тайминг, без фото)...");
        self.calibration_job = Some(CalibrationJob { progress, cancel_flag, result });

        thread::spawn(move || {
            let outcome = run_cav_auto_calibration(&drive, fallback_sectors, &p_arc, &c_arc);
            if let Ok(mut guard) = r_arc.lock() {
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

        self.status_text = "Композиция слоёв 2048×2048 и многопоточная генерация образа (Rayon)...".to_string();
        self.export_job = Some(ExportJob { progress_num, progress_den, cancel_flag, result });

        thread::spawn(move || {
            let tone = build_tone_grid(&layers_clone, EXPORT_SIZE, media, &settings_clone);
            let outcome = if is_dvd {
                generate_dvd_iso(&path_clone, &tone, EXPORT_SIZE, media, &settings_clone, &p_num, &p_den, &c_flag)
            } else {
                generate_cd_bin_cue(&path_clone, &tone, EXPORT_SIZE, &settings_clone, &p_num, &p_den, &c_flag)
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
                    self.settings.total_sectors = cal.total_sectors;
                    self.settings.usable_sectors = cal.total_sectors;
                    self.settings.channel_bit_length_nm = cal.channel_bit_length_nm;
                    self.settings.pitch_linear = cal.pitch_linear;
                    self.settings.pitch_quadratic = cal.pitch_quadratic;
                    self.settings.pitch_cubic = cal.pitch_cubic;
                    let _ = save_calibration_file(&cal);
                    let summary = format!(
                        "Калибровка применена ({}, {:.0} об/мин, {} ступ.): r_in={:.5} мм, r_out={:.5} мм, шаг={:.5} мкм, RMS={:.2}°",
                        cal.drive_model, cal.rpm, cal.steps_used, cal.inner_radius_mm, cal.outer_radius_mm, cal.pitch_um, cal.rms_deg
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
                    ui.heading("LaserDiscArt v1.2 (Rust) — Лазерный прожиг фото на CD/DVD");
                    let mode_tag = if self.is_hq_shown { "Полный предпросмотр (с дизерингом)" } else { "Быстрый предпросмотр (без дизеринга)" };
                    ui.label(egui::RichText::new(format!("PLDS DVD+-RW DU-8A5LH • Автокалибровка CAV • {mode_tag}")).small().weak());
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
                    ui.label(egui::RichText::new("Вставьте уже записанный диск (любые данные, даже неудачный прожиг) в привод и нажмите кнопку. Программа измерит реальную спираль по таймингу чтения CAV.").small().weak());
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
                    if ui.add_enabled(!is_busy && is_dvd, egui::Button::new(egui::RichText::new("Автокалибровка диска в приводе").strong()).min_size(egui::vec2(300.0, 30.0))).clicked() {
                        self.start_auto_calibration();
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
                if ui.checkbox(&mut self.settings.calibration_mode, "Проверочный диск (4 широких луча + 3 кольца)").changed() { self.mark_dirty(); }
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
                ui.strong("5. Общий тон и дизеринг");
                egui::ComboBox::from_id_salt("dither_combo").width(325.0).selected_text(match self.settings.dithering {
                    DitheringMode::FloydSteinberg => "Floyd-Steinberg (для фото)",
                    DitheringMode::Atkinson => "Atkinson (чёткие детали)",
                    DitheringMode::Bayer4x4 => "Bayer 4×4 (регулярный растр)",
                    DitheringMode::Threshold => "Бинарный порог (логотипы)",
                }).show_ui(ui, |ui| {
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::FloydSteinberg, "Floyd-Steinberg (для фото)").changed();
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::Atkinson, "Atkinson (чёткие детали)").changed();
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::Bayer4x4, "Bayer 4×4 (регулярный растр)").changed();
                    changed |= ui.selectable_value(&mut self.settings.dithering, DitheringMode::Threshold, "Бинарный порог (логотипы)").changed();
                });
                changed |= ui.add(egui::Slider::new(&mut self.settings.brightness, -80.0..=80.0).text("Яркость")).changed();
                changed |= ui.add(egui::Slider::new(&mut self.settings.contrast, -80.0..=80.0).text("Контраст")).changed();
                changed |= ui.add(egui::Slider::new(&mut self.settings.gamma, 0.3..=2.5).text("Гамма")).changed();
                changed |= ui.checkbox(&mut self.settings.invert, "Инвертировать цвета").changed();
                if !is_dvd { changed |= ui.checkbox(&mut self.settings.cd_four_level, "CD-R: 4 градации (0x0D/10/63/AA)").changed(); }

                ui.add_space(8.0);
                ui.strong("6. Экспорт образа для ImgBurn");
                changed |= ui.add(egui::Slider::new(&mut self.settings.coverage_percent, 15.0..=100.0).text("Охват диска (%)")).changed();
                if is_dvd {
                    ui.checkbox(&mut self.settings.use_dsv_bridge, "DVD: защита читаемости DSV (мост 0x9B)");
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
                if ui.add_enabled(!is_busy && self.last_generated_path.is_some(), egui::Button::new("Открыть последний образ в ImgBurn").min_size(egui::vec2(325.0, 30.0))).clicked() {
                    if let Some(ref p) = self.last_generated_path {
                        match launch_imgburn(p, media) { Ok(m) | Err(m) => self.status_text = m }
                    }
                }
            });
        });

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
mod calibration {
    use crate::core::{DiscMediaType, RenderSettings, SpiralGeometry, DVD_CHANNEL_BITS_PER_SECTOR};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    const NOMINAL_B_NM: f64 = 133.33;
    const NOMINAL_B_MM: f64 = NOMINAL_B_NM * 1e-6;
    const M_BITS: f64 = DVD_CHANNEL_BITS_PER_SECTOR as f64;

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
        pub inner_radius_mm: f64,
        pub outer_radius_mm: f64,
        pub pitch_um: f64,
        pub total_sectors: usize,
        pub channel_bit_length_nm: f64,
        pub pitch_linear: f64,
        pub pitch_quadratic: f64,
        pub pitch_cubic: f64,
        pub rms_deg: f64,
    }

    #[inline]
    pub fn theta_uv(n: f64, u: f64, v: f64) -> f64 {
        (2.0 * std::f64::consts::PI / v) * ((u * u + (v / std::f64::consts::PI) * M_BITS * n).sqrt() - u)
    }

    #[inline]
    pub fn wrap_pi(a: f64) -> f64 {
        let tau = 2.0 * std::f64::consts::PI;
        let mut x = (a + std::f64::consts::PI).rem_euclid(tau) - std::f64::consts::PI;
        if x <= -std::f64::consts::PI { x += tau; }
        x
    }

    pub fn fit_uv_gauss_newton(obs: &[(usize, f64)], n_ref: usize, u_init: f64, v_init: f64) -> (f64, f64) {
        let (u0, v0) = (24.0 / NOMINAL_B_MM, 0.00074 / NOMINAL_B_MM);
        let (mut u, mut v) = (u_init, v_init);
        let (eps_u, eps_v) = (1.0, 1e-4);
        let w_u = if obs.len() >= 6 { 1e-10 } else { 1e-8 };
        let w_v = if obs.len() >= 8 { 1e-4 } else { 1.0 };

        for _ in 0..16 {
            let mut h00 = w_u;
            let mut h01 = 0.0;
            let mut h11 = w_v;
            let mut g0 = -w_u * (u - u0);
            let mut g1 = -w_v * (v - v0);
            let th_ref = theta_uv((n_ref + 16) as f64, u, v);
            let th_ref_u = theta_uv((n_ref + 16) as f64, u + eps_u, v);
            let th_ref_v = theta_uv((n_ref + 16) as f64, u, v + eps_v);

            for &(ni, yi) in obs {
                let nf = (ni + 16) as f64;
                let f = theta_uv(nf, u, v) - th_ref;
                let r = yi - f;
                let ju = ((theta_uv(nf, u + eps_u, v) - th_ref_u) - f) / eps_u;
                let jv = ((theta_uv(nf, u, v + eps_v) - th_ref_v) - f) / eps_v;
                h00 += ju * ju;
                h01 += ju * jv;
                h11 += jv * jv;
                g0 += ju * r;
                g1 += jv * r;
            }
            let det = h00 * h11 - h01 * h01;
            if det.abs() < 1e-30 { break; }
            let du = (h11 * g0 - h01 * g1) / det;
            let dv = (h00 * g1 - h01 * g0) / det;
            u = (u + du).clamp(130_000.0, 240_000.0);
            v = (v + dv).clamp(4.0, 8.0);
            if du.abs() < 1e-6 && dv.abs() < 1e-10 { break; }
        }
        (u, v)
    }

    pub fn refine_pitch_drift(
        obs: &[(usize, f64)], n_ref: usize, total_sectors: usize,
        r_in: f64, r_out: f64,
    ) -> (f64, f64, f64, f64, f64) {
        let eval_rms = |rin: f64, rout: f64, p1: f64, p2: f64| -> f64 {
            let mut s = RenderSettings::from_preset(&crate::core::builtin_presets()[0]);
            s.inner_radius_mm = rin;
            s.outer_radius_mm = rout;
            s.total_sectors = total_sectors;
            s.usable_sectors = total_sectors;
            s.channel_bit_length_nm = NOMINAL_B_NM;
            s.pitch_linear = p1;
            s.pitch_quadratic = p2;
            s.pitch_cubic = 0.0;
            let g = SpiralGeometry::new(DiscMediaType::DvdPlusR, &s);
            let sec_mm = M_BITS * NOMINAL_B_MM;
            let (_, th_ref) = g.arc_length_to_polar((n_ref + 16) as f64 * sec_mm);
            let mut ss = 0.0;
            for &(ni, yi) in obs {
                let (_, th) = g.arc_length_to_polar((ni + 16) as f64 * sec_mm);
                let r = yi - (th - th_ref);
                ss += r * r;
            }
            (ss / obs.len().max(1) as f64).sqrt().to_degrees()
        };

        let base_rms = eval_rms(r_in, r_out, 0.0, 0.0);
        if base_rms < 1.5 || obs.len() < 10 {
            return (r_in, r_out, 0.0, 0.0, base_rms);
        }

        let mut best = [r_in, r_out, 0.0, 0.0];
        let mut best_rms = base_rms;
        let mut steps = [0.005, 0.005, 5e-5, 5e-5];
        for _ in 0..8 {
            for dim in 0..4 {
                for &sign in &[-1.0, 1.0] {
                    let mut cand = best;
                    cand[dim] += sign * steps[dim];
                    if cand[2].abs() > 0.01 || cand[3].abs() > 0.01 { continue; }
                    let rms = eval_rms(cand[0], cand[1], cand[2], cand[3]);
                    if rms < best_rms {
                        best = cand;
                        best_rms = rms;
                    }
                }
            }
            for st in &mut steps { *st *= 0.5; }
        }
        (best[0], best[1], best[2], best[3], best_rms)
    }

    pub fn calibration_cfg_path() -> Option<PathBuf> {
        std::env::current_exe().ok()?.parent().map(|d| d.join("laserdiscart_calibration.cfg"))
    }

    pub fn save_calibration_file(cal: &CalibrationResult) -> Result<(), String> {
        let path = calibration_cfg_path().ok_or_else(|| "Не удалось определить путь к файлу калибровки".to_string())?;
        let text = format!(
            "drive={}\nrpm={:.3}\nsteps={}\nr_in={:.9}\nr_out={:.9}\npitch_um={:.6}\nsectors={}\nbit_nm={:.6}\np1={:.10e}\np2={:.10e}\np3={:.10e}\nrms_deg={:.4}\n",
            cal.drive_model, cal.rpm, cal.steps_used, cal.inner_radius_mm, cal.outer_radius_mm,
            cal.pitch_um, cal.total_sectors, cal.channel_bit_length_nm,
            cal.pitch_linear, cal.pitch_quadratic, cal.pitch_cubic, cal.rms_deg
        );
        std::fs::write(path, text).map_err(|e| format!("Ошибка сохранения калибровки: {e}"))
    }

    pub fn load_saved_calibration() -> Option<CalibrationResult> {
        let path = calibration_cfg_path()?;
        let text = std::fs::read_to_string(path).ok()?;
        let mut r_in = None;
        let mut r_out = None;
        let mut pitch_um = 0.74;
        let mut sectors = 2_295_104usize;
        let mut bit_nm = NOMINAL_B_NM;
        let mut p1 = 0.0;
        let mut p2 = 0.0;
        let mut p3 = 0.0;
        let mut rms_deg = 0.0;
        let mut rpm = 0.0;
        let mut steps = 0usize;
        let mut drive = "Saved".to_string();
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('=') {
                match k.trim() {
                    "drive" => drive = v.trim().to_string(),
                    "rpm" => rpm = v.trim().parse().unwrap_or(0.0),
                    "steps" => steps = v.trim().parse().unwrap_or(0),
                    "r_in" => r_in = v.trim().parse().ok(),
                    "r_out" => r_out = v.trim().parse().ok(),
                    "pitch_um" => pitch_um = v.trim().parse().unwrap_or(0.74),
                    "sectors" => sectors = v.trim().parse().unwrap_or(2_295_104),
                    "bit_nm" => bit_nm = v.trim().parse().unwrap_or(NOMINAL_B_NM),
                    "p1" => p1 = v.trim().parse().unwrap_or(0.0),
                    "p2" => p2 = v.trim().parse().unwrap_or(0.0),
                    "p3" => p3 = v.trim().parse().unwrap_or(0.0),
                    "rms_deg" => rms_deg = v.trim().parse().unwrap_or(0.0),
                    _ => {}
                }
            }
        }
        Some(CalibrationResult {
            drive_model: drive, rpm, steps_used: steps,
            inner_radius_mm: r_in?, outer_radius_mm: r_out?, pitch_um,
            total_sectors: sectors, channel_bit_length_nm: bit_nm,
            pitch_linear: p1, pitch_quadratic: p2, pitch_cubic: p3, rms_deg,
        })
    }

    #[cfg(windows)]
    fn set_stage(p: &Arc<Mutex<CalibrationProgress>>, frac: f32, msg: impl Into<String>) {
        if let Ok(mut g) = p.lock() {
            g.fraction = frac;
            g.stage = msg.into();
        }
    }

    #[cfg(windows)]
    fn median_f64(vals: &mut [f64]) -> f64 {
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = vals.len();
        if n == 0 { 0.0 } else if n % 2 == 1 { vals[n / 2] } else { 0.5 * (vals[n / 2 - 1] + vals[n / 2]) }
    }

    #[cfg(windows)]
    mod win_scsi {
        use std::ffi::c_void;
        use std::time::Instant;

        const GENERIC_READ: u32 = 0x8000_0000;
        const GENERIC_WRITE: u32 = 0x4000_0000;
        const FILE_SHARE_READ: u32 = 0x0000_0001;
        const FILE_SHARE_WRITE: u32 = 0x0000_0002;
        const OPEN_EXISTING: u32 = 3;
        const DRIVE_CDROM: u32 = 5;
        const IOCTL_SCSI_PASS_THROUGH_DIRECT: u32 = 0x0004_D014;
        const SCSI_IOCTL_DATA_IN: u8 = 1;

        #[repr(C)]
        struct ScsiPassThroughDirect {
            length: u16,
            scsi_status: u8,
            path_id: u8,
            target_id: u8,
            lun: u8,
            cdb_length: u8,
            sense_info_length: u8,
            data_in: u8,
            data_transfer_length: u32,
            time_out_value: u32,
            data_buffer: *mut u8,
            sense_info_offset: u32,
            cdb: [u8; 16],
        }

        #[repr(C)]
        struct SptdWithSense {
            sptd: ScsiPassThroughDirect,
            sense: [u8; 32],
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn GetLogicalDrives() -> u32;
            fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
            fn CreateFileW(
                lp_file_name: *const u16, dw_desired_access: u32, dw_share_mode: u32,
                lp_security_attributes: *mut c_void, dw_creation_disposition: u32,
                dw_flags_and_attributes: u32, h_template_file: *mut c_void,
            ) -> *mut c_void;
            fn DeviceIoControl(
                h_device: *mut c_void, dw_io_control_code: u32,
                lp_in_buffer: *mut c_void, n_in_buffer_size: u32,
                lp_out_buffer: *mut c_void, n_out_buffer_size: u32,
                lp_bytes_returned: *mut u32, lp_overlapped: *mut c_void,
            ) -> i32;
            fn CloseHandle(h_object: *mut c_void) -> i32;
            fn GetLastError() -> u32;
        }

        pub fn list_cdrom_drives() -> Vec<String> {
            let mut out = Vec::new();
            let mask = unsafe { GetLogicalDrives() };
            for i in 0..26u32 {
                if (mask & (1 << i)) != 0 {
                    let letter = (b'A' + i as u8) as char;
                    let root: Vec<u16> = format!("{letter}:\\\0").encode_utf16().collect();
                    let kind = unsafe { GetDriveTypeW(root.as_ptr()) };
                    if kind == DRIVE_CDROM {
                        out.push(format!("{letter}:"));
                    }
                }
            }
            out
        }

        pub struct OpticalDrive {
            handle: *mut c_void,
            buf: Vec<u8>,
        }

        impl OpticalDrive {
            pub fn open(drive_letter: &str) -> Result<Self, String> {
                let clean = drive_letter.trim_end_matches('\\').trim_end_matches(':');
                let path: Vec<u16> = format!("\\\\.\\{clean}:\0").encode_utf16().collect();
                let handle = unsafe {
                    CreateFileW(
                        path.as_ptr(),
                        GENERIC_READ | GENERIC_WRITE,
                        FILE_SHARE_READ | FILE_SHARE_WRITE,
                        std::ptr::null_mut(),
                        OPEN_EXISTING,
                        0,
                        std::ptr::null_mut(),
                    )
                };
                if handle.is_null() || handle == (-1isize as *mut c_void) {
                    let err = unsafe { GetLastError() };
                    if err == 5 {
                        return Err(format!("Нет прав доступа к приводу {clean}: (код 5). Запустите LaserDiscArt.exe от имени администратора."));
                    }
                    return Err(format!("Не удалось открыть привод {clean}: (код ошибки Win32: {err})."));
                }
                Ok(Self { handle, buf: vec![0u8; 64 * 1024] })
            }

            fn scsi_in(&mut self, cdb: &[u8], transfer_len: usize, timeout_s: u32) -> Result<Instant, String> {
                if self.buf.len() < transfer_len {
                    self.buf.resize(transfer_len, 0);
                }
                let mut pkt = SptdWithSense {
                    sptd: ScsiPassThroughDirect {
                        length: std::mem::size_of::<ScsiPassThroughDirect>() as u16,
                        scsi_status: 0,
                        path_id: 0,
                        target_id: 0,
                        lun: 0,
                        cdb_length: cdb.len() as u8,
                        sense_info_length: 32,
                        data_in: SCSI_IOCTL_DATA_IN,
                        data_transfer_length: transfer_len as u32,
                        time_out_value: timeout_s,
                        data_buffer: self.buf.as_mut_ptr(),
                        sense_info_offset: std::mem::size_of::<ScsiPassThroughDirect>() as u32,
                        cdb: [0u8; 16],
                    },
                    sense: [0u8; 32],
                };
                pkt.sptd.cdb[..cdb.len()].copy_from_slice(cdb);
                let mut returned: u32 = 0;
                let ok = unsafe {
                    DeviceIoControl(
                        self.handle,
                        IOCTL_SCSI_PASS_THROUGH_DIRECT,
                        &mut pkt as *mut _ as *mut c_void,
                        std::mem::size_of::<SptdWithSense>() as u32,
                        &mut pkt as *mut _ as *mut c_void,
                        std::mem::size_of::<SptdWithSense>() as u32,
                        &mut returned,
                        std::ptr::null_mut(),
                    )
                };
                let t_done = Instant::now();
                if ok == 0 {
                    let err = unsafe { GetLastError() };
                    return Err(format!("Ошибка SCSI DeviceIoControl (Win32 код {err})."));
                }
                if pkt.sptd.scsi_status != 0 {
                    let sk = pkt.sense[2] & 0x0F;
                    let asc = pkt.sense[12];
                    let ascq = pkt.sense[13];
                    return Err(format!("SCSI статус 0x{:02X} (SK=0x{:X} ASC=0x{:02X} ASCQ=0x{:02X})", pkt.sptd.scsi_status, sk, asc, ascq));
                }
                Ok(t_done)
            }

            pub fn inquiry_model(&mut self) -> String {
                let cdb = [0x12u8, 0, 0, 0, 36, 0];
                if self.scsi_in(&cdb, 36, 5).is_ok() {
                    let vendor = String::from_utf8_lossy(&self.buf[8..16]).trim().to_string();
                    let prod = String::from_utf8_lossy(&self.buf[16..32]).trim().to_string();
                    return format!("{vendor} {prod}").trim().to_string();
                }
                "Optical Drive".to_string()
            }

            pub fn read_capacity(&mut self) -> Result<usize, String> {
                let cdb = [0x25u8, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                self.scsi_in(&cdb, 8, 10)?;
                let last_lba = u32::from_be_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]);
                Ok((last_lba as usize).saturating_add(1))
            }

            pub fn read12_fua(&mut self, lba: usize, blocks: u32) -> Result<Instant, String> {
                let mut cdb = [0u8; 12];
                cdb[0] = 0xA8;
                cdb[1] = 0x08;
                cdb[2..6].copy_from_slice(&(lba as u32).to_be_bytes());
                cdb[6..10].copy_from_slice(&blocks.to_be_bytes());
                self.scsi_in(&cdb, (blocks as usize) * 2048, 10)
            }
        }

        impl Drop for OpticalDrive {
            fn drop(&mut self) {
                if !self.handle.is_null() && self.handle != (-1isize as *mut c_void) {
                    unsafe { CloseHandle(self.handle); }
                }
            }
        }
    }

    pub fn detect_optical_drives() -> Vec<String> {
        #[cfg(windows)]
        { win_scsi::list_cdrom_drives() }
        #[cfg(not(windows))]
        { Vec::new() }
    }

    #[cfg(not(windows))]
    pub fn run_cav_auto_calibration(
        _drive_letter: &str, _fallback_sectors: usize,
        _progress: &Arc<Mutex<CalibrationProgress>>, _cancel: &Arc<AtomicBool>,
    ) -> Result<CalibrationResult, String> {
        Err("Автокалибровка через SCSI доступна только на Windows.".to_string())
    }

    #[cfg(windows)]
    pub fn run_cav_auto_calibration(
        drive_letter: &str, fallback_sectors: usize,
        progress: &Arc<Mutex<CalibrationProgress>>, cancel: &Arc<AtomicBool>,
    ) -> Result<CalibrationResult, String> {
        let mut drv = win_scsi::OpticalDrive::open(drive_letter)?;
        let model = drv.inquiry_model();
        set_stage(progress, 0.03, format!("Привод: {model}. Определение ёмкости диска..."));

        let total_sectors = match drv.read_capacity() {
            Ok(s) if s > 50_000 => s,
            _ => fallback_sectors.max(2_295_104),
        };

        set_stage(progress, 0.06, "Поиск записанной области на диске...");
        let mut max_readable = 0usize;
        for pct in [98usize, 90, 80, 65, 50, 35, 20, 10] {
            let probe = (((total_sectors * pct) / 100) / 16) * 16;
            if probe >= 160_000 && drv.read12_fua(probe, 16).is_ok() {
                max_readable = probe;
                break;
            }
        }
        if max_readable < 200_000 {
            return Err("На диске недостаточно записанных данных для калибровки. Запишите любой образ (минимум 25% охвата) в ImgBurn и повторите.".to_string());
        }

        let n_ref = 80_000usize;
        if drv.read12_fua(n_ref, 16).is_err() {
            return Err("Не удалось прочитать опорный сектор LBA 80000. Убедитесь, что диск записан и читается.".to_string());
        }

        set_stage(progress, 0.10, "Стабилизация оборотов шпинделя и проверка режима CAV...");
        for _ in 0..14 {
            if cancel.load(Ordering::Relaxed) { return Err("Калибровка отменена.".to_string()); }
            let _ = drv.read12_fua(n_ref, 16);
        }

        let measure_period = |drv: &mut win_scsi::OpticalDrive, lba: usize| -> Result<f64, String> {
            let mut ts = Vec::with_capacity(28);
            for _ in 0..28 {
                ts.push(drv.read12_fua(lba, 16)?);
            }
            let mut dts: Vec<f64> = ts.windows(2).map(|w| w[1].duration_since(w[0]).as_secs_f64()).collect();
            let med = median_f64(&mut dts);
            if med < 0.004 {
                return Err("Привод вернул данные из кэша (FUA не сработал, dt < 4 мс).".to_string());
            }
            let t0 = ts[0];
            let (mut sum_k, mut sum_kk, mut sum_kt, mut sum_t, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0.0);
            let mut k_acc = 0.0;
            for i in 1..ts.len() {
                let dt = ts[i].duration_since(ts[i - 1]).as_secs_f64();
                let revs = (dt / med).round().max(1.0);
                k_acc += revs;
                let t = ts[i].duration_since(t0).as_secs_f64();
                sum_k += k_acc; sum_kk += k_acc * k_acc; sum_kt += k_acc * t; sum_t += t; cnt += 1.0;
            }
            let denom = cnt * sum_kk - sum_k * sum_k;
            if denom.abs() < 1e-12 { Ok(med) } else { Ok((cnt * sum_kt - sum_k * sum_t) / denom) }
        };

        let mut period_s = measure_period(&mut drv, n_ref)?;
        let rpm = 60.0 / period_s;

        let period_outer = measure_period(&mut drv, max_readable)?;
        let cav_diff = (period_outer - period_s).abs() / period_s;
        if cav_diff > 0.025 {
            return Err(format!(
                "Привод читает этот диск в режиме CLV (период {:.2} мс внутри vs {:.2} мс снаружи). Автокалибровка требует CAV.",
                period_s * 1000.0, period_outer * 1000.0
            ));
        }

        let mut deltas: Vec<usize> = vec![
            48, 112, 240, 480, 960, 1920, 3840, 7680, 15360, 30720,
            61440, 122880, 245760, 450000, 750000, 1_100_000, 1_500_000, 1_900_000, 2_100_000,
        ];
        deltas.retain(|&d| n_ref + d + 32 <= max_readable);
        if let Some(&last_d) = deltas.last() {
            if max_readable > n_ref + last_d + 80_000 {
                deltas.push(((max_readable - n_ref) / 16) * 16);
            }
        }

        let (mut u, mut v) = (24.0 / NOMINAL_B_MM, 0.00074 / NOMINAL_B_MM);
        let mut obs: Vec<(usize, f64)> = Vec::new();
        let total_steps = deltas.len().max(1);

        for (step_idx, &dn) in deltas.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) { return Err("Калибровка отменена.".to_string()); }
            let target = n_ref + dn;
            let frac = 0.15 + 0.80 * (step_idx as f32 / total_steps as f32);
            set_stage(progress, frac, format!(
                "CAV {:.0} об/мин • Ступень {}/{} (LBA {}, r≈{:.1} мм)...",
                rpm, step_idx + 1, total_steps, target,
                ((u * u + (v / std::f64::consts::PI) * M_BITS * target as f64).sqrt() * NOMINAL_B_MM)
            ));

            if step_idx > 0 && step_idx % 4 == 0 {
                if let Ok(p_new) = measure_period(&mut drv, n_ref) {
                    if (p_new - period_s).abs() / period_s < 0.01 {
                        period_s = p_new;
                    }
                }
            }

            let mut sum_sin = 0.0;
            let mut sum_cos = 0.0;
            let mut good = 0usize;
            for _ in 0..14 {
                let Ok(ta) = drv.read12_fua(n_ref, 16) else { continue; };
                let Ok(tb) = drv.read12_fua(target, 16) else { continue; };
                let Ok(tc) = drv.read12_fua(n_ref, 16) else { continue; };
                let span = tc.duration_since(ta).as_secs_f64();
                let revs = (span / period_s).round().max(1.0);
                let drift = (span - revs * period_s).abs() / period_s;
                if drift > 0.08 { continue; }
                let t_loc = span / revs;
                let dt = tb.duration_since(ta).as_secs_f64();
                let phi = 2.0 * std::f64::consts::PI * ((dt / t_loc).rem_euclid(1.0));
                sum_sin += phi.sin();
                sum_cos += phi.cos();
                good += 1;
            }
            if good < 5 {
                continue;
            }
            let meas_phi = sum_sin.atan2(sum_cos).rem_euclid(2.0 * std::f64::consts::PI);
            let pred = theta_uv((target + 16) as f64, u, v) - theta_uv((n_ref + 16) as f64, u, v);
            let diff = wrap_pi(meas_phi - pred);
            if obs.len() >= 4 && diff.abs().to_degrees() > 85.0 {
                break;
            }
            obs.push((target, pred + diff));
            let (nu, nv) = fit_uv_gauss_newton(&obs, n_ref, u, v);
            u = nu;
            v = nv;
        }

        if obs.len() < 8 {
            return Err(format!("Слишком мало устойчивых ступеней ({} из {}). Попробуйте другой диск или проверьте чтение.", obs.len(), total_steps));
        }

        set_stage(progress, 0.96, "Финальная аппроксимация геометрии и дрейфа шага...");
        let r_in_base = u * NOMINAL_B_MM;
        let pitch_mm = v * NOMINAL_B_MM;
        let total_len_mm = (total_sectors as f64) * M_BITS * NOMINAL_B_MM;
        let r_out_base = (r_in_base * r_in_base + (pitch_mm * total_len_mm) / std::f64::consts::PI).sqrt();
        let (r_in, r_out, p1, p2, rms_deg) = refine_pitch_drift(&obs, n_ref, total_sectors, r_in_base, r_out_base);

        Ok(CalibrationResult {
            drive_model: model,
            rpm,
            steps_used: obs.len(),
            inner_radius_mm: r_in,
            outer_radius_mm: r_out,
            pitch_um: pitch_mm * 1000.0,
            total_sectors,
            channel_bit_length_nm: NOMINAL_B_NM,
            pitch_linear: p1,
            pitch_quadratic: p2,
            pitch_cubic: 0.0,
            rms_deg,
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn test_cav_ladder_calibration_solver() {
            let u_true = 24.19 / NOMINAL_B_MM;
            let v_true = 0.000749 / NOMINAL_B_MM;
            let n_ref = 80_000usize;
            let deltas = [48usize, 112, 240, 480, 960, 1920, 3840, 7680, 15360, 30720, 61440, 122880, 245760, 450000, 750000, 1_100_000, 1_500_000, 1_900_000, 2_100_000];
            let (mut u, mut v) = (24.0 / NOMINAL_B_MM, 0.00074 / NOMINAL_B_MM);
            let mut obs = Vec::new();
            for &dn in &deltas {
                let n = n_ref + dn;
                let true_dth = theta_uv((n + 16) as f64, u_true, v_true) - theta_uv((n_ref + 16) as f64, u_true, v_true);
                let meas_phi = true_dth.rem_euclid(2.0 * std::f64::consts::PI);
                let pred = theta_uv((n + 16) as f64, u, v) - theta_uv((n_ref + 16) as f64, u, v);
                let diff = wrap_pi(meas_phi - pred);
                obs.push((n, pred + diff));
                let (nu, nv) = fit_uv_gauss_newton(&obs, n_ref, u, v);
                u = nu; v = nv;
            }
            let r_in_est = u * NOMINAL_B_MM;
            let pitch_est = v * NOMINAL_B_MM * 1000.0;
            assert!((r_in_est - 24.19).abs() < 0.0005, "r_in={r_in_est}");
            assert!((pitch_est - 0.749).abs() < 0.00005, "pitch={pitch_est}");
        }
    }
}

mod core {
    use rayon::prelude::*;
    use std::fs::File;
    use std::io::{BufWriter, Write};
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;

    pub const DVD_CHANNEL_BITS_PER_SECTOR: usize = 38_688;
    pub const DVD_BYTES_PER_SECTOR: usize = 2048;
    pub const CD_BYTES_PER_SECTOR: usize = 2352;
    pub const CD_SECTORS_PER_SECOND: f64 = 75.0;
    pub const DVD_CLUSTERED_BYTE: u8 = 0x92;
    pub const DVD_DISPERSED_BYTE: u8 = 0xA5;
    pub const DVD_BRIDGE_BYTE: u8 = 0x9B;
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

    pub struct SpiralGeometry {
        pub r_in: f64, pub r_out: f64, pub total_length_mm: f64, pub base_pitch_mm: f64,
        lut_l: Vec<f64>, lut_r: Vec<f64>, lut_theta: Vec<f64>,
    }
    const LUT_STEPS: usize = 4096;

    impl SpiralGeometry {
        pub fn new(media_type: DiscMediaType, s: &RenderSettings) -> Self {
            let r_in = s.inner_radius_mm.clamp(15.0, 50.0);
            let r_out = s.outer_radius_mm.clamp(r_in + 2.0, 59.5);
            let total_length_mm = if media_type == DiscMediaType::CdR {
                (s.total_sectors as f64 / CD_SECTORS_PER_SECOND) * s.linear_velocity_mm_s.max(100.0)
            } else {
                (s.total_sectors as f64) * (DVD_CHANNEL_BITS_PER_SECTOR as f64) * (s.channel_bit_length_nm.max(50.0) * 1e-6)
            };
            let mut base_pitch_mm = std::f64::consts::PI * (r_out * r_out - r_in * r_in) / total_length_mm;
            let dr = (r_out - r_in) / (LUT_STEPS as f64);
            let (mut lut_l, mut lut_r, mut lut_theta) = (vec![0.0; LUT_STEPS + 1], vec![0.0; LUT_STEPS + 1], vec![0.0; LUT_STEPS + 1]);
            lut_r[0] = r_in;
            let (mut acc_l, mut acc_th) = (0.0, 0.0);
            for i in 1..=LUT_STEPS {
                let r_mid = r_in + ((i as f64) - 0.5) * dr;
                let u = ((i as f64) - 0.5) / (LUT_STEPS as f64);
                let scale = (1.0 + s.pitch_linear * u + s.pitch_quadratic * u * u + s.pitch_cubic * u * u * u).max(0.5);
                let d_th = (2.0 * std::f64::consts::PI * dr) / (base_pitch_mm * scale);
                acc_l += ((r_mid * d_th).powi(2) + dr * dr).sqrt();
                acc_th += d_th;
                lut_r[i] = r_in + (i as f64) * dr;
                lut_l[i] = acc_l;
                lut_theta[i] = acc_th;
            }
            let norm = acc_l / total_length_mm;
            for i in 0..=LUT_STEPS { lut_l[i] /= norm; lut_theta[i] /= norm; }
            base_pitch_mm *= norm;
            Self { r_in, r_out, total_length_mm, base_pitch_mm, lut_l, lut_r, lut_theta }
        }
        pub fn avg_pitch_um(&self) -> f64 { self.base_pitch_mm * 1000.0 }
        pub fn estimated_turns(&self) -> f64 { (self.r_out - self.r_in) / self.base_pitch_mm }
        #[inline]
        pub fn arc_length_to_polar(&self, length_mm: f64) -> (f64, f64) {
            if length_mm <= 0.0 { return (self.r_in, 0.0); }
            if length_mm >= self.total_length_mm { return (self.r_out, self.lut_theta[LUT_STEPS]); }
            let (mut lo, mut hi) = (0usize, LUT_STEPS);
            while lo + 1 < hi { let mid = (lo + hi) >> 1; if self.lut_l[mid] <= length_mm { lo = mid; } else { hi = mid; } }
            let span = self.lut_l[hi] - self.lut_l[lo];
            let t = if span > 0.0 { (length_mm - self.lut_l[lo]) / span } else { 0.0 };
            (self.lut_r[lo] + t * (self.lut_r[hi] - self.lut_r[lo]), self.lut_theta[lo] + t * (self.lut_theta[hi] - self.lut_theta[lo]))
        }
    }

    pub fn build_dvd_payload_bit_offsets() -> [u32; DVD_BYTES_PER_SECTOR] {
        let mut offsets = [0u32; DVD_BYTES_PER_SECTOR];
        for k in 0..DVD_BYTES_PER_SECTOR {
            let (row, col) = if k < 160 { (0usize, 12 + k) } else { let rem = k - 160; (1 + rem / 172, rem % 172) };
            let bit_in_row = if col < 91 { 32 + col * 16 + 8 } else { 32 + 91 * 16 + 32 + (col - 91) * 16 + 8 };
            offsets[k] = (row * 2976 + bit_in_row) as u32;
        }
        offsets
    }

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
        buf[root + 18..root + 25].copy_from_slice(&[126, 12, 11, 0, 0, 0, 0]);
        buf[root + 25] = 0x02; wb16(&mut buf, root + 28, 1); buf[root + 32] = 1;
        fill_ascii(&mut buf, pvd + 190, 128, label);
        fill_ascii(&mut buf, pvd + 318, 128, "LASERDISCART RUST ENGINE");
        fill_ascii(&mut buf, pvd + 446, 128, "PLDS DU-8A5LH / IMGBURN");
        fill_ascii(&mut buf, pvd + 574, 128, "LASERDISCART 1.2");
        buf[pvd + 813..pvd + 829].copy_from_slice(b"2026121100000000");
        buf[pvd + 830..pvd + 846].copy_from_slice(b"2026121100000000");
        buf[pvd + 881] = 0x01;
        let term = 17 * 2048; buf[term] = 0xFF; buf[term + 1..term + 6].copy_from_slice(b"CD001"); buf[term + 6] = 0x01;
        let lp = 18 * 2048; buf[lp] = 1; buf[lp + 2..lp + 6].copy_from_slice(&20u32.to_le_bytes()); buf[lp + 6..lp + 8].copy_from_slice(&1u16.to_le_bytes());
        let mp = 19 * 2048; buf[mp] = 1; buf[mp + 2..mp + 6].copy_from_slice(&20u32.to_be_bytes()); buf[mp + 6..mp + 8].copy_from_slice(&1u16.to_be_bytes());
        let rd = 20 * 2048;
        for (idx, id) in [(0usize, 0x00u8), (34usize, 0x01u8)] {
            let o = rd + idx; buf[o] = 34; wb32(&mut buf, o + 2, 20); wb32(&mut buf, o + 10, 2048);
            buf[o + 18..o + 25].copy_from_slice(&[126, 12, 11, 0, 0, 0, 0]);
            buf[o + 25] = 0x02; wb16(&mut buf, o + 28, 1); buf[o + 32] = 1; buf[o + 33] = id;
        }
        buf
    }

    pub fn generate_dvd_iso(
        output_path: &Path, tone_grid: &[u8], grid_size: usize, media_type: DiscMediaType,
        settings: &RenderSettings, progress_num: &Arc<AtomicU64>, progress_den: &Arc<AtomicU64>, cancel_flag: &Arc<AtomicBool>,
    ) -> Result<(), String> {
        let geometry = SpiralGeometry::new(media_type, settings);
        let scrambler = DvdScrambler::new();
        let bit_offsets = build_dvd_payload_bit_offsets();
        let sector_length_mm = (DVD_CHANNEL_BITS_PER_SECTOR as f64) * (settings.channel_bit_length_nm * 1e-6);
        let max_sectors = settings.usable_sectors.min(settings.total_sectors);
        let raw_target = ((max_sectors as f64) * (settings.coverage_percent.clamp(10.0, 100.0) as f64) / 100.0) as usize;
        let target_sectors = ((raw_target / 16) * 16).max(64);
        progress_den.store(target_sectors as u64, Ordering::Relaxed);
        progress_num.store(0, Ordering::Relaxed);

        let file = File::create(output_path).map_err(|e| format!("Не удалось создать ISO: {e}"))?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let start_lba = if settings.include_iso9660 {
            let hdr = build_minimal_iso9660_header(&settings.volume_label, target_sectors as u32);
            writer.write_all(&hdr).map_err(|e| format!("Ошибка записи ISO9660: {e}"))?;
            ISO9660_HEADER_SECTORS
        } else { 0 };

        let half_grid = (grid_size as f64) * 0.5;
        let inv_outer_r = half_grid / geometry.r_out;
        let use_bridge = settings.use_dsv_bridge;
        const BATCH: usize = 1024;
        let mut batch_buf = vec![0u8; BATCH * DVD_BYTES_PER_SECTOR];

        let mut lba_base = start_lba;
        while lba_base < target_sectors {
            if cancel_flag.load(Ordering::Relaxed) { return Err("Операция отменена пользователем.".to_string()); }
            let count = BATCH.min(target_sectors - lba_base);
            let active = &mut batch_buf[..count * DVD_BYTES_PER_SECTOR];
            active.par_chunks_mut(DVD_BYTES_PER_SECTOR).enumerate().for_each(|(i, sector_out)| {
                let lba = lba_base + i;
                let ks = scrambler.keystream_for_lba(lba);
                let sector_start_mm = (lba as f64) * sector_length_mm;
                const SUB: usize = 8;
                let sub_len = sector_length_mm / (SUB as f64);
                let (mut seg_r, mut seg_th) = ([0.0f64; SUB + 1], [0.0f64; SUB + 1]);
                for s in 0..=SUB { let (r, th) = geometry.arc_length_to_polar(sector_start_mm + (s as f64) * sub_len); seg_r[s] = r; seg_th[s] = th; }
                let mut prev_q = 0u8;
                for k in 0..DVD_BYTES_PER_SECTOR {
                    let seg_pos = (bit_offsets[k] as f64 / DVD_CHANNEL_BITS_PER_SECTOR as f64) * (SUB as f64);
                    let idx = (seg_pos as usize).min(SUB - 1);
                    let t = seg_pos - (idx as f64);
                    let r = seg_r[idx] + t * (seg_r[idx + 1] - seg_r[idx]);
                    let th = seg_th[idx] + t * (seg_th[idx + 1] - seg_th[idx]);
                    let px = (half_grid + r * th.cos() * inv_outer_r) as isize;
                    let py = (half_grid - r * th.sin() * inv_outer_r) as isize;
                    let tone = if px >= 0 && px < grid_size as isize && py >= 0 && py < grid_size as isize { tone_grid[(py as usize) * grid_size + (px as usize)] } else { 0 };
                    let mut q = if tone >= 128 { DVD_CLUSTERED_BYTE } else { DVD_DISPERSED_BYTE };
                    if use_bridge && q == DVD_CLUSTERED_BYTE && prev_q != DVD_CLUSTERED_BYTE && prev_q != DVD_BRIDGE_BYTE { q = DVD_BRIDGE_BYTE; }
                    prev_q = q;
                    sector_out[k] = q ^ ks[k];
                }
            });
            writer.write_all(active).map_err(|e| format!("Ошибка записи ISO: {e}"))?;
            lba_base += count;
            progress_num.store(lba_base as u64, Ordering::Relaxed);
        }
        writer.flush().map_err(|e| format!("Ошибка сброса буфера: {e}"))?;
        Ok(())
    }

    pub struct CdCircPreCompensator { rings: [[u8; 128]; 24], head: usize }
    impl CdCircPreCompensator {
        const PRE_DELAYS: [usize; 24] = [105, 102, 81, 78, 43, 40, 19, 16, 97, 94, 73, 70, 35, 32, 11, 8, 89, 86, 65, 62, 27, 24, 3, 0];
        pub fn new() -> Self { Self { rings: [[0u8; 128]; 24], head: 0 } }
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
        const TWO: [u8; 2] = [0xAA, 0x0D];
        const FOUR: [u8; 4] = [0xAA, 0x63, 0x10, 0x0D];
        let bin_path: PathBuf = cue_path.with_extension("bin");
        let bin_name = bin_path.file_name().and_then(|s| s.to_str()).unwrap_or("laser_art_cd.bin");
        let geometry = SpiralGeometry::new(DiscMediaType::CdR, settings);
        let sector_length_mm = settings.linear_velocity_mm_s / CD_SECTORS_PER_SECOND;
        let max_sectors = settings.usable_sectors.min(settings.total_sectors);
        let target_sectors = (((max_sectors as f64) * (settings.coverage_percent.clamp(10.0, 100.0) as f64) / 100.0) as usize).max(150);
        progress_den.store(target_sectors as u64, Ordering::Relaxed);
        progress_num.store(0, Ordering::Relaxed);

        let file = File::create(&bin_path).map_err(|e| format!("Не удалось создать BIN: {e}"))?;
        let mut writer = BufWriter::with_capacity(2 * 1024 * 1024, file);
        let mut circ = if settings.use_circ_precomp { Some(CdCircPreCompensator::new()) } else { None };
        let half_grid = (grid_size as f64) * 0.5;
        let inv_outer_r = half_grid / geometry.r_out;
        let (mut sector_raw, mut sector_out) = ([0u8; CD_BYTES_PER_SECTOR], [0u8; CD_BYTES_PER_SECTOR]);

        for lba in 0..target_sectors {
            if (lba & 255) == 0 {
                if cancel_flag.load(Ordering::Relaxed) { return Err("Операция отменена пользователем.".to_string()); }
                progress_num.store(lba as u64, Ordering::Relaxed);
            }
            let start_mm = (lba as f64) * sector_length_mm;
            let (r0, th0) = geometry.arc_length_to_polar(start_mm);
            let (r1, th1) = geometry.arc_length_to_polar(start_mm + sector_length_mm);
            for k in 0..CD_BYTES_PER_SECTOR {
                let frac = (k as f64 + 0.5) / (CD_BYTES_PER_SECTOR as f64);
                let r = r0 + frac * (r1 - r0);
                let th = th0 + frac * (th1 - th0);
                let px = (half_grid + r * th.cos() * inv_outer_r) as isize;
                let py = (half_grid - r * th.sin() * inv_outer_r) as isize;
                let tone = if px >= 0 && px < grid_size as isize && py >= 0 && py < grid_size as isize { tone_grid[(py as usize) * grid_size + (px as usize)] } else { 0 };
                sector_raw[k] = if settings.cd_four_level { FOUR[(tone >> 6) as usize] } else if tone >= 128 { TWO[1] } else { TWO[0] };
            }
            if let Some(ref mut c) = circ {
                for f in 0..98 { let off = f * 24; c.process_frame(&sector_raw[off..off + 24], &mut sector_out[off..off + 24]); }
                writer.write_all(&sector_out).map_err(|e| format!("Ошибка записи BIN: {e}"))?;
            } else {
                writer.write_all(&sector_raw).map_err(|e| format!("Ошибка записи BIN: {e}"))?;
            }
        }
        writer.flush().map_err(|e| format!("Ошибка сброса буфера BIN: {e}"))?;
        let cue = format!("FILE \"{bin_name}\" BINARY\r\n  TRACK 01 AUDIO\r\n    INDEX 01 00:00:00\r\n");
        std::fs::write(cue_path, cue.as_bytes()).map_err(|e| format!("Ошибка записи CUE: {e}"))?;
        progress_num.store(target_sectors as u64, Ordering::Relaxed);
        Ok(())
    }

    pub fn launch_imgburn(image_path: &Path, media_type: DiscMediaType) -> Result<String, String> {
        let exe = [r"C:\Program Files (x86)\ImgBurn\ImgBurn.exe", r"C:\Program Files\ImgBurn\ImgBurn.exe"]
            .iter().find(|p| Path::new(p).exists())
            .ok_or_else(|| "ImgBurn не найден в Program Files. Откройте файл вручную в ImgBurn → «Write image file to disc».".to_string())?;
        let speed = if media_type == DiscMediaType::CdR { "8x" } else { "4x" };
        Command::new(exe).args(["/MODE", "WRITE", "/SRC"]).arg(image_path).args(["/SPEED", speed]).spawn()
            .map_err(|e| format!("Не удалось запустить ImgBurn: {e}"))?;
        Ok(format!("ImgBurn запущен ({speed}) с образом {}", image_path.display()))
    }

    #[cfg(test)]
    mod tests {
        use super::*;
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
        fn test_akita_preset_geometry() {
            let presets = builtin_presets();
            let akita = &presets[0];
            assert_eq!(akita.id, "akita-dvdrw-ricohjpn-w11-01");
            assert_eq!(akita.total_sectors, 2_295_104);
            assert_eq!(akita.total_sectors % 16, 0);
            let s = RenderSettings::from_preset(akita);
            let g = SpiralGeometry::new(akita.media_type, &s);
            assert!((g.avg_pitch_um() - 0.7400).abs() < 0.0005);
        }
        #[test]
        fn test_circ_alignment() {
            let mut comp = CdCircPreCompensator::new();
            let mut out = [0u8; 24];
            let mut seen = vec![[0u8; 24]; 120];
            for f in 0..120 { comp.process_frame(&[(f as u8).wrapping_add(1); 24], &mut out); seen[f] = out; }
            assert_eq!(seen[0][23], 1);
            assert_eq!(seen[105][0], 1);
        }
    }
}

mod imaging {
    use crate::core::{DiscMediaType, DitheringMode, PreviewMode, RenderSettings};
    use std::sync::Arc;

    const BAYER_4X4: [[f32; 4]; 4] = [[0.0, 8.0, 2.0, 10.0], [12.0, 4.0, 14.0, 6.0], [3.0, 11.0, 1.0, 9.0], [15.0, 7.0, 13.0, 5.0]];

    pub struct SourcePhoto { pub width: usize, pub height: usize, pub rgba: Vec<u8> }

    #[derive(Clone)]
    #[allow(dead_code)]
    pub struct ImageLayer {
        pub id: u64,
        pub name: String,
        pub photo: Arc<SourcePhoto>,
        pub visible: bool,
        pub scale: f32,
        pub offset_x: f32,
        pub offset_y: f32,
        pub rotation_deg: f32,
        pub mirror_horizontal: bool,
        pub opacity: f32,
    }

    #[derive(Clone, Copy)]
    struct LutPixel {
        kind: u8,
        grid_idx: u32,
        sheen: u8,
    }

    pub struct DiscMaskLut {
        size: usize,
        media_type: DiscMediaType,
        r_in: f64,
        r_out: f64,
        cov: f32,
        pixels: Vec<LutPixel>,
    }

    impl DiscMaskLut {
        pub fn matches(&self, size: usize, media_type: DiscMediaType, s: &RenderSettings) -> bool {
            self.size == size
                && self.media_type == media_type
                && (self.r_in - s.inner_radius_mm).abs() < 1e-6
                && (self.r_out - s.outer_radius_mm).abs() < 1e-6
                && (self.cov - s.coverage_percent).abs() < 1e-3
        }

        pub fn build(size: usize, media_type: DiscMediaType, s: &RenderSettings) -> Self {
            let mut pixels = vec![LutPixel { kind: 0, grid_idx: 0, sheen: 0 }; size * size];
            let half = (size as f64) * 0.5;
            let mm_per_px = 60.0 / half;
            let (data_in, data_out) = (s.inner_radius_mm, s.outer_radius_mm);
            let cov_r = (data_in * data_in + (data_out * data_out - data_in * data_in) * (s.coverage_percent as f64 / 100.0)).sqrt();

            for y in 0..size {
                let y_mm = (half - y as f64) * mm_per_px;
                for x in 0..size {
                    let x_mm = (x as f64 - half) * mm_per_px;
                    let r = (x_mm * x_mm + y_mm * y_mm).sqrt();
                    let idx = y * size + x;
                    if r > 60.0 || r < 7.5 { continue; }
                    if r < 22.0 {
                        let v = if (16.5..=17.3).contains(&r) { 110u8 } else { 42u8 };
                        pixels[idx] = LutPixel { kind: 1, grid_idx: 0, sheen: v };
                        continue;
                    }
                    let sheen = ((0.5 + 0.5 * (2.0 * y_mm.atan2(x_mm) - 0.8).cos()) * 255.0) as u8;
                    if (r - data_in).abs() < 0.3 || (r - data_out).abs() < 0.3 {
                        pixels[idx] = LutPixel { kind: 4, grid_idx: 0, sheen };
                        continue;
                    }
                    let gx = (half + (x_mm / data_out) * half) as isize;
                    let gy = (half - (y_mm / data_out) * half) as isize;
                    if r >= data_in && r <= cov_r && gx >= 0 && gx < size as isize && gy >= 0 && gy < size as isize {
                        pixels[idx] = LutPixel { kind: 3, grid_idx: ((gy as usize) * size + (gx as usize)) as u32, sheen };
                    } else {
                        pixels[idx] = LutPixel { kind: 2, grid_idx: 0, sheen };
                    }
                }
            }
            Self { size, media_type, r_in: s.inner_radius_mm, r_out: s.outer_radius_mm, cov: s.coverage_percent, pixels }
        }

        pub fn render_rgba(&self, tone_grid: &[u8], preview_mode: PreviewMode) -> Vec<u8> {
            let mut rgba = vec![0u8; self.size * self.size * 4];
            let is_cd = self.media_type == DiscMediaType::CdR;
            let binary = preview_mode == PreviewMode::BinaryMask;

            for (i, lp) in self.pixels.iter().enumerate() {
                let p = i * 4;
                match lp.kind {
                    0 => {}
                    1 => {
                        let v = lp.sheen;
                        rgba[p] = v; rgba[p + 1] = v + 6; rgba[p + 2] = v + 12; rgba[p + 3] = 215;
                    }
                    4 => {
                        rgba[p] = 120; rgba[p + 1] = 190; rgba[p + 2] = 255; rgba[p + 3] = 255;
                    }
                    2 => {
                        if binary {
                            rgba[p] = 48; rgba[p + 1] = 38; rgba[p + 2] = 35; rgba[p + 3] = 255;
                        } else {
                            let s = lp.sheen as u32;
                            if is_cd {
                                rgba[p] = (46 + (s * 24) / 255) as u8;
                                rgba[p + 1] = (96 + (s * 24) / 255) as u8;
                                rgba[p + 2] = (115 + (s * 32) / 255) as u8;
                            } else {
                                rgba[p] = (68 + (s * 24) / 255) as u8;
                                rgba[p + 1] = (44 + (s * 24) / 255) as u8;
                                rgba[p + 2] = (112 + (s * 32) / 255) as u8;
                            }
                            rgba[p + 3] = 255;
                        }
                    }
                    _ => {
                        let tone = tone_grid[lp.grid_idx as usize];
                        if binary {
                            rgba[p] = tone; rgba[p + 1] = tone; rgba[p + 2] = tone; rgba[p + 3] = 255;
                        } else {
                            let t = tone as u32;
                            let s = lp.sheen as u32;
                            if is_cd {
                                rgba[p] = (34 + (t * 92) / 255 + (s * 32) / 255).min(255) as u8;
                                rgba[p + 1] = (86 + (t * 104) / 255 + (s * 34) / 255).min(255) as u8;
                                rgba[p + 2] = (112 + (t * 98) / 255 + (s * 30) / 255).min(255) as u8;
                            } else {
                                rgba[p] = (58 + (t * 118) / 255 + (s * 28) / 255).min(255) as u8;
                                rgba[p + 1] = (34 + (t * 102) / 255 + (s * 26) / 255).min(255) as u8;
                                rgba[p + 2] = (108 + (t * 108) / 255 + (s * 36) / 255).min(255) as u8;
                            }
                            rgba[p + 3] = 255;
                        }
                    }
                }
            }
            rgba
        }
    }

    pub fn build_fast_gray_grid(layers: &[ImageLayer], grid_size: usize, s: &RenderSettings) -> Vec<u8> {
        if s.calibration_mode { return build_calibration_pattern(grid_size, s); }
        let gray = composite_layers_grayscale(layers, grid_size, s);
        gray.into_iter().map(|v| v.clamp(0.0, 255.0) as u8).collect()
    }

    pub fn build_tone_grid(layers: &[ImageLayer], grid_size: usize, media_type: DiscMediaType, s: &RenderSettings) -> Vec<u8> {
        if s.calibration_mode { return build_calibration_pattern(grid_size, s); }
        let gray = composite_layers_grayscale(layers, grid_size, s);
        let levels = if media_type == DiscMediaType::CdR && s.cd_four_level { 4 } else { 2 };
        quantize_and_dither(&gray, grid_size, s.dithering, levels)
    }

    pub fn build_calibration_pattern(size: usize, s: &RenderSettings) -> Vec<u8> {
        let mut grid = vec![0u8; size * size];
        let half = (size as f64) * 0.5;
        let (outer_r, inner_r) = (s.outer_radius_mm, s.inner_radius_mm);
        let mid_r = 0.5 * (inner_r + outer_r);
        let mm_per_px = outer_r / half;
        for y in 0..size {
            let y_mm = (half - y as f64) * mm_per_px;
            for x in 0..size {
                let x_mm = (x as f64 - half) * mm_per_px;
                let r = (x_mm * x_mm + y_mm * y_mm).sqrt();
                if r < inner_r || r > outer_r { continue; }
                let mut ang = y_mm.atan2(x_mm).to_degrees();
                if ang < 0.0 { ang += 360.0; }
                let on_ring = (r - (inner_r + 3.0)).abs() < 0.45
                    || (r - mid_r).abs() < 0.45
                    || (r - (outer_r - 3.0)).abs() < 0.45;
                let arc90 = r * (((ang + 45.0) % 90.0 - 45.0).abs().to_radians());
                let arc45 = r * (((ang + 22.5) % 45.0 - 22.5).abs().to_radians());
                let on_marker = (36.0..=46.0).contains(&r) && (4.0..=14.0).contains(&ang);
                if on_ring || arc90 < 1.2 || arc45 < 0.45 || on_marker {
                    grid[y * size + x] = 255;
                }
            }
        }
        grid
    }

    fn composite_layers_grayscale(layers: &[ImageLayer], size: usize, s: &RenderSettings) -> Vec<f32> {
        let mut comp = vec![0.0f32; size * size];
        if layers.is_empty() { return comp; }

        let half = (size as f32) * 0.5;
        let r_in_sq = ((s.inner_radius_mm / s.outer_radius_mm) as f32).powi(2);

        for layer in layers {
            if !layer.visible || layer.opacity <= 0.001 { continue; }
            let src = &layer.photo;
            let sw = src.width as isize;
            let sh = src.height as isize;
            let inv_scale = ((src.width.min(src.height) as f32) / (size as f32)) / layer.scale.max(0.05);
            let rad = -layer.rotation_deg.to_radians();
            let (cos_a, sin_a) = (rad.cos() * inv_scale, rad.sin() * inv_scale);
            let (off_x, off_y) = (layer.offset_x * half, layer.offset_y * half);
            let half_sw = (src.width as f32) * 0.5;
            let half_sh = (src.height as f32) * 0.5;
            let mirror = layer.mirror_horizontal;
            let layer_op = layer.opacity;

            for y in 0..size {
                let ny = (y as f32 - half) / half;
                let ny_sq = ny * ny;
                let dy = (y as f32 - half) - off_y;
                let row_off = y * size;
                for x in 0..size {
                    let nx = (x as f32 - half) / half;
                    let r_sq = nx * nx + ny_sq;
                    if r_sq < r_in_sq || r_sq > 1.0 { continue; }
                    let mut dx = (x as f32 - half) - off_x;
                    if mirror { dx = -dx; }
                    let ix = (dx * cos_a - dy * sin_a + half_sw).floor() as isize;
                    let iy = (dx * sin_a + dy * cos_a + half_sh).floor() as isize;
                    if ix < 0 || ix >= sw || iy < 0 || iy >= sh { continue; }
                    let idx = ((iy as usize) * src.width + (ix as usize)) * 4;
                    let alpha = (src.rgba[idx + 3] as f32 / 255.0) * layer_op;
                    if alpha <= 0.001 { continue; }
                    let lum = (0.2126 * src.rgba[idx] as f32 + 0.7152 * src.rgba[idx + 1] as f32 + 0.0722 * src.rgba[idx + 2] as f32) / 255.0;
                    let dst = &mut comp[row_off + x];
                    *dst = lum * alpha + (*dst) * (1.0 - alpha);
                }
            }
        }

        let brightness = s.brightness / 100.0;
        let contrast = ((100.0 + s.contrast) / 100.0).powi(2);
        let inv_gamma = 1.0 / s.gamma.clamp(0.2, 4.0);
        let invert = s.invert;
        for v in &mut comp {
            let mut lum = ((*v - 0.5) * contrast + 0.5 + brightness).clamp(0.0, 1.0).powf(inv_gamma);
            if invert { lum = 1.0 - lum; }
            *v = lum * 255.0;
        }
        comp
    }

    #[inline]
    fn quantize_val(v: f32, step: f32) -> u8 {
        ((v.clamp(0.0, 255.0) / step).round() * step).clamp(0.0, 255.0) as u8
    }

    fn quantize_and_dither(gray: &[f32], size: usize, mode: DitheringMode, levels: usize) -> Vec<u8> {
        let mut out = vec![0u8; size * size];
        let step = 255.0 / ((levels - 1) as f32);
        match mode {
            DitheringMode::Threshold => { for (d, &v) in out.iter_mut().zip(gray.iter()) { *d = quantize_val(v, step); } return out; }
            DitheringMode::Bayer4x4 => {
                for y in 0..size { for x in 0..size { out[y * size + x] = quantize_val(gray[y * size + x] + ((BAYER_4X4[y & 3][x & 3] + 0.5) / 16.0 - 0.5) * step, step); } }
                return out;
            }
            DitheringMode::FloydSteinberg | DitheringMode::Atkinson => {}
        }
        let mut buf = gray.to_vec();
        let atkinson = mode == DitheringMode::Atkinson;
        let sz = size as isize;
        let add = |b: &mut [f32], x: isize, y: isize, d: f32| { if x >= 0 && x < sz && y >= 0 && y < sz { b[(y as usize) * size + (x as usize)] += d; } };
        for y in 0..size {
            let rev = (y & 1) == 1;
            let dx: isize = if rev { -1 } else { 1 };
            let mut x: isize = if rev { sz - 1 } else { 0 };
            let end: isize = if rev { -1 } else { sz };
            while x != end {
                let idx = y * size + (x as usize);
                let old = buf[idx].clamp(0.0, 255.0);
                let q = quantize_val(old, step);
                out[idx] = q;
                let err = old - (q as f32);
                let yi = y as isize;
                if atkinson {
                    let e = err * (1.0 / 8.0);
                    add(&mut buf, x + dx, yi, e); add(&mut buf, x + 2 * dx, yi, e);
                    add(&mut buf, x - dx, yi + 1, e); add(&mut buf, x, yi + 1, e);
                    add(&mut buf, x + dx, yi + 1, e); add(&mut buf, x, yi + 2, e);
                } else {
                    add(&mut buf, x + dx, yi, err * (7.0 / 16.0));
                    add(&mut buf, x - dx, yi + 1, err * (3.0 / 16.0));
                    add(&mut buf, x, yi + 1, err * (5.0 / 16.0));
                    add(&mut buf, x + dx, yi + 1, err * (1.0 / 16.0));
                }
                x += dx;
            }
        }
        out
    }
}
