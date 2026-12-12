use crate::calibration::visual::{
    apply_chirp_u_selection, apply_pitch_sweep_selection, auto_detect_chirp_eye_from_photo,
    auto_trace_vernier_from_photo, fit_disc_homography, solve_visual_phase_correction,
    solve_visual_phase_correction_weighted, ChirpEyeResult, EllipseFit, PhotoTraceResult,
    DISC_PHYSICAL_OUTER_RADIUS_MM,
};
use crate::calibration::{load_calibration_from_path, save_calibration_file, save_calibration_to_path};
use crate::geometry::{eval_phase_spline_deg, SpiralGeometry};
use crate::imaging::SourcePhoto;
use crate::models::{
    CalibrationPatternMode, CalibrationResult, DiscMediaType, DvdDsvMode, RenderSettings,
};
use eframe::egui;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StudioTab {
    Targets,
    VisualMatch,
    PhotoVision,
    SplineAndProfiles,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PhotoClickMode {
    None,
    FitRim5Points,
    PickSpindleCenter,
    ManualSpokePoints,
}

#[derive(Debug, Clone)]
pub struct CalUndoSnapshot {
    pub inner_radius_mm: f64,
    pub outer_radius_mm: f64,
    pub pitch_linear: f64,
    pub pitch_quadratic: f64,
    pub pitch_cubic: f64,
    pub phase_corr_knots: Vec<(f64, f64)>,
    pub label: String,
}

pub struct CalibrationStudioState {
    pub open: bool,
    pub tab: StudioTab,
    pub undo_stack: Vec<CalUndoSnapshot>,
    pub sweep_selected_ring: f64,
    pub visual_clockwise: bool,
    pub visual_full_turns: f64,
    pub visual_deg_u25: f64,
    pub visual_deg_u50: f64,
    pub visual_deg_u75: f64,
    pub visual_deg_u100: f64,
    pub absorb_into_poly: bool,
    pub photo: Option<Arc<SourcePhoto>>,
    pub photo_texture: Option<egui::TextureHandle>,
    pub photo_cx_norm: f64,
    pub photo_cy_norm: f64,
    pub photo_a_norm: f64,
    pub photo_b_norm: f64,
    pub photo_rot_deg: f64,
    click_mode: PhotoClickMode,
    rim_clicks_norm: Vec<(f64, f64)>,
    saved_rim_pts_norm: Vec<(f64, f64)>,
    center_click_norm: Option<(f64, f64)>,
    manual_spoke_clicks_norm: Vec<(f64, f64)>,
    pub last_photo_trace: Option<PhotoTraceResult>,
    pub last_chirp_eye: Option<ChirpEyeResult>,
    pub studio_status: String,
}

impl Default for CalibrationStudioState {
    fn default() -> Self {
        Self {
            open: false,
            tab: StudioTab::PhotoVision,
            undo_stack: Vec::new(),
            sweep_selected_ring: 4.5,
            visual_clockwise: true,
            visual_full_turns: 0.0,
            visual_deg_u25: 10.0,
            visual_deg_u50: 35.0,
            visual_deg_u75: 75.0,
            visual_deg_u100: 130.0,
            absorb_into_poly: true,
            photo: None,
            photo_texture: None,
            photo_cx_norm: 0.5,
            photo_cy_norm: 0.5,
            photo_a_norm: 0.44,
            photo_b_norm: 0.40,
            photo_rot_deg: 0.0,
            click_mode: PhotoClickMode::None,
            rim_clicks_norm: Vec::new(),
            saved_rim_pts_norm: Vec::new(),
            center_click_norm: None,
            manual_spoke_clicks_norm: Vec::new(),
            last_photo_trace: None,
            last_chirp_eye: None,
            studio_status: "v8.0: Прожгите мишень Vernier (2B), сфотографируйте под углом 20-30° и отметьте 5 точек по краю диска.".to_string(),
        }
    }
}

impl CalibrationStudioState {
    fn current_ellipse(&self, w: f64, h: f64) -> EllipseFit {
        if self.saved_rim_pts_norm.len() >= 5 {
            if let Some((cx_n, cy_n)) = self.center_click_norm {
                let rim_px: Vec<(f64, f64)> = self.saved_rim_pts_norm.iter().map(|&(x, y)| (x * w, y * h)).collect();
                if let Some(hom) = fit_disc_homography(&rim_px, Some((cx_n * w, cy_n * h))) {
                    return hom;
                }
            }
        }
        let min_dim = w.min(h).max(1.0);
        EllipseFit::from_affine(
            self.photo_cx_norm * w,
            self.photo_cy_norm * h,
            (self.photo_a_norm * min_dim).max(10.0),
            (self.photo_b_norm * min_dim).max(10.0),
            self.photo_rot_deg.to_radians(),
        )
    }

    fn draw_ellipse_ring(
        p: &egui::Painter,
        rect: egui::Rect,
        w: f64,
        h: f64,
        el: &EllipseFit,
        r_mm: f64,
        stroke: egui::Stroke,
    ) {
        const SEGS: usize = 72;
        let mut pts = Vec::with_capacity(SEGS + 1);
        for i in 0..=SEGS {
            let th = (i as f64) * std::f64::consts::TAU / (SEGS as f64);
            let (px, py) = el.disc_polar_to_photo_px(r_mm, th);
            pts.push(egui::pos2(
                rect.left() + (px / w) as f32 * rect.width(),
                rect.top() + (py / h) as f32 * rect.height(),
            ));
        }
        p.add(egui::Shape::line(pts, stroke));
    }

    fn push_undo(&mut self, s: &RenderSettings, label: &str) {
        self.undo_stack.push(CalUndoSnapshot {
            inner_radius_mm: s.inner_radius_mm,
            outer_radius_mm: s.outer_radius_mm,
            pitch_linear: s.pitch_linear,
            pitch_quadratic: s.pitch_quadratic,
            pitch_cubic: s.pitch_cubic,
            phase_corr_knots: s.phase_corr_knots.clone(),
            label: label.to_string(),
        });
        if self.undo_stack.len() > 20 {
            self.undo_stack.remove(0);
        }
    }

    fn save_current_to_disk(media: DiscMediaType, s: &RenderSettings, tag: &str, rms_deg: f64) {
        let geo = SpiralGeometry::new(media, s);
        let res = CalibrationResult {
            drive_model: tag.to_string(),
            rpm: 0.0,
            steps_used: s.phase_corr_knots.len().max(4),
            total_sectors: s.total_sectors,
            inner_radius_mm: s.inner_radius_mm,
            outer_radius_mm: s.outer_radius_mm,
            pitch_um: geo.avg_pitch_um(),
            pitch_linear: s.pitch_linear,
            pitch_quadratic: s.pitch_quadratic,
            pitch_cubic: s.pitch_cubic,
            residual_rms_deg: rms_deg,
            phase_corr_knots: s.phase_corr_knots.clone(),
        };
        let _ = save_calibration_file(&res);
    }

    fn build_visual_obs_knots(&self) -> Vec<(f64, f64)> {
        let sign = if self.visual_clockwise { 1.0 } else { -1.0 };
        let turns_deg = self.visual_full_turns * 360.0;
        vec![
            (0.0, 0.0),
            (0.25, sign * (self.visual_deg_u25 + turns_deg * 0.25 * 0.25)),
            (0.50, sign * (self.visual_deg_u50 + turns_deg * 0.50 * 0.50)),
            (0.75, sign * (self.visual_deg_u75 + turns_deg * 0.75 * 0.75)),
            (1.00, sign * (self.visual_deg_u100 + turns_deg)),
        ]
    }

    pub fn show(
        &mut self,
        ctx: &egui::Context,
        media: DiscMediaType,
        settings: &mut RenderSettings,
    ) -> (bool, Option<String>) {
        if !self.open {
            return (false, None);
        }
        let mut changed = false;
        let mut out_status: Option<String> = None;
        let mut open_flag = self.open;

        egui::Window::new("Студия калибровки v9.0 (Vernier m=2/8 + Эллипс + LBA-солвер)")
            .open(&mut open_flag)
            .default_size(egui::vec2(780.0, 640.0))
            .resizable(true)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.tab, StudioTab::Targets, "Этап 2: Мишени и Веер");
                    ui.selectable_value(&mut self.tab, StudioTab::VisualMatch, "Этап 3A: По виду диска");
                    ui.selectable_value(&mut self.tab, StudioTab::PhotoVision, "Этап 3B: По фото (Чирп + Vernier v9.0)");
                    ui.selectable_value(&mut self.tab, StudioTab::SplineAndProfiles, "Этапы 4–5: Сплайн и .cfg");
                });
                ui.separator();

                egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
                    StudioTab::Targets => {
                        ui.strong("Быстрый мастер калибровки 1:1 (минимум кликов, v9.0)");
                        ui.label(egui::RichText::new("Если на диске выходят концентрические кольца — жмите «Шаг 1 (Чирп)». Когда лучи уже видны — жмите «Шаг 2 (Vernier)». После фото переходите к своей картинке.").small().weak());
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui.button(egui::RichText::new("⚡ Шаг 1: Чирп-линейка (убрать кольца)").strong()).clicked() {
                                self.push_undo(settings, "До Шага 1 (Чирп)");
                                settings.pitch_linear = 0.0;
                                settings.pitch_quadratic = 0.0;
                                settings.pitch_cubic = 0.0;
                                settings.phase_corr_knots.clear();
                                settings.calibration_mode = true;
                                settings.calibration_pattern = CalibrationPatternMode::CoarsePitchSweep;
                                settings.dvd_dsv_mode = DvdDsvMode::Off;
                                if settings.pitch_sweep_span_pct < 0.20 {
                                    settings.pitch_sweep_span_pct = 0.50;
                                }
                                self.studio_status = "Шаг 1 готов: p1..p3/сплайн сброшены, включена Чирп-линейка v9.0 (±0.50%, DSV Off). Экспортируйте ISO и прожгите диск.".to_string();
                                out_status = Some(self.studio_status.clone());
                                changed = true;
                            }
                            if ui.button(egui::RichText::new("⚡ Шаг 2: Vernier (доводка 1:1)").strong()).clicked() {
                                settings.calibration_mode = true;
                                settings.calibration_pattern = CalibrationPatternMode::MultiZoneSpokes;
                                settings.dvd_dsv_mode = DvdDsvMode::Off;
                                self.studio_status = "Шаг 2 готов: включена мишень Vernier v9.0 (DSV Off). Экспортируйте ISO и прожгите диск.".to_string();
                                out_status = Some(self.studio_status.clone());
                                changed = true;
                            }
                            if ui.button("✓ Выключить мишень (к картинке)").clicked() {
                                settings.calibration_mode = false;
                                self.studio_status = "Режим мишени выключен — можно экспортировать основное изображение 1:1.".to_string();
                                out_status = Some(self.studio_status.clone());
                                changed = true;
                            }
                        });
                        ui.add_space(6.0);
                        ui.strong("Тонкие настройки мишени:");
                        ui.add_space(6.0);
                        for mode in [
                            CalibrationPatternMode::CoarsePitchSweep,
                            CalibrationPatternMode::MultiZoneSpokes,
                            CalibrationPatternMode::VerificationGrid,
                        ] {
                            if ui.radio_value(&mut settings.calibration_pattern, mode, mode.label()).changed() {
                                settings.calibration_mode = true;
                                changed = true;
                            }
                        }
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            if ui.button("Включить мишень + Макс. контраст (DSV Off)").clicked() {
                                settings.calibration_mode = true;
                                settings.dvd_dsv_mode = DvdDsvMode::Off;
                                changed = true;
                                self.studio_status = "Включена калибровочная мишень v8.0 (DSV Off). Экспортируйте ISO и запишите в ImgBurn.".to_string();
                                out_status = Some(self.studio_status.clone());
                            }
                            if ui.checkbox(&mut settings.calibration_mode, "Режим мишени активен").changed() {
                                changed = true;
                            }
                        });
                        ui.add_space(10.0);
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.strong("Этап 2A: Самофокусирующаяся Чирп-линейка шага v9.0 (убирает концентрические кольца!)");
                            ui.label(egui::RichText::new("На диске с Веером найдите кольцо (1 = центр .. 8 = край) с самыми прямыми полосами и выберите его номер:").small().weak());
                            ui.label(egui::RichText::new("Если на диске вместо лучей выходят тонкие концентрические кольца — прожгите эту мишень (сбросив p1..p3/сплайн). В одном радиусе кольца раскроются в 4 чётких «глаза» — программа найдёт его по фото за 1 клик!").small().weak());
                            ui.horizontal(|ui| {
                                ui.label("Диапазон Чирпа (±%):");
                                for &(lbl, val) in &[("±0.20% (±90 вит.)", 0.20), ("±0.50% (±230 вит.)", 0.50), ("±1.20% (±550 вит.)", 1.20)] {
                                    if ui.selectable_label((settings.pitch_sweep_span_pct - val).abs() < 1e-4, lbl).clicked() {
                                        settings.pitch_sweep_span_pct = val;
                                        changed = true;
                                    }
                                }
                            });
                            if ui.button(egui::RichText::new("Сбросить p1..p3/сплайн + Включить Чирп-линейку v9.0 (DSV Off)").strong()).clicked() {
                                self.push_undo(settings, "До сброса под Чирп-линейку");
                                settings.pitch_linear = 0.0;
                                settings.pitch_quadratic = 0.0;
                                settings.pitch_cubic = 0.0;
                                settings.phase_corr_knots.clear();
                                settings.calibration_mode = true;
                                settings.calibration_pattern = CalibrationPatternMode::CoarsePitchSweep;
                                settings.dvd_dsv_mode = DvdDsvMode::Off;
                                if settings.pitch_sweep_span_pct < 0.20 {
                                    settings.pitch_sweep_span_pct = 0.50;
                                }
                                self.studio_status = "Сброшены p1..p3/сплайн и включена Чирп-линейка v9.0 (±0.50%). Экспортируйте ISO, прожгите и сфотографируйте диск!".to_string();
                                out_status = Some(self.studio_status.clone());
                                changed = true;
                            }
                            ui.add(egui::Slider::new(&mut self.sweep_selected_ring, 1.0..=8.0).step_by(0.1).text("Ручная позиция «глаза» (1=центр .. 8=край)"));
                            if ui.button("Применить ручную позицию Чирпа и сохранить").clicked() {
                                self.push_undo(settings, "До Чирп-линейки (2A)");
                                let upd = apply_pitch_sweep_selection(media, settings, self.sweep_selected_ring, settings.pitch_sweep_span_pct);
                                settings.outer_radius_mm = upd.outer_radius_mm;
                                settings.pitch_linear = 0.0;
                                settings.pitch_quadratic = 0.0;
                                settings.pitch_cubic = 0.0;
                                settings.phase_corr_knots.clear();
                                Self::save_current_to_disk(media, settings, "Stage 2A Pitch-Chirp v9.0", 0.0);
                                self.studio_status = upd.summary.clone();
                                out_status = Some(upd.summary);
                                changed = true;
                            }
                        });
                    }

                    StudioTab::VisualMatch => {
                        ui.strong("Этап 3A: Замкнутая визуальная калибровка по виду диска (без фото)");
                        ui.label(egui::RichText::new("Подгоните кривизну лучей слева так, чтобы она повторяла искривление на записанном диске, затем нажмите «Рассчитать и применить коррекцию».").small().weak());
                        ui.add_space(6.0);
                        ui.columns(2, |cols| {
                            cols[0].vertical_centered(|ui| {
                                ui.label(egui::RichText::new("Симуляция видимого искривления диска:").small().strong());
                                let (rect, _) = ui.allocate_exact_size(egui::vec2(260.0, 260.0), egui::Sense::hover());
                                let p = ui.painter_at(rect);
                                let c = rect.center();
                                let r_out = rect.width() * 0.46;
                                let r_in = r_out * (settings.inner_radius_mm / settings.outer_radius_mm).clamp(0.3, 0.55) as f32;
                                p.circle_filled(c, r_out, egui::Color32::from_rgb(38, 28, 64));
                                p.circle_stroke(c, r_out, egui::Stroke::new(1.5, egui::Color32::from_rgb(110, 170, 255)));
                                p.circle_filled(c, r_in, egui::Color32::from_rgb(20, 22, 28));
                                p.circle_stroke(c, r_in, egui::Stroke::new(1.0, egui::Color32::from_rgb(110, 170, 255)));
                                p.circle_filled(c, r_out * 0.14, egui::Color32::from_rgb(12, 13, 16));
                                for u in [0.25_f32, 0.50, 0.75] {
                                    p.circle_stroke(c, r_in + u * (r_out - r_in), egui::Stroke::new(0.7, egui::Color32::from_rgba_unmultiplied(150, 170, 210, 80)));
                                }
                                let obs = self.build_visual_obs_knots();
                                for base_spoke in 0..4 {
                                    let base_ang = (base_spoke as f64) * 90.0;
                                    let mut pts = Vec::with_capacity(41);
                                    for step in 0..=40 {
                                        let u = (step as f64) / 40.0;
                                        let drift = eval_phase_spline_deg(&obs, u);
                                        let ang_rad = (base_ang + drift).to_radians();
                                        let rr = r_in + (u as f32) * (r_out - r_in);
                                        pts.push(egui::pos2(c.x + rr * (ang_rad.cos() as f32), c.y + rr * (ang_rad.sin() as f32)));
                                    }
                                    let color = if base_spoke == 0 { egui::Color32::from_rgb(90, 240, 170) } else { egui::Color32::from_rgb(220, 230, 255) };
                                    p.add(egui::Shape::line(pts, egui::Stroke::new(2.6, color)));
                                }
                            });
                            cols[1].vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Направление:");
                                    ui.radio_value(&mut self.visual_clockwise, true, "По часовой (+)");
                                    ui.radio_value(&mut self.visual_clockwise, false, "Против часовой (-)");
                                });
                                ui.add_space(4.0);
                                ui.add(egui::Slider::new(&mut self.visual_full_turns, 0.0..=15.0).step_by(0.25).text("Полных оборотов"));
                                ui.add(egui::Slider::new(&mut self.visual_deg_u25, -180.0..=180.0).text("Сдвиг 25% радиуса (°)"));
                                ui.add(egui::Slider::new(&mut self.visual_deg_u50, -270.0..=270.0).text("Сдвиг 50% радиуса (°)"));
                                ui.add(egui::Slider::new(&mut self.visual_deg_u75, -360.0..=360.0).text("Сдвиг 75% радиуса (°)"));
                                ui.add(egui::Slider::new(&mut self.visual_deg_u100, -540.0..=540.0).text("Сдвиг у края 100% (°)"));
                                ui.checkbox(&mut self.absorb_into_poly, "Поглотить в полином r_in/r_out/p1..p3 + сплайн");
                                ui.add_space(6.0);
                                ui.horizontal_wrapped(|ui| {
                                    if ui.small_button("Умеренно (+120°)").clicked() {
                                        self.visual_clockwise = true; self.visual_full_turns = 0.0;
                                        self.visual_deg_u25 = 12.0; self.visual_deg_u50 = 38.0; self.visual_deg_u75 = 78.0; self.visual_deg_u100 = 125.0;
                                    }
                                    if ui.small_button("Сильно (+1 оборот)").clicked() {
                                        self.visual_clockwise = true; self.visual_full_turns = 1.0;
                                        self.visual_deg_u25 = 0.0; self.visual_deg_u50 = 0.0; self.visual_deg_u75 = 0.0; self.visual_deg_u100 = 0.0;
                                    }
                                    if ui.small_button("Обнулить").clicked() {
                                        self.visual_full_turns = 0.0;
                                        self.visual_deg_u25 = 0.0; self.visual_deg_u50 = 0.0; self.visual_deg_u75 = 0.0; self.visual_deg_u100 = 0.0;
                                    }
                                });
                                ui.add_space(8.0);
                                if ui.button(egui::RichText::new("Рассчитать и применить коррекцию").strong()).clicked() {
                                    self.push_undo(settings, "До визуальной калибровки (3A)");
                                    let obs = self.build_visual_obs_knots();
                                    match solve_visual_phase_correction(media, settings, &obs, self.absorb_into_poly) {
                                        Ok(upd) => {
                                            settings.inner_radius_mm = upd.inner_radius_mm;
                                            settings.outer_radius_mm = upd.outer_radius_mm;
                                            settings.pitch_linear = upd.pitch_linear;
                                            settings.pitch_quadratic = upd.pitch_quadratic;
                                            settings.pitch_cubic = upd.pitch_cubic;
                                            settings.phase_corr_knots = upd.phase_corr_knots;
                                            Self::save_current_to_disk(media, settings, "Stage 3A Visual Lock v8.0", upd.final_residual_rms_deg);
                                            self.studio_status = upd.summary.clone();
                                            out_status = Some(upd.summary);
                                            changed = true;
                                        }
                                        Err(e) => self.studio_status = e,
                                    }
                                }
                            });
                        });
                    }

                    StudioTab::PhotoVision => {
                        ui.strong("Этап 3B: Калибровка 1:1 по фото диска (Эллипс 60 мм + Vernier m=2/8 + Антиблик)");
                        ui.label(egui::RichText::new("1) Загрузите фото мишени Vernier (можно под углом 20-30°). 2) Кликните 5 точек по внешнему краю диска 120 мм и 1 точку в центр шпинделя (3D-проекция). 3) Нажмите «Авто-поиск Vernier» и «Применить».").small().weak());
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui.button("1. Загрузить фото диска...").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_title("Выберите фото записанного калибровочного диска")
                                    .add_filter("Фото", &["jpg", "jpeg", "png", "bmp", "webp"])
                                    .pick_file()
                                {
                                    if let Ok(img) = image::open(&path) {
                                        let resized = if img.width().max(img.height()) > 1400 {
                                            img.resize(1400, 1400, image::imageops::FilterType::Triangle)
                                        } else { img };
                                        let rgba = resized.to_rgba8();
                                        let (w, h) = rgba.dimensions();
                                        let raw = rgba.into_raw();
                                        let ci = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &raw);
                                        self.photo_texture = Some(ctx.load_texture("cal_photo", ci, egui::TextureOptions::LINEAR));
                                        self.photo = Some(Arc::new(SourcePhoto { width: w as usize, height: h as usize, rgba: raw }));
                                        self.rim_clicks_norm.clear();
                                        self.saved_rim_pts_norm.clear();
                                        self.center_click_norm = None;
                                        self.manual_spoke_clicks_norm.clear();
                                        self.last_photo_trace = None;
                                    self.last_chirp_eye = None;
                                        self.click_mode = PhotoClickMode::FitRim5Points;
                                        self.studio_status = "Фото загружено. Кликните 5 точек по внешнему пластиковому краю диска (120 мм).".to_string();
                                    }
                                }
                            }
                            if ui.selectable_label(self.click_mode == PhotoClickMode::FitRim5Points, format!("2. 5 точек по краю 120мм ({}/5)", self.rim_clicks_norm.len())).clicked() {
                                self.click_mode = if self.click_mode == PhotoClickMode::FitRim5Points { PhotoClickMode::None } else { PhotoClickMode::FitRim5Points };
                                self.rim_clicks_norm.clear();
                            }
                            let center_lbl = if self.center_click_norm.is_some() { "2B. Центр шпинделя (3D ✓)" } else { "2B. Кликнуть центр шпинделя (3D)" };
                            if ui.selectable_label(self.click_mode == PhotoClickMode::PickSpindleCenter, center_lbl).clicked() {
                                self.click_mode = if self.click_mode == PhotoClickMode::PickSpindleCenter { PhotoClickMode::None } else { PhotoClickMode::PickSpindleCenter };
                            }
                            if ui.selectable_label(self.click_mode == PhotoClickMode::ManualSpokePoints, "Ручные клики вдоль луча").clicked() {
                                self.click_mode = if self.click_mode == PhotoClickMode::ManualSpokePoints { PhotoClickMode::None } else { PhotoClickMode::ManualSpokePoints };
                                self.manual_spoke_clicks_norm.clear();
                            }
                        });

                        let tex_id_opt = self.photo_texture.as_ref().map(|t| t.id());
                        let photo_opt = self.photo.clone();
                        if let (Some(tex_id), Some(photo)) = (tex_id_opt, photo_opt) {
                            let pw = photo.width as f64;
                            let ph = photo.height as f64;
                            let aspect = (pw / ph.max(1.0)) as f32;
                            let disp_h = 330.0_f32;
                            let disp_w = (disp_h * aspect).clamp(220.0, 500.0);
                            ui.columns(2, |cols| {
                                let (rect, resp) = cols[0].allocate_exact_size(egui::vec2(disp_w, disp_h), egui::Sense::click());
                                let p = cols[0].painter_at(rect);
                                p.image(tex_id, rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                                if resp.clicked() {
                                    if let Some(pos) = resp.interact_pointer_pos() {
                                        let nx = ((pos.x - rect.left()) / rect.width()) as f64;
                                        let ny = ((pos.y - rect.top()) / rect.height()) as f64;
                                        match self.click_mode {
                                            PhotoClickMode::FitRim5Points => {
                                                self.rim_clicks_norm.push((nx, ny));
                                                if self.rim_clicks_norm.len() >= 5 {
                                                    self.saved_rim_pts_norm = self.rim_clicks_norm.clone();
                                                    let pts_px: Vec<(f64, f64)> = self.saved_rim_pts_norm.iter().map(|&(x, y)| (x * pw, y * ph)).collect();
                                                    let c_px = self.center_click_norm.map(|(x, y)| (x * pw, y * ph));
                                                    if let Some(el) = fit_disc_homography(&pts_px, c_px) {
                                                        let min_dim = pw.min(ph).max(1.0);
                                                        self.photo_cx_norm = (el.cx / pw).clamp(0.05, 0.95);
                                                        self.photo_cy_norm = (el.cy / ph).clamp(0.05, 0.95);
                                                        self.photo_a_norm = (el.a / min_dim).clamp(0.10, 0.80);
                                                        self.photo_b_norm = (el.b / min_dim).clamp(0.10, 0.80);
                                                        self.photo_rot_deg = el.rot_rad.to_degrees();
                                                        self.studio_status = "Край 120 мм задан! Теперь кликните 1 раз в центр отверстия шпинделя (для точной 3D-проекции) или сразу запустите Авто-поиск.".to_string();
                                                    }
                                                    self.rim_clicks_norm.clear();
                                                    self.click_mode = PhotoClickMode::PickSpindleCenter;
                                                }
                                            }
                                            PhotoClickMode::PickSpindleCenter => {
                                                self.center_click_norm = Some((nx, ny));
                                                self.photo_cx_norm = nx.clamp(0.05, 0.95);
                                                self.photo_cy_norm = ny.clamp(0.05, 0.95);
                                                self.click_mode = PhotoClickMode::None;
                                                let el_now = self.current_ellipse(pw, ph);
                                                if settings.calibration_pattern == CalibrationPatternMode::CoarsePitchSweep {
                                                    match auto_detect_chirp_eye_from_photo(&photo, &el_now, settings.inner_radius_mm, settings.outer_radius_mm, settings.pitch_sweep_span_pct) {
                                                        Ok(ch) => {
                                                            self.studio_status = format!("3D-проекция ✓ | {} Нажмите «⚡ Применить»!", ch.summary);
                                                            self.last_chirp_eye = Some(ch);
                                                            self.last_photo_trace = None;
                                                        }
                                                        Err(e) => self.studio_status = e,
                                                    }
                                                } else {
                                                    match auto_trace_vernier_from_photo(&photo, &el_now, settings.inner_radius_mm, settings.outer_radius_mm) {
                                                        Ok(tr) => {
                                                            self.studio_status = format!("3D-проекция ✓ | {} Нажмите «⚡ Применить»!", tr.summary);
                                                            self.last_photo_trace = Some(tr);
                                                            self.last_chirp_eye = None;
                                                        }
                                                        Err(e) => self.studio_status = e,
                                                    }
                                                }
                                            }
                                            PhotoClickMode::ManualSpokePoints => self.manual_spoke_clicks_norm.push((nx, ny)),
                                            PhotoClickMode::None => {}
                                        }
                                    }
                                }

                                let el = self.current_ellipse(pw, ph);
                                // Cyan: 60.0 mm physical rim; Green: outer data edge; Blue: inner data edge; Yellow: 7.5 mm spindle hole
                                Self::draw_ellipse_ring(&p, rect, pw, ph, &el, DISC_PHYSICAL_OUTER_RADIUS_MM, egui::Stroke::new(1.8, egui::Color32::from_rgb(75, 200, 255)));
                                Self::draw_ellipse_ring(&p, rect, pw, ph, &el, settings.outer_radius_mm, egui::Stroke::new(1.2, egui::Color32::from_rgb(90, 235, 140)));
                                Self::draw_ellipse_ring(&p, rect, pw, ph, &el, settings.inner_radius_mm, egui::Stroke::new(1.2, egui::Color32::from_rgb(120, 165, 255)));
                                Self::draw_ellipse_ring(&p, rect, pw, ph, &el, 7.5, egui::Stroke::new(1.2, egui::Color32::from_rgb(255, 210, 90)));
                                if let Some(ref ch) = self.last_chirp_eye {
                                    let r_eye = settings.inner_radius_mm + ch.u_star * (settings.outer_radius_mm - settings.inner_radius_mm).max(1.0);
                                    Self::draw_ellipse_ring(&p, rect, pw, ph, &el, r_eye, egui::Stroke::new(2.4, egui::Color32::from_rgb(255, 80, 220)));
                                }

                                for &(nx, ny) in &self.rim_clicks_norm {
                                    p.circle_filled(egui::pos2(rect.left() + nx as f32 * rect.width(), rect.top() + ny as f32 * rect.height()), 4.5, egui::Color32::YELLOW);
                                }
                                for &(nx, ny) in &self.manual_spoke_clicks_norm {
                                    p.circle_filled(egui::pos2(rect.left() + nx as f32 * rect.width(), rect.top() + ny as f32 * rect.height()), 4.5, egui::Color32::from_rgb(255, 120, 80));
                                }
                                if let Some(ref trace) = self.last_photo_trace {
                                    let base_ang = trace.base_angle_at_u0_deg;
                                    let span_mm = (settings.outer_radius_mm - settings.inner_radius_mm).max(1.0);
                                    let mut pts = Vec::new();
                                    for &(u, drift) in &trace.drift_knots {
                                        let ang = (base_ang + drift).to_radians();
                                        let r_mm = settings.inner_radius_mm + u * span_mm;
                                        let (px, py) = el.disc_polar_to_photo_px(r_mm, ang);
                                        let pt = egui::pos2(rect.left() + (px / pw) as f32 * rect.width(), rect.top() + (py / ph) as f32 * rect.height());
                                        pts.push(pt);
                                        p.circle_filled(pt, 2.8, egui::Color32::from_rgb(80, 255, 160));
                                    }
                                    p.add(egui::Shape::line(pts, egui::Stroke::new(2.2, egui::Color32::from_rgb(80, 255, 160))));
                                }
                                cols[1].vertical(|ui| {
                                    let mut sl_chg = false;
                                    sl_chg |= ui.add(egui::Slider::new(&mut self.photo_cx_norm, 0.05..=0.95).text("Центр X")).changed();
                                    sl_chg |= ui.add(egui::Slider::new(&mut self.photo_cy_norm, 0.05..=0.95).text("Центр Y")).changed();
                                    sl_chg |= ui.add(egui::Slider::new(&mut self.photo_a_norm, 0.10..=0.80).text("Большая полуось a")).changed();
                                    sl_chg |= ui.add(egui::Slider::new(&mut self.photo_b_norm, 0.10..=0.80).text("Малая полуось b")).changed();
                                    sl_chg |= ui.add(egui::Slider::new(&mut self.photo_rot_deg, -90.0..=90.0).text("Поворот эллипса (°)")).changed();
                                    if sl_chg { self.center_click_norm = None; }
                                    ui.add_space(6.0);
                                    if ui.button(egui::RichText::new("3A. Найти «глаз» Чирп-линейки v9.0 (если кольца!)").strong()).clicked() {
                                        match auto_detect_chirp_eye_from_photo(&photo, &el, settings.inner_radius_mm, settings.outer_radius_mm, settings.pitch_sweep_span_pct) {
                                            Ok(ch) => {
                                                self.studio_status = ch.summary.clone();
                                                self.last_chirp_eye = Some(ch);
                                                self.last_photo_trace = None;
                                            }
                                            Err(e) => self.studio_status = e,
                                        }
                                    }
                                    if let Some(ch) = self.last_chirp_eye.clone() {
                                        if ui.button(egui::RichText::new(format!("⚡ Применить Чирп (u*={:.3}, {:+.4}%)", ch.u_star, ch.eps_pct)).strong()).clicked() {
                                            self.push_undo(settings, "До Чирп-линейки по фото (v9.0)");
                                            let upd = apply_chirp_u_selection(media, settings, ch.u_star, settings.pitch_sweep_span_pct);
                                            settings.outer_radius_mm = upd.outer_radius_mm;
                                            settings.pitch_linear = 0.0;
                                            settings.pitch_quadratic = 0.0;
                                            settings.pitch_cubic = 0.0;
                                            settings.phase_corr_knots.clear();
                                            Self::save_current_to_disk(media, settings, "Stage 2A Photo Chirp v9.0", 0.0);
                                            self.studio_status = upd.summary.clone();
                                            out_status = Some(upd.summary);
                                            changed = true;
                                        }
                                    }
                                    ui.add_space(4.0);
                                    if ui.button(egui::RichText::new("3B. Авто-поиск Vernier v9.0 (m=2 + m=8, антиблик)").strong()).clicked() {
                                        match auto_trace_vernier_from_photo(&photo, &el, settings.inner_radius_mm, settings.outer_radius_mm) {
                                            Ok(tr) => { self.studio_status = tr.summary.clone(); self.last_photo_trace = Some(tr); self.last_chirp_eye = None; }
                                            Err(e) => self.studio_status = e,
                                        }
                                    }
                                    if self.manual_spoke_clicks_norm.len() >= 2 {
                                        if ui.button(format!("Применить по {} ручным кликам (с эллипсом)", self.manual_spoke_clicks_norm.len())).clicked() {
                                            let span_mm = (settings.outer_radius_mm - settings.inner_radius_mm).max(1.0);
                                            let mut pts_u_ang: Vec<(f64, f64)> = self.manual_spoke_clicks_norm.iter().map(|&(nx, ny)| {
                                                let (xm, ym) = el.photo_px_to_disc_mm(nx * pw, ny * ph);
                                                let r_mm = (xm * xm + ym * ym).sqrt();
                                                let u = ((r_mm - settings.inner_radius_mm) / span_mm).clamp(0.0, 1.0);
                                                (u, ym.atan2(xm).to_degrees())
                                            }).collect();
                                            pts_u_ang.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                                            let mut unwrapped = vec![pts_u_ang[0]];
                                            for i in 1..pts_u_ang.len() {
                                                let mut d = pts_u_ang[i].1 - unwrapped[i - 1].1;
                                                while d > 180.0 { d -= 360.0; }
                                                while d < -180.0 { d += 360.0; }
                                                unwrapped.push((pts_u_ang[i].0, unwrapped[i - 1].1 + d));
                                            }
                                            self.push_undo(settings, "До ручных кликов по фото (v8.0)");
                                            match solve_visual_phase_correction(media, settings, &unwrapped, self.absorb_into_poly) {
                                                Ok(upd) => {
                                                    settings.inner_radius_mm = upd.inner_radius_mm;
                                                    settings.outer_radius_mm = upd.outer_radius_mm;
                                                    settings.pitch_linear = upd.pitch_linear;
                                                    settings.pitch_quadratic = upd.pitch_quadratic;
                                                    settings.pitch_cubic = upd.pitch_cubic;
                                                    settings.phase_corr_knots = upd.phase_corr_knots;
                                                    Self::save_current_to_disk(media, settings, "Stage 3B Manual Photo v9.0", upd.final_residual_rms_deg);
                                                    self.studio_status = upd.summary.clone();
                                                    out_status = Some(upd.summary);
                                                    changed = true;
                                                }
                                                Err(e) => self.studio_status = e,
                                            }
                                        }
                                    }
                                    if let Some(tr) = self.last_photo_trace.clone() {
                                        ui.add_space(4.0);
                                        if ui.button(egui::RichText::new("⚡ Применить авто-калибровку Vernier v9.0 (1 клик)").strong()).clicked() {
                                            self.push_undo(settings, "До авто-калибровки по фото (v8.0)");
                                            match solve_visual_phase_correction_weighted(media, settings, &tr.weighted_drift_obs, self.absorb_into_poly) {
                                                Ok(upd) => {
                                                    settings.inner_radius_mm = upd.inner_radius_mm;
                                                    settings.outer_radius_mm = upd.outer_radius_mm;
                                                    settings.pitch_linear = upd.pitch_linear;
                                                    settings.pitch_quadratic = upd.pitch_quadratic;
                                                    settings.pitch_cubic = upd.pitch_cubic;
                                                    settings.phase_corr_knots = upd.phase_corr_knots;
                                                    Self::save_current_to_disk(media, settings, "Stage 3B Vernier v9.0", upd.final_residual_rms_deg);
                                                    self.studio_status = upd.summary.clone();
                                                    out_status = Some(upd.summary);
                                                    changed = true;
                                                }
                                                Err(e) => self.studio_status = e,
                                            }
                                        }
                                    }
                                });
                            });
                        }
                    }

                    StudioTab::SplineAndProfiles => {
                        ui.strong("Этапы 4–5: Кривая фазовой коррекции Δθ(u) и обмен .cfg с Android");
                        let (rect, _) = ui.allocate_exact_size(egui::vec2(680.0, 180.0), egui::Sense::hover());
                        let p = ui.painter_at(rect);
                        p.rect_filled(rect, 4.0, egui::Color32::from_rgb(18, 20, 26));
                        p.rect_stroke(rect, 4.0, egui::Stroke::new(1.0, egui::Color32::from_rgb(60, 68, 84)));
                        let mid_y = rect.center().y;
                        p.line_segment([egui::pos2(rect.left(), mid_y), egui::pos2(rect.right(), mid_y)], egui::Stroke::new(1.0, egui::Color32::from_rgb(70, 80, 100)));
                        if !settings.phase_corr_knots.is_empty() {
                            let max_abs = settings.phase_corr_knots.iter().map(|k| k.1.abs()).fold(1.0_f64, f64::max);
                            let mut pts = Vec::with_capacity(81);
                            for i in 0..=80 {
                                let u = (i as f64) / 80.0;
                                let v = eval_phase_spline_deg(&settings.phase_corr_knots, u);
                                pts.push(egui::pos2(rect.left() + (u as f32) * rect.width(), mid_y - ((v / max_abs) as f32) * (rect.height() * 0.42)));
                            }
                            p.add(egui::Shape::line(pts, egui::Stroke::new(2.0, egui::Color32::from_rgb(80, 235, 160))));
                            for &(u, v) in &settings.phase_corr_knots {
                                p.circle_filled(egui::pos2(rect.left() + (u as f32) * rect.width(), mid_y - ((v / max_abs) as f32) * (rect.height() * 0.42)), 3.5, egui::Color32::YELLOW);
                            }
                            ui.label(format!("Активных узлов сплайна: {} (макс. поправка ±{:.2}°)", settings.phase_corr_knots.len(), max_abs));
                        } else {
                            ui.label(egui::RichText::new("Сплайн остатка пуст — вся коррекция полностью поглощена гладкими параметрами r_in/r_out/p1..p3.").small().weak());
                        }
                        ui.add_space(8.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui.add_enabled(!self.undo_stack.is_empty(), egui::Button::new(format!("Откатить шаг (Undo: {})", self.undo_stack.len()))).clicked() {
                                if let Some(prev) = self.undo_stack.pop() {
                                    settings.inner_radius_mm = prev.inner_radius_mm;
                                    settings.outer_radius_mm = prev.outer_radius_mm;
                                    settings.pitch_linear = prev.pitch_linear;
                                    settings.pitch_quadratic = prev.pitch_quadratic;
                                    settings.pitch_cubic = prev.pitch_cubic;
                                    settings.phase_corr_knots = prev.phase_corr_knots;
                                    self.studio_status = format!("Выполнен откат: {}", prev.label);
                                    out_status = Some(self.studio_status.clone());
                                    changed = true;
                                }
                            }
                            if ui.button("Сбросить сплайн фазы").clicked() {
                                self.push_undo(settings, "До сброса сплайна");
                                settings.phase_corr_knots.clear();
                                self.studio_status = "Сплайн фазовой коррекции очищен.".to_string();
                                changed = true;
                            }
                            if ui.button("Экспортировать .cfg (для Android / бэкапа)...").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_title("Сохранить профиль калибровки .cfg")
                                    .set_file_name("laserdiscart_calibration.cfg")
                                    .add_filter("Калибровка LaserDiscArt", &["cfg"])
                                    .save_file()
                                {
                                    let geo = SpiralGeometry::new(media, settings);
                                    let res = CalibrationResult {
                                        drive_model: "LaserDiscArt v9.0 Studio".to_string(),
                                        rpm: 0.0,
                                        steps_used: settings.phase_corr_knots.len().max(4),
                                        total_sectors: settings.total_sectors,
                                        inner_radius_mm: settings.inner_radius_mm,
                                        outer_radius_mm: settings.outer_radius_mm,
                                        pitch_um: geo.avg_pitch_um(),
                                        pitch_linear: settings.pitch_linear,
                                        pitch_quadratic: settings.pitch_quadratic,
                                        pitch_cubic: settings.pitch_cubic,
                                        residual_rms_deg: 0.0,
                                        phase_corr_knots: settings.phase_corr_knots.clone(),
                                    };
                                    match save_calibration_to_path(&path, &res) {
                                        Ok(()) => self.studio_status = format!("Профиль сохранён: {}", path.display()),
                                        Err(e) => self.studio_status = e,
                                    }
                                }
                            }
                            if ui.button("Импортировать .cfg...").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_title("Загрузить профиль калибровки .cfg")
                                    .add_filter("Калибровка LaserDiscArt", &["cfg"])
                                    .pick_file()
                                {
                                    if let Some(cal) = load_calibration_from_path(&path) {
                                        self.push_undo(settings, "До импорта .cfg");
                                        settings.inner_radius_mm = cal.inner_radius_mm;
                                        settings.outer_radius_mm = cal.outer_radius_mm;
                                        if cal.total_sectors >= 200_000 {
                                            settings.total_sectors = cal.total_sectors;
                                            settings.usable_sectors = cal.total_sectors;
                                        }
                                        settings.pitch_linear = cal.pitch_linear;
                                        settings.pitch_quadratic = cal.pitch_quadratic;
                                        settings.pitch_cubic = cal.pitch_cubic;
                                        settings.phase_corr_knots = cal.phase_corr_knots;
                                        self.studio_status = format!("Импортирован профиль: r_in={:.4}, r_out={:.5} мм, узлов сплайна: {}", settings.inner_radius_mm, settings.outer_radius_mm, settings.phase_corr_knots.len());
                                        out_status = Some(self.studio_status.clone());
                                        changed = true;
                                    } else {
                                        self.studio_status = "Не удалось прочитать файл калибровки .cfg".to_string();
                                    }
                                }
                            }
                        });
                    }
                });
                ui.separator();
                ui.label(egui::RichText::new(&self.studio_status).small().color(egui::Color32::from_rgb(130, 225, 160)));
            });
        self.open = open_flag;
        (changed, out_status)
    }
}
