//! Clean-slate v10.0 Calibration Studio UI — minimal clicks, maximum 1:1 accuracy.
//!
//! Workflow:
//!   1 click: enable Step 1 Multi-Hypothesis (±1.2%) or Step 2 Fine (20-band) target -> export & burn
//!   1 click: load disc photo -> automatic rim ellipse detection + instant chiral m=3+9 solve
//!   1 click: apply & save calibration profile

use crate::calibration::multihyp::{
    analyze_calibration_photo, auto_detect_disc, DetectedDisc, PhotoCalReport, RgbImageBuf,
    DISC_PHYSICAL_RADIUS_MM,
};
use crate::calibration::{
    load_calibration_from_path, save_calibration_file, save_calibration_to_path,
};
use crate::models::{CalibrationPatternMode, CalibrationResult, DiscMediaType, RenderSettings};
use eframe::egui;
use std::path::PathBuf;

pub struct CalibrationStudioState {
    pub open: bool,
    photo_path: Option<PathBuf>,
    photo_buf: Option<RgbImageBuf>,
    photo_tex: Option<egui::TextureHandle>,
    detected_disc: Option<DetectedDisc>,
    last_report: Option<PhotoCalReport>,
    last_error: Option<String>,
    show_manual_adjust: bool,
}

impl Default for CalibrationStudioState {
    fn default() -> Self {
        Self {
            open: false,
            photo_path: None,
            photo_buf: None,
            photo_tex: None,
            detected_disc: None,
            last_report: None,
            last_error: None,
            show_manual_adjust: false,
        }
    }
}

impl CalibrationStudioState {
    fn load_and_analyze_photo(
        &mut self,
        ctx: &egui::Context,
        path: PathBuf,
        settings: &RenderSettings,
    ) {
        let img = match image::open(&path) {
            Ok(i) => i.to_rgb8(),
            Err(e) => {
                self.last_error = Some(format!("Не удалось открыть фото: {e}"));
                return;
            }
        };
        let (w, h) = img.dimensions();
        let buf = RgbImageBuf {
            width: w as usize,
            height: h as usize,
            rgb: img.into_raw(),
        };

        // Build downscaled preview texture (max 640 px) for fast responsive UI.
        let max_side = 640usize;
        let scale = ((buf.width.max(buf.height) as f64) / (max_side as f64)).max(1.0);
        let pw = ((buf.width as f64) / scale).round().max(1.0) as usize;
        let ph = ((buf.height as f64) / scale).round().max(1.0) as usize;
        let mut rgba = Vec::with_capacity(pw * ph * 4);
        for y in 0..ph {
            let sy = ((y as f64 + 0.5) * scale).min((buf.height - 1) as f64) as usize;
            for x in 0..pw {
                let sx = ((x as f64 + 0.5) * scale).min((buf.width - 1) as f64) as usize;
                let idx = (sy * buf.width + sx) * 3;
                rgba.push(buf.rgb[idx]);
                rgba.push(buf.rgb[idx + 1]);
                rgba.push(buf.rgb[idx + 2]);
                rgba.push(255);
            }
        }
        let color_img = egui::ColorImage::from_rgba_unmultiplied([pw, ph], &rgba);
        self.photo_tex = Some(ctx.load_texture(
            "cal_studio_v10_photo",
            color_img,
            egui::TextureOptions::LINEAR,
        ));

        let disc = auto_detect_disc(&buf);
        self.detected_disc = Some(disc);
        self.photo_path = Some(path);

        match analyze_calibration_photo(&buf, Some(disc), settings) {
            Ok(rep) => {
                self.last_report = Some(rep);
                self.last_error = None;
            }
            Err(err) => {
                self.last_report = None;
                self.last_error = Some(err);
                self.show_manual_adjust = true;
            }
        }
        self.photo_buf = Some(buf);
    }

    fn reanalyze(&mut self, settings: &RenderSettings) {
        let (buf, disc) = match (&self.photo_buf, self.detected_disc) {
            (Some(b), Some(d)) => (b, d),
            _ => return,
        };
        match analyze_calibration_photo(buf, Some(disc), settings) {
            Ok(rep) => {
                self.last_report = Some(rep);
                self.last_error = None;
            }
            Err(err) => {
                self.last_report = None;
                self.last_error = Some(err);
            }
        }
    }

    fn apply_calibration(cal: &CalibrationResult, settings: &mut RenderSettings) -> String {
        settings.inner_radius_mm = cal.inner_radius_mm;
        settings.outer_radius_mm = cal.outer_radius_mm;
        if cal.total_sectors >= 200_000 {
            settings.total_sectors = cal.total_sectors;
            settings.usable_sectors = cal.total_sectors;
        }
        settings.pitch_linear = cal.pitch_linear;
        settings.pitch_quadratic = cal.pitch_quadratic;
        settings.pitch_cubic = cal.pitch_cubic;
        settings.phase_corr_knots = cal.phase_corr_knots.clone();
        let _ = save_calibration_file(cal);
        format!(
            "Калибровка применена: r_in={:.5} мм, r_out={:.5} мм, шаг={:.5} мкм (RMS {:.2}°)",
            cal.inner_radius_mm, cal.outer_radius_mm, cal.pitch_um, cal.residual_rms_deg
        )
    }

    /// Renders the Calibration Studio v10.0 window.
    /// Returns `(settings_changed, optional_status_message)`.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        _media: DiscMediaType,
        settings: &mut RenderSettings,
    ) -> (bool, Option<String>) {
        if !self.open {
            return (false, None);
        }

        let mut open_flag = self.open;
        let mut changed = false;
        let mut status_msg: Option<String> = None;

        egui::Window::new("Студия калибровки v10.0 — Точность 1:1 за минимум кликов")
            .open(&mut open_flag)
            .default_size([920.0, 660.0])
            .resizable(true)
            .show(ctx, |ui| {
                ui.columns(2, |cols| {
                    // LEFT COLUMN: 1-click guided workflow
                    egui::ScrollArea::vertical().id_salt("cal_v10_left").show(&mut cols[0], |ui| {
                        ui.strong("Шаг 1. Выберите мишень для прожига (1 клик)");
                        ui.label(
                            egui::RichText::new(
                                "Мишень Шаг 1 содержит 39 полос с гипотезами шага от -1.2% до +1.2% — \
                                 даже при ошибке ±550 витков нужные полосы гарантированно будут чёткими \
                                 и решат r_in + r_out за ОДИН прожиг.",
                            )
                            .small()
                            .weak(),
                        );
                        ui.add_space(4.0);

                        let is_s1 = settings.calibration_mode
                            && settings.calibration_pattern == CalibrationPatternMode::CoarsePitchSweep;
                        let is_s2 = settings.calibration_mode
                            && settings.calibration_pattern == CalibrationPatternMode::MultiZoneSpokes;
                        let is_s3 = settings.calibration_mode
                            && settings.calibration_pattern == CalibrationPatternMode::VerificationGrid;

                        if ui
                            .selectable_label(
                                is_s1,
                                "🎯 Шаг 1: Мульти-гипотезная мишень (±1.2%, 3×13 полос, 1 прожиг)",
                            )
                            .clicked()
                        {
                            settings.calibration_mode = true;
                            settings.calibration_pattern = CalibrationPatternMode::CoarsePitchSweep;
                            settings.pitch_linear = 0.0;
                            settings.pitch_quadratic = 0.0;
                            settings.pitch_cubic = 0.0;
                            settings.phase_corr_knots.clear();
                            changed = true;
                            if self.photo_buf.is_some() {
                                self.reanalyze(settings);
                            }
                        }

                        if ui
                            .selectable_label(
                                is_s2,
                                "🔬 Шаг 2: Точное уточнение (20 полос, p1/p2/p3 + сплайн)",
                            )
                            .clicked()
                        {
                            settings.calibration_mode = true;
                            settings.calibration_pattern = CalibrationPatternMode::MultiZoneSpokes;
                            changed = true;
                            if self.photo_buf.is_some() {
                                self.reanalyze(settings);
                            }
                        }

                        if ui
                            .selectable_label(
                                is_s3,
                                "✅ Шаг 3: Проверочная 1:1 (крест, кольца 5 мм, стрелка)",
                            )
                            .clicked()
                        {
                            settings.calibration_mode = true;
                            settings.calibration_pattern = CalibrationPatternMode::VerificationGrid;
                            changed = true;
                        }

                        ui.add_space(4.0);
                        if settings.calibration_mode {
                            if ui.button("Выключить режим мишени (вернуться к макету)").clicked() {
                                settings.calibration_mode = false;
                                changed = true;
                            }
                        }

                        ui.add_space(10.0);
                        ui.strong("Шаг 2. Загрузите фото записанного диска");
                        ui.label(
                            egui::RichText::new(
                                "Сфотографируйте записанный диск целиком (можно с небольшим наклоном). \
                                 Программа сама найдёт край диска, исправит наклон/зеркало и рассчитает параметры.",
                            )
                            .small()
                            .weak(),
                        );
                        ui.add_space(4.0);

                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new("📷 Загрузить фото диска → Авто-расчёт")
                                        .strong()
                                        .color(egui::Color32::from_rgb(130, 235, 255)),
                                )
                                .min_size(egui::vec2(380.0, 34.0)),
                            )
                            .clicked()
                        {
                            if let Some(path) = rfd::FileDialog::new()
                                .set_title("Выберите фото калибровочного диска")
                                .add_filter(
                                    "Изображения",
                                    &["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"],
                                )
                                .pick_file()
                            {
                                self.load_and_analyze_photo(ctx, path, settings);
                            }
                        }

                        if let Some(ref p) = self.photo_path {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Файл: {}",
                                    p.file_name().and_then(|s| s.to_str()).unwrap_or("")
                                ))
                                .small()
                                .weak(),
                            );
                        }

                        if let Some(ref err) = self.last_error {
                            ui.add_space(6.0);
                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(err)
                                        .color(egui::Color32::from_rgb(255, 140, 120)),
                                );
                            });
                        }

                        if let Some(ref rep) = self.last_report {
                            ui.add_space(8.0);
                            ui.strong("Шаг 3. Результат расчёта");
                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(&rep.summary_ru)
                                        .color(egui::Color32::from_rgb(140, 240, 170)),
                                );
                                ui.add_space(4.0);
                                ui.label(format!(
                                    "r_in = {:.6} мм   •   r_out = {:.6} мм",
                                    rep.calibration.inner_radius_mm,
                                    rep.calibration.outer_radius_mm
                                ));
                                ui.label(format!(
                                    "Шаг = {:.6} мкм   •   Читаемых полос: {} / {}",
                                    rep.calibration.pitch_um, rep.readable_bands, rep.total_bands
                                ));
                                if rep.calibration.pitch_linear != 0.0
                                    || rep.calibration.pitch_quadratic != 0.0
                                    || rep.calibration.pitch_cubic != 0.0
                                {
                                    ui.label(format!(
                                        "p1={:.3e}, p2={:.3e}, p3={:.3e}  •  узлов сплайна: {}",
                                        rep.calibration.pitch_linear,
                                        rep.calibration.pitch_quadratic,
                                        rep.calibration.pitch_cubic,
                                        rep.calibration.phase_corr_knots.len()
                                    ));
                                }
                            });
                            ui.add_space(6.0);
                            let cal_clone = rep.calibration.clone();
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new(
                                            "✅ Применить калибровку и сохранить профиль",
                                        )
                                        .strong()
                                        .color(egui::Color32::from_rgb(130, 255, 160)),
                                    )
                                    .min_size(egui::vec2(380.0, 36.0)),
                                )
                                .clicked()
                            {
                                let msg = Self::apply_calibration(&cal_clone, settings);
                                status_msg = Some(msg);
                                changed = true;
                            }
                        }

                        // Optional manual rim nudge (collapsed by default)
                        if self.detected_disc.is_some() {
                            ui.add_space(8.0);
                            ui.checkbox(
                                &mut self.show_manual_adjust,
                                "Ручная подправка зелёного контура (если фон сложный)",
                            );
                            if self.show_manual_adjust {
                                if let Some(ref mut disc) = self.detected_disc {
                                    let mut moved = false;
                                    ui.horizontal(|ui| {
                                        ui.label("Центр X/Y:");
                                        moved |= ui
                                            .add(egui::DragValue::new(&mut disc.cx).speed(1.0))
                                            .changed();
                                        moved |= ui
                                            .add(egui::DragValue::new(&mut disc.cy).speed(1.0))
                                            .changed();
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("Полуоси A/B:");
                                        moved |= ui
                                            .add(
                                                egui::DragValue::new(&mut disc.semi_a)
                                                    .speed(1.0)
                                                    .range(40.0..=4000.0),
                                            )
                                            .changed();
                                        moved |= ui
                                            .add(
                                                egui::DragValue::new(&mut disc.semi_b)
                                                    .speed(1.0)
                                                    .range(40.0..=4000.0),
                                            )
                                            .changed();
                                    });
                                    if moved {
                                        disc.tilt_deg = (disc.semi_b / disc.semi_a.max(1.0))
                                            .clamp(0.0, 1.0)
                                            .acos()
                                            .to_degrees();
                                    }
                                }
                                if ui.button("🔄 Пересчитать по обновлённому контуру").clicked() {
                                    self.reanalyze(settings);
                                }
                            }
                        }

                        ui.add_space(12.0);
                        ui.horizontal(|ui| {
                            if ui.button("📂 Загрузить .cfg...").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_title("Импорт файла калибровки")
                                    .add_filter("Профиль калибровки", &["cfg"])
                                    .pick_file()
                                {
                                    if let Some(cal) = load_calibration_from_path(&path) {
                                        status_msg = Some(Self::apply_calibration(&cal, settings));
                                        changed = true;
                                    } else {
                                        self.last_error = Some(
                                            "Не удалось прочитать файл калибровки .cfg.".to_string(),
                                        );
                                    }
                                }
                            }
                            if ui.button("💾 Сохранить .cfg как...").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_title("Экспорт файла калибровки")
                                    .set_file_name("laserdiscart_calibration.cfg")
                                    .add_filter("Профиль калибровки", &["cfg"])
                                    .save_file()
                                {
                                    let cal = CalibrationResult {
                                        drive_model: "LaserDiscArt v10.0 Manual/Studio".to_string(),
                                        rpm: 0.0,
                                        steps_used: 0,
                                        total_sectors: settings.total_sectors,
                                        inner_radius_mm: settings.inner_radius_mm,
                                        outer_radius_mm: settings.outer_radius_mm,
                                        pitch_um: std::f64::consts::PI
                                            * (settings.outer_radius_mm.powi(2)
                                                - settings.inner_radius_mm.powi(2))
                                            / ((settings.total_sectors.max(1) as f64)
                                                * 38_688.0
                                                * settings.channel_bit_length_nm.max(50.0)
                                                * 1e-6)
                                            * 1000.0,
                                        pitch_linear: settings.pitch_linear,
                                        pitch_quadratic: settings.pitch_quadratic,
                                        pitch_cubic: settings.pitch_cubic,
                                        residual_rms_deg: 0.0,
                                        phase_corr_knots: settings.phase_corr_knots.clone(),
                                    };
                                    match save_calibration_to_path(&cal, &path) {
                                        Ok(()) => {
                                            status_msg = Some(format!(
                                                "Профиль сохранён: {}",
                                                path.display()
                                            ));
                                        }
                                        Err(e) => self.last_error = Some(e),
                                    }
                                }
                            }
                        });
                    });

                    // RIGHT COLUMN: Live photo preview with auto-detected disc rim overlay
                    cols[1].vertical(|ui| {
                        ui.strong("Предпросмотр фото и авто-контур диска (120 мм)");
                        if let (Some(ref tex), Some(ref buf)) = (&self.photo_tex, &self.photo_buf) {
                            let avail = ui.available_size();
                            let aspect = (buf.width as f32) / (buf.height.max(1) as f32);
                            let mut draw_w = avail.x.max(240.0);
                            let mut draw_h = draw_w / aspect;
                            if draw_h > avail.y.max(240.0) - 30.0 {
                                draw_h = (avail.y.max(240.0) - 30.0).max(180.0);
                                draw_w = draw_h * aspect;
                            }
                            let (rect, resp) = ui.allocate_exact_size(
                                egui::vec2(draw_w, draw_h),
                                egui::Sense::drag(),
                            );
                            ui.painter().image(
                                tex.id(),
                                rect,
                                egui::Rect::from_min_max(
                                    egui::pos2(0.0, 0.0),
                                    egui::pos2(1.0, 1.0),
                                ),
                                egui::Color32::WHITE,
                            );

                            // Allow dragging the disc center directly on the photo if needed.
                            if resp.dragged() {
                                if let Some(ref mut disc) = self.detected_disc {
                                    let d = resp.drag_delta();
                                    disc.cx += (d.x as f64) * (buf.width as f64 / draw_w as f64);
                                    disc.cy += (d.y as f64) * (buf.height as f64 / draw_h as f64);
                                    self.show_manual_adjust = true;
                                }
                            }

                            if let Some(disc) = self.detected_disc {
                                let sx = draw_w as f64 / buf.width.max(1) as f64;
                                let sy = draw_h as f64 / buf.height.max(1) as f64;
                                let to_screen = |px: f64, py: f64| -> egui::Pos2 {
                                    egui::pos2(
                                        rect.min.x + (px * sx) as f32,
                                        rect.min.y + (py * sy) as f32,
                                    )
                                };

                                // Draw 120 mm outer rim ellipse (bright green)
                                let outer_pts: Vec<egui::Pos2> = disc
                                    .perimeter_points(96)
                                    .into_iter()
                                    .map(|(x, y)| to_screen(x, y))
                                    .collect();
                                ui.painter().add(egui::Shape::closed_line(
                                    outer_pts,
                                    egui::Stroke::new(2.0, egui::Color32::from_rgb(60, 255, 110)),
                                ));

                                // Draw inner & outer data zone rings (cyan dashed visual aid)
                                for r_ring in [settings.inner_radius_mm, settings.outer_radius_mm] {
                                    let ring_pts: Vec<egui::Pos2> = (0..72)
                                        .map(|i| {
                                            let th = std::f64::consts::TAU * (i as f64) / 72.0;
                                            let (x, y) = disc.polar_mm_to_pixel(r_ring, th);
                                            to_screen(x, y)
                                        })
                                        .collect();
                                    ui.painter().add(egui::Shape::closed_line(
                                        ring_pts,
                                        egui::Stroke::new(
                                            1.2,
                                            egui::Color32::from_rgba_unmultiplied(90, 220, 255, 170),
                                        ),
                                    ));
                                }

                                // Center crosshair
                                let c = to_screen(disc.cx, disc.cy);
                                ui.painter().line_segment(
                                    [egui::pos2(c.x - 8.0, c.y), egui::pos2(c.x + 8.0, c.y)],
                                    egui::Stroke::new(1.5, egui::Color32::YELLOW),
                                );
                                ui.painter().line_segment(
                                    [egui::pos2(c.x, c.y - 8.0), egui::pos2(c.x, c.y + 8.0)],
                                    egui::Stroke::new(1.5, egui::Color32::YELLOW),
                                );

                                ui.label(
                                    egui::RichText::new(format!(
                                        "Авто-контур: центр ({:.0}, {:.0}), R={:.0}px (60 мм), наклон {:.1}°, уверенность {:.0}%. Перетащите мышью для сдвига центра.",
                                        disc.cx,
                                        disc.cy,
                                        disc.semi_a,
                                        disc.tilt_deg,
                                        disc.confidence * 100.0
                                    ))
                                    .small()
                                    .weak(),
                                );
                                let _ = DISC_PHYSICAL_RADIUS_MM;
                            }
                        } else {
                            ui.add_space(60.0);
                            ui.centered_and_justified(|ui| {
                                ui.label(
                                    egui::RichText::new(
                                        "Нажмите «Загрузить фото диска → Авто-расчёт» слева.\n\n\
                                         Программа автоматически найдёт диск на фото,\n\
                                         исправит перспективу и рассчитает геометрию 1:1.",
                                    )
                                    .weak(),
                                );
                            });
                        }
                    });
                });
            });

        self.open = open_flag;
        (changed, status_msg)
    }
}
