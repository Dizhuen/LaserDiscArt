#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

pub mod calibration;
mod calibration_studio;
pub mod encoding;
pub mod geometry;
pub mod imaging;
pub mod models;
mod ui;

use eframe::egui;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LaserDiscArt v10.0")
            .with_inner_size([1340.0, 860.0])
            .with_min_inner_size([1060.0, 700.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "LaserDiscArt",
        options,
        Box::new(|cc| Ok(Box::new(ui::LaserDiscApp::new(cc)))),
    )
}
