use egui::epaint::{CornerRadius, StrokeKind};
use egui::{
    Align2, Area, Color32, Context, CursorIcon, FontId, Id, Order, Pos2, Rect, Sense, Shape,
    Stroke, TextureId, Ui, Vec2,
};

use crate::sims::{HudMetadata, PresetMeta, SimTheme, Simulation};
use crate::ui::HudAction;
use crate::ui::theme::{
    HUD_PAD, INST_BG_HOVER, build_glass_shapes, draw_camera_icon, draw_eye_icon, draw_orbit_icon,
    draw_pause_icon, draw_pill_button, draw_play_icon, draw_reset_icon, draw_swap_icon,
    measure_pill_button_width, semibold_family, tracked_job, with_alpha,
};

fn measure_preset_row_width(ui: &Ui, presets: &[PresetMeta], pad_x: f32, gap: f32) -> f32 {
    let font = FontId::new(11.5, semibold_family());
    let k_w = 16.0_f32;
    let mut total = 0.0_f32;
    for (idx, preset) in presets.iter().enumerate() {
        let label_g = ui.painter().layout_job(tracked_job(
            preset.short_label,
            font.clone(),
            Color32::PLACEHOLDER,
            0.0,
        ));
        total += pad_x + k_w + 5.0 + label_g.size().x + pad_x;
        if idx > 0 {
            total += gap;
        }
    }
    total
}

#[allow(clippy::too_many_arguments)]
fn measure_transport_row_width(
    ui: &Ui,
    meta: &HudMetadata,
    paused: bool,
    pad_x: f32,
    aux_pad_x: f32,
    gap: f32,
    show_cinema: bool,
    show_tour: bool,
) -> f32 {
    let mut widths = Vec::with_capacity(8);
    widths.push(measure_pill_button_width(
        ui,
        if paused { "Resume" } else { "Pause" },
        false,
        pad_x,
        true,
        None,
    ));
    if let Some(sp) = &meta.special_action {
        widths.push(measure_pill_button_width(
            ui,
            sp.label,
            false,
            pad_x,
            true,
            Some(sp.key_hint),
        ));
    }
    widths.push(measure_pill_button_width(
        ui,
        meta.orbit_toggle_label,
        false,
        pad_x,
        true,
        Some("O"),
    ));
    widths.push(measure_pill_button_width(
        ui,
        "Reset",
        false,
        pad_x,
        true,
        Some("R"),
    ));
    widths.push(measure_pill_button_width(
        ui,
        "PNG",
        false,
        pad_x,
        true,
        Some("P"),
    ));
    if show_cinema {
        widths.push(measure_pill_button_width(
            ui, "Cinema", false, aux_pad_x, false, None,
        ));
    }
    if show_tour {
        widths.push(measure_pill_button_width(
            ui,
            "Tour",
            false,
            aux_pad_x,
            false,
            Some("I"),
        ));
    }
    widths.push(measure_pill_button_width(
        ui,
        "Hide",
        false,
        pad_x,
        true,
        Some("H"),
    ));
    let n = widths.len();
    widths.into_iter().sum::<f32>() + gap * n.saturating_sub(1) as f32
}

#[allow(clippy::too_many_arguments)]
fn draw_preset_buttons(
    ui: &mut Ui,
    presets: &[PresetMeta],
    active_preset: Option<usize>,
    pad_x: f32,
    theme: &SimTheme,
    actions: &mut Vec<HudAction>,
) {
    let k_w = 16.0_f32;
    for (idx, preset) in presets.iter().enumerate() {
        let is_act = active_preset == Some(idx);
        let font = FontId::new(11.5, semibold_family());
        let label_g = ui.painter().layout_job(tracked_job(
            preset.short_label,
            font,
            Color32::PLACEHOLDER,
            0.0,
        ));
        let w = pad_x + k_w + 5.0 + label_g.size().x + pad_x;
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 30.0), Sense::click());
        if resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }

        let (fill, border, text_c) = if is_act {
            (
                with_alpha(theme.accent, 34),
                theme.accent_border,
                theme.accent_bright,
            )
        } else if resp.hovered() {
            (
                INST_BG_HOVER,
                Color32::from_rgba_unmultiplied(235, 240, 248, 36),
                theme.text_primary,
            )
        } else {
            (
                Color32::TRANSPARENT,
                Color32::TRANSPARENT,
                theme.text_secondary,
            )
        };

        ui.painter().rect(
            rect,
            CornerRadius::same(15),
            fill,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );

        if is_act && rect.width() > 20.0 {
            let pad = 10.0_f32.min(rect.width() * 0.3);
            ui.painter().line_segment(
                [
                    Pos2::new(rect.left() + pad, rect.top() + 1.5),
                    Pos2::new(rect.right() - pad, rect.top() + 1.5),
                ],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 110)),
            );
        }

        let k_rect = Rect::from_center_size(
            Pos2::new(rect.left() + pad_x + k_w * 0.5, rect.center().y),
            Vec2::new(k_w, 16.0),
        );
        ui.painter().rect(
            k_rect,
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(235, 240, 248, 12),
            Stroke::new(
                1.0,
                if is_act {
                    with_alpha(theme.accent, 110)
                } else {
                    Color32::from_rgba_unmultiplied(235, 240, 248, 36)
                },
            ),
            StrokeKind::Inside,
        );
        let k_g = ui.painter().layout_job(tracked_job(
            preset.hotkey,
            FontId::monospace(10.0),
            if is_act {
                theme.accent_bright
            } else {
                theme.text_muted
            },
            0.0,
        ));
        ui.painter().galley(
            Pos2::new(
                k_rect.center().x - k_g.size().x * 0.5,
                k_rect.center().y - k_g.size().y * 0.5,
            ),
            k_g,
            theme.text_muted,
        );

        ui.painter().galley_with_override_text_color(
            Pos2::new(
                k_rect.right() + 5.0,
                rect.center().y - label_g.size().y * 0.5,
            ),
            label_g,
            text_c,
        );

        if resp.clicked() {
            actions.push(HudAction::SelectPreset(idx));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_transport_buttons(
    ui: &mut Ui,
    meta: &HudMetadata,
    paused: bool,
    auto_orbit: bool,
    tour_open: bool,
    cinema_capture_active: bool,
    pad_x: f32,
    aux_pad_x: f32,
    show_cinema: bool,
    show_tour: bool,
    theme: &SimTheme,
    actions: &mut Vec<HudAction>,
) {
    let play_resp = draw_pill_button(
        ui,
        if paused { "Resume" } else { "Pause" },
        paused,
        false,
        theme,
        30.0,
        pad_x,
        Some(&|p, c, col| {
            if paused {
                draw_play_icon(p, c, col);
            } else {
                draw_pause_icon(p, c, col);
            }
        }),
        None,
    );
    if play_resp.clicked() {
        actions.push(HudAction::TogglePause);
    }

    if let Some(sp) = &meta.special_action
        && draw_pill_button(
            ui,
            sp.label,
            sp.active,
            false,
            theme,
            30.0,
            pad_x,
            Some(&draw_swap_icon),
            Some(sp.key_hint),
        )
        .clicked()
    {
        actions.push(HudAction::TriggerSpecial);
    }

    if draw_pill_button(
        ui,
        meta.orbit_toggle_label,
        auto_orbit,
        false,
        theme,
        30.0,
        pad_x,
        Some(&draw_orbit_icon),
        Some("O"),
    )
    .clicked()
    {
        actions.push(HudAction::ToggleAutoOrbit);
    }

    if draw_pill_button(
        ui,
        "Reset",
        false,
        false,
        theme,
        30.0,
        pad_x,
        Some(&draw_reset_icon),
        Some("R"),
    )
    .clicked()
    {
        actions.push(HudAction::ResetCamera);
    }

    if draw_pill_button(
        ui,
        "PNG",
        false,
        false,
        theme,
        30.0,
        pad_x,
        Some(&draw_camera_icon),
        Some("P"),
    )
    .clicked()
    {
        actions.push(HudAction::CapturePng);
    }

    if show_cinema
        && draw_pill_button(
            ui,
            "Cinema",
            cinema_capture_active,
            false,
            theme,
            30.0,
            aux_pad_x,
            None,
            None,
        )
        .clicked()
    {
        actions.push(HudAction::ToggleCinemaCapture);
    }

    if show_tour
        && draw_pill_button(
            ui,
            "Tour",
            tour_open,
            false,
            theme,
            30.0,
            aux_pad_x,
            None,
            Some("I"),
        )
        .clicked()
    {
        actions.push(HudAction::TogglePhysicsTour);
    }

    if draw_pill_button(
        ui,
        "Hide",
        false,
        false,
        theme,
        30.0,
        pad_x,
        Some(&|p, c, col| draw_eye_icon(p, c, col, true)),
        Some("H"),
    )
    .clicked()
    {
        actions.push(HudAction::ToggleHud);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_bottom_dock(
    ctx: &Context,
    sim: &dyn Simulation,
    meta: &HudMetadata,
    tour_open: bool,
    cinema_capture_active: bool,
    theme: &SimTheme,
    screen_size: Vec2,
    glass_tex_id: Option<TextureId>,
    actions: &mut Vec<HudAction>,
) {
    let presets = sim.presets();
    let active_preset = sim.active_preset_index();
    let paused = sim.paused();
    let auto_orbit = sim.auto_orbit();
    let max_w = (screen_size.x - 2.0 * HUD_PAD).max(320.0);

    Area::new(Id::unique("hud_bottom_dock"))
        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -HUD_PAD))
        .order(Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            let bg_slot = ui.painter().add(Shape::Noop);
            let show_cinema_single = screen_size.x >= 1060.0;
            let show_tour_single = screen_size.x >= 1180.0;
            let single_presets_w = measure_preset_row_width(ui, presets, 9.0, 4.0);
            let single_transport_w = measure_transport_row_width(
                ui,
                meta,
                paused,
                9.0,
                8.0,
                4.0,
                show_cinema_single,
                show_tour_single,
            );
            let single_total_w = 16.0 + single_presets_w + 15.0 + single_transport_w;
            let wrapped = single_total_w > max_w;

            let dock = egui::Frame::NONE
                .inner_margin(egui::Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    if !wrapped {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 0.0);
                        ui.horizontal_centered(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(4.0, 0.0);
                            draw_preset_buttons(ui, presets, active_preset, 9.0, theme, actions);

                            // Divider
                            ui.add_space(3.0);
                            let (div_r, _) =
                                ui.allocate_exact_size(Vec2::new(1.0, 22.0), Sense::hover());
                            ui.painter().line_segment(
                                [div_r.center_top(), div_r.center_bottom()],
                                Stroke::new(1.0, theme.glass_border),
                            );
                            ui.add_space(3.0);

                            draw_transport_buttons(
                                ui,
                                meta,
                                paused,
                                auto_orbit,
                                tour_open,
                                cinema_capture_active,
                                9.0,
                                8.0,
                                show_cinema_single,
                                show_tour_single,
                                theme,
                                actions,
                            );
                        });
                    } else {
                        let inner_max = (max_w - 16.0).max(280.0);
                        let (mut pad_x, mut aux_pad_x, mut gap) = if max_w < 740.0 {
                            (6.5, 6.0, 3.0)
                        } else {
                            (8.5, 7.5, 4.0)
                        };
                        let mut row1_w = measure_preset_row_width(ui, presets, pad_x, gap);
                        if row1_w > inner_max {
                            pad_x = 6.0;
                            aux_pad_x = 5.5;
                            gap = 2.5;
                            row1_w = measure_preset_row_width(ui, presets, pad_x, gap);
                        }
                        let mut show_cinema = true;
                        let mut show_tour = true;
                        let mut row2_w = measure_transport_row_width(
                            ui,
                            meta,
                            paused,
                            pad_x,
                            aux_pad_x,
                            gap,
                            show_cinema,
                            show_tour,
                        );
                        if row2_w > inner_max {
                            show_tour = screen_size.x >= 1180.0;
                            show_cinema = screen_size.x >= 1060.0;
                            row2_w = measure_transport_row_width(
                                ui,
                                meta,
                                paused,
                                pad_x,
                                aux_pad_x,
                                gap,
                                show_cinema,
                                show_tour,
                            );
                        }
                        let row_target_w = row1_w.max(row2_w);

                        ui.spacing_mut().item_spacing = Vec2::new(gap, 4.0);
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(gap, 4.0);
                            ui.allocate_ui(Vec2::new(row_target_w, 30.0), |ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(gap, 0.0);
                                ui.horizontal_centered(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(gap, 0.0);
                                    let lead = ((row_target_w - row1_w) * 0.5).max(0.0);
                                    if lead > 0.5 {
                                        ui.add_space(lead);
                                    }
                                    draw_preset_buttons(
                                        ui,
                                        presets,
                                        active_preset,
                                        pad_x,
                                        theme,
                                        actions,
                                    );
                                });
                            });
                            ui.allocate_ui(Vec2::new(row_target_w, 30.0), |ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(gap, 0.0);
                                ui.horizontal_centered(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(gap, 0.0);
                                    let lead = ((row_target_w - row2_w) * 0.5).max(0.0);
                                    if lead > 0.5 {
                                        ui.add_space(lead);
                                    }
                                    draw_transport_buttons(
                                        ui,
                                        meta,
                                        paused,
                                        auto_orbit,
                                        tour_open,
                                        cinema_capture_active,
                                        pad_x,
                                        aux_pad_x,
                                        show_cinema,
                                        show_tour,
                                        theme,
                                        actions,
                                    );
                                });
                            });
                        });
                    }
                });

            ui.painter().set(
                bg_slot,
                build_glass_shapes(
                    dock.response.rect,
                    4.0,
                    screen_size,
                    glass_tex_id,
                    theme.glass_bg,
                    theme.glass_border,
                ),
            );
        });
}

pub(crate) fn draw_bottom_left_hint(ctx: &Context, hint_text: &str, screen_size: Vec2) {
    if screen_size.x < 1440.0 {
        return;
    }
    Area::new(Id::unique("hud_hint"))
        .fixed_pos(Pos2::new(
            HUD_PAD,
            (screen_size.y - HUD_PAD - 64.0).max(16.0),
        ))
        .interactable(false)
        .order(Order::Middle)
        .show(ctx, |ui| {
            let font = FontId::proportional(11.0);
            let galley =
                ui.painter()
                    .layout_job(tracked_job(hint_text, font, Color32::PLACEHOLDER, 0.2));
            let (rect, _) = ui.allocate_exact_size(galley.size(), Sense::hover());
            ui.painter().galley_with_override_text_color(
                rect.min + Vec2::new(0.0, 1.0),
                galley.clone(),
                Color32::from_rgba_unmultiplied(0, 0, 0, 200),
            );
            ui.painter().galley_with_override_text_color(
                rect.min,
                galley,
                Color32::from_rgba_unmultiplied(226, 232, 240, 126),
            );
        });
}
