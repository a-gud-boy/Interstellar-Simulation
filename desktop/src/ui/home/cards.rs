use egui::epaint::CornerRadius;
use egui::{
    Area, Color32, Context, CursorIcon, FontId, Id, Order, Pos2, Rect, Sense, Stroke, StrokeKind,
    Vec2,
};

use super::{
    CATALOG, CatalogEntry, CategoryFilter, HomeAction, HomeState, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::ui::theme::{semibold_family, tracked_job, with_alpha};

pub(super) fn draw_filmstrip_dock(
    ctx: &Context,
    screen: Rect,
    pad_x: f32,
    dock_top_y: f32,
    rail_h: f32,
    state: &mut HomeState,
    action: &mut Option<HomeAction>,
) {
    let rail_w = (screen.width() - pad_x * 2.0).max(320.0);
    let filtered: Vec<&CatalogEntry> = CATALOG
        .iter()
        .filter(|e| state.category == CategoryFilter::All || e.category == state.category)
        .collect();
    if filtered.is_empty() {
        return;
    }

    let rail_rect = Rect::from_min_size(
        Pos2::new(screen.left() + pad_x, dock_top_y),
        Vec2::new(rail_w, rail_h),
    );

    Area::new(Id::unique("home_optical_rail"))
        .fixed_pos(rail_rect.min)
        .order(Order::Middle)
        .fade_in(false)
        .interactable(!state.controls_open && state.inspect_sim.is_none())
        .show(ctx, |ui| {
            ui.set_min_size(rail_rect.size());
            ui.set_max_size(rail_rect.size());

            let rail_cr = CornerRadius::same((rail_h * 0.5).round().clamp(12.0, 28.0) as u8);
            ui.painter().rect(
                rail_rect,
                rail_cr,
                Color32::from_rgba_unmultiplied(12, 16, 26, 178),
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 48)),
                StrokeKind::Inside,
            );
            ui.painter().line_segment(
                [
                    Pos2::new(rail_rect.left() + 18.0, rail_rect.top() + 1.0),
                    Pos2::new(rail_rect.right() - 18.0, rail_rect.top() + 1.0),
                ],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 92)),
            );

            let pad = 4.0;
            let inner_w = (rail_w - pad * 2.0).max(100.0);
            let slot_w = inner_w / filtered.len() as f32;
            let pill_cr =
                CornerRadius::same(((rail_h - pad * 2.0) * 0.5).round().clamp(8.0, 24.0) as u8);
            for (idx, item) in filtered.iter().enumerate() {
                let x0 = rail_rect.left() + pad + idx as f32 * slot_w;
                let x1 = if idx + 1 == filtered.len() {
                    rail_rect.right() - pad
                } else {
                    x0 + slot_w
                };
                let slot_rect = Rect::from_min_max(
                    Pos2::new(x0 + 1.0, rail_rect.top() + pad),
                    Pos2::new(x1 - 1.0, rail_rect.bottom() - pad),
                );
                let resp = ui.interact(
                    slot_rect,
                    ui.scope_id().with(("rail_slot", idx)),
                    Sense::click(),
                );
                if resp.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }

                let is_active = item.sim == state.spotlight;
                if is_active {
                    ui.painter().rect(
                        slot_rect,
                        pill_cr,
                        with_alpha(item.accent, 44),
                        Stroke::new(1.0, with_alpha(item.accent, 145)),
                        StrokeKind::Inside,
                    );
                    if slot_rect.width() > 24.0 {
                        ui.painter().line_segment(
                            [
                                Pos2::new(slot_rect.left() + 10.0, slot_rect.top() + 1.5),
                                Pos2::new(slot_rect.right() - 10.0, slot_rect.top() + 1.5),
                            ],
                            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 115)),
                        );
                    }
                } else if resp.hovered() {
                    ui.painter().rect_filled(
                        slot_rect,
                        pill_cr,
                        Color32::from_rgba_unmultiplied(255, 255, 255, 22),
                    );
                }

                let fg = if is_active || resp.hovered() {
                    TEXT_PRIMARY
                } else {
                    TEXT_SECONDARY
                };
                let label = item.sim.switch_label();
                let font = FontId::new(
                    12.5,
                    if is_active {
                        semibold_family()
                    } else {
                        egui::FontFamily::Proportional
                    },
                );
                let g = ui.painter().layout_job(tracked_job(label, font, fg, 0.05));
                ui.painter().galley(
                    Pos2::new(
                        slot_rect.center().x - g.size().x * 0.5,
                        slot_rect.center().y - g.size().y * 0.5,
                    ),
                    g,
                    fg,
                );

                if resp.double_clicked() {
                    *action = Some(HomeAction::LaunchSim {
                        sim: item.sim,
                        preset: None,
                    });
                } else if resp.clicked() {
                    state.spotlight = item.sim;
                }
            }
        });
}
