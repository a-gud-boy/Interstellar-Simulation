mod cards;
mod dossier;

use egui::epaint::{CornerRadius, Mesh};
use egui::{
    Align, Area, Color32, Context, CursorIcon, FontId, Id, Key, Order, Painter, Pos2, Rect, Sense,
    Shape, Stroke, StrokeKind, Ui, Vec2,
};

use crate::assets::previews::PreviewTextureCache;
use crate::sims::SimId;
use crate::sims::registry::{SIM_REGISTRY, SimCategory, SimRegistryEntry};
use crate::ui::theme::{display_family, semibold_family, tracked_job, with_alpha};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CategoryFilter {
    All,
    GeneralRelativity,
    ExoticMetrics,
    Astrophysics,
    SpecialRelativity,
}

impl CategoryFilter {
    pub const ALL: [CategoryFilter; 5] = [
        CategoryFilter::All,
        CategoryFilter::GeneralRelativity,
        CategoryFilter::ExoticMetrics,
        CategoryFilter::Astrophysics,
        CategoryFilter::SpecialRelativity,
    ];

    pub fn label(self) -> &'static str {
        match self {
            CategoryFilter::All => "All engines",
            CategoryFilter::GeneralRelativity => "General relativity",
            CategoryFilter::ExoticMetrics => "Exotic metrics",
            CategoryFilter::Astrophysics => "Astrophysics",
            CategoryFilter::SpecialRelativity => "Special relativity",
        }
    }

    pub fn count(self) -> usize {
        match self {
            CategoryFilter::All => CATALOG.len(),
            _ => CATALOG.iter().filter(|e| e.category == self).count(),
        }
    }
}

pub struct CatalogEntry {
    pub sim: SimId,
    pub category: CategoryFilter,
    pub title: &'static str,
    pub short_title: &'static str,
    pub tagline: &'static str,
    pub description: &'static str,
    pub equation: &'static str,
    pub metric_name: &'static str,
    pub accent: Color32,
    pub accent_bright: Color32,
    pub special_control: &'static str,
    pub specs: [(&'static str, &'static str); 3],
    pub presets: [(&'static str, &'static str); 6],
}

const fn category_from_registry(cat: SimCategory) -> CategoryFilter {
    match cat {
        SimCategory::GeneralRelativity => CategoryFilter::GeneralRelativity,
        SimCategory::ExoticMetrics => CategoryFilter::ExoticMetrics,
        SimCategory::Astrophysics => CategoryFilter::Astrophysics,
        SimCategory::SpecialRelativity => CategoryFilter::SpecialRelativity,
    }
}

const fn entry_from_registry(r: &SimRegistryEntry) -> CatalogEntry {
    CatalogEntry {
        sim: r.id,
        category: category_from_registry(r.category),
        title: r.title,
        short_title: r.short_title,
        tagline: r.tagline,
        description: r.description,
        equation: r.equation,
        metric_name: r.metric_name,
        accent: Color32::from_rgb(r.accent_rgb[0], r.accent_rgb[1], r.accent_rgb[2]),
        accent_bright: Color32::from_rgb(
            r.accent_bright_rgb[0],
            r.accent_bright_rgb[1],
            r.accent_bright_rgb[2],
        ),
        special_control: r.special_control,
        specs: r.specs,
        presets: r.presets,
    }
}

pub const CATALOG: [CatalogEntry; 9] = [
    entry_from_registry(&SIM_REGISTRY[0]),
    entry_from_registry(&SIM_REGISTRY[1]),
    entry_from_registry(&SIM_REGISTRY[2]),
    entry_from_registry(&SIM_REGISTRY[3]),
    entry_from_registry(&SIM_REGISTRY[4]),
    entry_from_registry(&SIM_REGISTRY[5]),
    entry_from_registry(&SIM_REGISTRY[6]),
    entry_from_registry(&SIM_REGISTRY[7]),
    entry_from_registry(&SIM_REGISTRY[8]),
];

pub fn catalog_entry(id: SimId) -> &'static CatalogEntry {
    CATALOG.iter().find(|e| e.sim == id).unwrap_or(&CATALOG[0])
}

pub enum HomeAction {
    LaunchSim { sim: SimId, preset: Option<usize> },
}

pub struct HomeState {
    pub spotlight: SimId,
    pub category: CategoryFilter,
    pub inspect_sim: Option<SimId>,
    pub controls_open: bool,
    pub previews: PreviewTextureCache,
    pub scroll_to_catalog: bool,
}

impl Default for HomeState {
    fn default() -> Self {
        Self {
            spotlight: SimId::Blackhole,
            category: CategoryFilter::All,
            inspect_sim: None,
            controls_open: false,
            previews: PreviewTextureCache::default(),
            scroll_to_catalog: false,
        }
    }
}

pub(super) const BG_VOID: Color32 = Color32::from_rgb(0x08, 0x09, 0x0c);
pub(super) const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xf2, 0xf5, 0xfa);
pub(super) const TEXT_SECONDARY: Color32 = Color32::from_rgb(0xa6, 0xb3, 0xc6);
pub(super) const TEXT_MUTED: Color32 = Color32::from_rgb(0x78, 0x85, 0x9a);
pub(super) const CYAN_GPU: Color32 = Color32::from_rgb(0x38, 0xbd, 0xf8);

#[inline]
pub(super) fn dialog_surface() -> Color32 {
    Color32::from_rgba_unmultiplied(13, 16, 22, 248)
}

#[inline]
pub(super) fn hairline() -> Color32 {
    Color32::from_rgba_unmultiplied(235, 240, 248, 36)
}

#[inline]
pub(super) fn hairline_soft() -> Color32 {
    Color32::from_rgba_unmultiplied(235, 240, 248, 22)
}

pub(super) fn paint_vertical_gradient(painter: &Painter, rect: Rect, stops: &[(f32, Color32)]) {
    if stops.len() < 2 {
        return;
    }
    let mut mesh = Mesh::default();
    let x0 = rect.left();
    let x1 = rect.right();
    for (t, col) in stops {
        let y = rect.top() + rect.height() * t.clamp(0.0, 1.0);
        mesh.colored_vertex(Pos2::new(x0, y), *col);
        mesh.colored_vertex(Pos2::new(x1, y), *col);
    }
    for i in 0..(stops.len() - 1) {
        let base = (i * 2) as u32;
        mesh.add_triangle(base, base + 1, base + 3);
        mesh.add_triangle(base, base + 3, base + 2);
    }
    painter.add(Shape::mesh(mesh));
}

fn draw_brand_mark(painter: &Painter, center: Pos2, accent: Color32, bright: Color32) {
    painter.circle_stroke(center, 8.0, Stroke::new(1.3, with_alpha(accent, 220)));
    let angle = -0.24_f32;
    let (sr, cr) = angle.sin_cos();
    let mut pts = Vec::with_capacity(29);
    for i in 0..=28 {
        let a = (i as f32 / 28.0) * std::f32::consts::TAU;
        let lx = a.cos() * 11.4;
        let ly = a.sin() * 2.9;
        pts.push(Pos2::new(
            center.x + lx * cr - ly * sr,
            center.y + lx * sr + ly * cr,
        ));
    }
    painter.line(pts, Stroke::new(1.25, bright));
    painter.circle_filled(center, 4.4, BG_VOID);
}

fn draw_stage_backdrop(ctx: &Context, state: &mut HomeState, screen: Rect, entry: &CatalogEntry) {
    let painter = ctx.layer_painter(egui::LayerId::background());
    painter.rect_filled(screen, CornerRadius::ZERO, BG_VOID);

    let tex_id = {
        let tex = state.previews.get_or_load_sync(ctx, entry.sim);
        let size = tex.size_vec2();
        (tex.id(), size)
    };
    let img_aspect = if tex_id.1.y > 1.0 {
        tex_id.1.x / tex_id.1.y
    } else {
        16.0 / 9.0
    };
    let screen_aspect = (screen.width() / screen.height().max(1.0)).max(0.1);

    let (cover_w, cover_h) = if screen_aspect >= img_aspect {
        let w = screen.width() * 1.02;
        (w, w / img_aspect)
    } else {
        let h = screen.height() * 1.02;
        (h * img_aspect, h)
    };
    let img_rect = Rect::from_center_size(screen.center(), Vec2::new(cover_w, cover_h));
    painter.image(
        tex_id.0,
        img_rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::from_rgba_unmultiplied(245, 248, 255, 242),
    );

    // Subtle top scrim for borderless header legibility
    paint_vertical_gradient(
        &painter,
        screen,
        &[
            (0.0, Color32::from_rgba_unmultiplied(8, 9, 12, 178)),
            (0.16, Color32::from_rgba_unmultiplied(8, 9, 12, 58)),
            (0.32, Color32::TRANSPARENT),
        ],
    );

    // Horizon vignette for lower-left title, CTA, and optical selector rail
    paint_vertical_gradient(
        &painter,
        screen,
        &[
            (0.42, Color32::TRANSPARENT),
            (0.66, Color32::from_rgba_unmultiplied(8, 9, 12, 118)),
            (0.84, Color32::from_rgba_unmultiplied(8, 9, 12, 224)),
            (1.0, Color32::from_rgba_unmultiplied(8, 9, 12, 248)),
        ],
    );
}

pub(super) fn draw_accent_pill_button(
    ui: &mut Ui,
    label: &str,
    accent: Color32,
    bright: Color32,
    height: f32,
    pad_x: f32,
    font_size: f32,
) -> egui::Response {
    let dark_fg = BG_VOID;
    let g = ui.painter().layout_job(tracked_job(
        label,
        FontId::new(font_size, semibold_family()),
        dark_fg,
        0.15,
    ));
    let w = pad_x * 2.0 + g.size().x;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, height), Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    let fill = if resp.hovered() { bright } else { accent };
    ui.painter()
        .rect_filled(rect, CornerRadius::same(3), fill);
    ui.painter().galley(
        Pos2::new(
            rect.center().x - g.size().x * 0.5,
            rect.center().y - g.size().y * 0.5,
        ),
        g,
        dark_fg,
    );
    resp
}

pub(super) fn draw_glass_pill_button(
    ui: &mut Ui,
    label: &str,
    height: f32,
    pad_x: f32,
    font_size: f32,
    border_override: Option<Color32>,
) -> egui::Response {
    let fg = TEXT_PRIMARY;
    let g = ui.painter().layout_job(tracked_job(
        label,
        FontId::new(font_size, semibold_family()),
        fg,
        0.15,
    ));
    let w = pad_x * 2.0 + g.size().x;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, height), Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    let fill = if resp.hovered() {
        Color32::from_rgba_unmultiplied(24, 29, 40, 224)
    } else {
        Color32::from_rgba_unmultiplied(10, 12, 17, 198)
    };
    let border = border_override.unwrap_or_else(|| {
        if resp.hovered() {
            Color32::from_rgba_unmultiplied(235, 240, 248, 86)
        } else {
            hairline()
        }
    });
    ui.painter().rect(
        rect,
        CornerRadius::same(3),
        fill,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    ui.painter().galley(
        Pos2::new(
            rect.center().x - g.size().x * 0.5,
            rect.center().y - g.size().y * 0.5,
        ),
        g,
        fg,
    );
    resp
}

fn draw_floating_topbar(
    ctx: &Context,
    screen: Rect,
    pad_x: f32,
    state: &mut HomeState,
    active: &CatalogEntry,
) {
    let bar_w = (screen.width() - pad_x * 2.0).max(320.0);
    let bar_h = 46.0;
    let bar_rect = Rect::from_min_size(
        Pos2::new(screen.left() + pad_x, screen.top() + 8.0),
        Vec2::new(bar_w, bar_h),
    );

    Area::new(Id::unique("home_topbar_area"))
        .fixed_pos(bar_rect.min)
        .order(Order::Middle)
        .fade_in(false)
        .interactable(!state.controls_open && state.inspect_sim.is_none())
        .show(ctx, |ui| {
            ui.set_min_size(bar_rect.size());
            ui.set_max_size(bar_rect.size());

            ui.with_layout(egui::Layout::left_to_right(Align::Center), |ui| {
                ui.set_height(bar_h);
                ui.spacing_mut().item_spacing.x = 10.0;

                // Brand lockup
                let (mark_rect, _) =
                    ui.allocate_exact_size(Vec2::new(24.0, 24.0), Sense::hover());
                draw_brand_mark(
                    ui.painter(),
                    mark_rect.center(),
                    active.accent,
                    active.accent_bright,
                );

                ui.label(tracked_job(
                    "Interstellar Observatory",
                    FontId::new(15.5, display_family()),
                    TEXT_PRIMARY,
                    -0.1,
                ));

                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;

                    // Quiet flat architectural Native wgpu readout (no dot)
                    let gpu_label = "Native wgpu";
                    let gpu_font = FontId::new(11.0, semibold_family());
                    let gpu_g = ui
                        .painter()
                        .layout_job(tracked_job(gpu_label, gpu_font, CYAN_GPU, 0.15));
                    let gpu_w = 18.0 + gpu_g.size().x;
                    let (gpu_rect, _) =
                        ui.allocate_exact_size(Vec2::new(gpu_w, 28.0), Sense::hover());
                    ui.painter().rect(
                        gpu_rect,
                        CornerRadius::same(3),
                        Color32::from_rgba_unmultiplied(56, 189, 248, 22),
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(56, 189, 248, 128)),
                        StrokeKind::Inside,
                    );
                    ui.painter().galley(
                        Pos2::new(
                            gpu_rect.center().x - gpu_g.size().x * 0.5,
                            gpu_rect.center().y - gpu_g.size().y * 0.5,
                        ),
                        gpu_g,
                        CYAN_GPU,
                    );

                    if draw_glass_pill_button(ui, "Shortcuts", 28.0, 12.0, 11.5, None).clicked() {
                        state.controls_open = true;
                    }

                    // Borderless domain filter tabs with active bottom underline
                    if screen.width() >= 900.0 {
                        ui.add_space(10.0);
                        for cat in CategoryFilter::ALL.iter().rev() {
                            let is_selected = state.category == *cat;
                            let g = ui.painter().layout_job(tracked_job(
                                cat.label(),
                                FontId::new(
                                    11.5,
                                    if is_selected {
                                        semibold_family()
                                    } else {
                                        egui::FontFamily::Proportional
                                    },
                                ),
                                Color32::PLACEHOLDER,
                                0.05,
                            ));
                            let tab_w = 14.0 + g.size().x;
                            let (t_rect, t_resp) =
                                ui.allocate_exact_size(Vec2::new(tab_w, 28.0), Sense::click());
                            if t_resp.hovered() {
                                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                            }
                            let fg = if is_selected {
                                TEXT_PRIMARY
                            } else if t_resp.hovered() {
                                Color32::from_rgb(0xdc, 0xe3, 0xee)
                            } else {
                                TEXT_SECONDARY
                            };
                            if is_selected {
                                let bar = Rect::from_min_max(
                                    Pos2::new(t_rect.left() + 6.0, t_rect.bottom() - 2.0),
                                    Pos2::new(t_rect.right() - 6.0, t_rect.bottom()),
                                );
                                ui.painter()
                                    .rect_filled(bar, CornerRadius::ZERO, active.accent);
                            }
                            ui.painter().galley_with_override_text_color(
                                Pos2::new(
                                    t_rect.center().x - g.size().x * 0.5,
                                    t_rect.center().y - g.size().y * 0.5,
                                ),
                                g,
                                fg,
                            );
                            if t_resp.clicked() {
                                state.category = *cat;
                                let visible: Vec<&CatalogEntry> = CATALOG
                                    .iter()
                                    .filter(|e| *cat == CategoryFilter::All || e.category == *cat)
                                    .collect();
                                if let Some(first) = visible.first()
                                    && !visible.iter().any(|e| e.sim == state.spotlight)
                                {
                                    state.spotlight = first.sim;
                                }
                            }
                        }
                    }
                });
            });
        });
}

fn draw_mission_brief(
    ctx: &Context,
    screen: Rect,
    pad_x: f32,
    dock_top_y: f32,
    state: &mut HomeState,
    entry: &CatalogEntry,
    action: &mut Option<HomeAction>,
) {
    let brief_w = (screen.width() * 0.48).clamp(380.0, 560.0);
    let est_h = 152.0;
    let brief_y = (dock_top_y - 24.0 - est_h).max(screen.top() + 72.0);

    Area::new(Id::unique("home_mission_brief"))
        .fixed_pos(Pos2::new(screen.left() + pad_x, brief_y))
        .order(Order::Middle)
        .fade_in(false)
        .interactable(!state.controls_open && state.inspect_sim.is_none())
        .show(ctx, |ui| {
            ui.set_max_width(brief_w);
            ui.spacing_mut().item_spacing.y = 8.0;

            ui.label(
                egui::RichText::new(entry.short_title)
                    .size(54.0)
                    .family(display_family())
                    .color(Color32::WHITE),
            );

            ui.label(
                egui::RichText::new(entry.tagline)
                    .size(15.0)
                    .color(Color32::from_rgb(0xc8, 0xd2, 0xe0)),
            );

            ui.add_space(6.0);

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                if draw_accent_pill_button(
                    ui,
                    "Launch simulator  →",
                    entry.accent,
                    entry.accent_bright,
                    38.0,
                    18.0,
                    13.0,
                )
                .clicked()
                {
                    *action = Some(HomeAction::LaunchSim {
                        sim: entry.sim,
                        preset: None,
                    });
                }

                if draw_glass_pill_button(ui, "Presets and dossier", 38.0, 16.0, 12.5, None)
                    .clicked()
                {
                    state.inspect_sim = Some(entry.sim);
                }
            });
        });
}

pub fn draw_homepage(
    ctx: &Context,
    state: &mut HomeState,
    adapter_label: &str,
) -> Option<HomeAction> {
    let mut action: Option<HomeAction> = None;
    let screen = ctx.input(|i| i.content_rect());

    // Ensure spotlight stays valid inside the active category filter
    let filtered_count = state.category.count();
    let visible: Vec<&CatalogEntry> = CATALOG
        .iter()
        .filter(|e| state.category == CategoryFilter::All || e.category == state.category)
        .collect();
    if filtered_count > 0 && !visible.iter().any(|e| e.sim == state.spotlight) {
        state.spotlight = visible[0].sim;
    }

    let active = catalog_entry(state.spotlight);
    state.previews.poll_decoded(ctx);
    state.previews.ensure_async_loading(active.sim, ctx);

    // Handle Escape cleanly for overlays
    if ctx.input(|i| i.key_pressed(Key::Escape)) {
        if state.controls_open {
            state.controls_open = false;
        } else if state.inspect_sim.is_some() {
            state.inspect_sim = None;
        }
    }

    let pad_x = if screen.width() >= 1100.0 { 28.0 } else { 18.0 };
    let rail_h = 46.0;
    let dock_top_y = (screen.bottom() - 20.0 - rail_h).max(screen.top() + 300.0);

    draw_stage_backdrop(ctx, state, screen, active);
    draw_floating_topbar(ctx, screen, pad_x, state, active);
    draw_mission_brief(ctx, screen, pad_x, dock_top_y, state, active, &mut action);
    cards::draw_filmstrip_dock(
        ctx,
        screen,
        pad_x,
        dock_top_y,
        rail_h,
        state,
        &mut action,
    );

    if state.controls_open {
        dossier::draw_controls_modal(ctx, screen, state, active, adapter_label);
    } else if state.inspect_sim.is_some() {
        dossier::draw_dossier_modal(ctx, screen, state, &mut action);
    }

    action
}
