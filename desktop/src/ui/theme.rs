use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use egui::epaint::{Brush, CornerRadius, RectShape, StrokeKind};
use egui::text::{LayoutJob, TextFormat};
use egui::{
    Color32, Context, CursorIcon, FontData, FontDefinitions, FontFamily, FontId, Painter, Pos2,
    Rect, Sense, Shape, Stroke, TextureId, Ui, Vec2,
};

use crate::sims::SimTheme;

pub(crate) const HUD_PAD: f32 = 16.0;
pub(crate) const DRAWER_WIDTH: f32 = 352.0;

pub(crate) const INST_BG: Color32 = Color32::from_rgba_premultiplied(11, 15, 24, 168);
pub(crate) const INST_BG_ELEVATED: Color32 = Color32::from_rgba_premultiplied(13, 18, 28, 206);
pub(crate) const INST_BG_HOVER: Color32 = Color32::from_rgba_premultiplied(24, 32, 48, 192);
pub(crate) const INST_BORDER: Color32 = Color32::from_rgba_premultiplied(46, 50, 58, 48);
pub(crate) const INST_BORDER_STRONG: Color32 = Color32::from_rgba_premultiplied(78, 84, 96, 82);

pub(crate) type IconPainter<'a> = &'a dyn Fn(&Painter, Pos2, Color32);

fn load_first_font_dedup<P: AsRef<Path>>(
    paths: &[P],
    loaded_by_path: &mut HashMap<PathBuf, String>,
    font_data: &mut std::collections::BTreeMap<String, Arc<FontData>>,
    key_name: &str,
) -> Option<String> {
    for p in paths {
        let path = p.as_ref();
        if !path.exists() {
            continue;
        }
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if let Some(existing_key) = loaded_by_path.get(&canon) {
            return Some(existing_key.clone());
        }
        if let Ok(bytes) = std::fs::read(&canon) {
            font_data.insert(key_name.to_owned(), Arc::new(FontData::from_owned(bytes)));
            loaded_by_path.insert(canon, key_name.to_owned());
            return Some(key_name.to_owned());
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn load_windows_font_dedup(
    names: &[&str],
    loaded_by_path: &mut HashMap<PathBuf, String>,
    font_data: &mut std::collections::BTreeMap<String, Arc<FontData>>,
    key_name: &str,
) -> Option<String> {
    let mut dirs = Vec::with_capacity(2);
    if let Ok(local_app) = std::env::var("LOCALAPPDATA")
        && !local_app.is_empty()
    {
        dirs.push(
            std::path::PathBuf::from(local_app)
                .join("Microsoft")
                .join("Windows")
                .join("Fonts"),
        );
    }
    let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_string());
    dirs.push(std::path::PathBuf::from(windir).join("Fonts"));

    let mut candidates = Vec::with_capacity(names.len() * dirs.len());
    for dir in &dirs {
        for name in names {
            candidates.push(dir.join(name));
        }
    }
    load_first_font_dedup(&candidates, loaded_by_path, font_data, key_name)
}

#[cfg(target_os = "macos")]
fn load_macos_font_dedup(
    names: &[&str],
    loaded_by_path: &mut HashMap<PathBuf, String>,
    font_data: &mut std::collections::BTreeMap<String, Arc<FontData>>,
    key_name: &str,
) -> Option<String> {
    let mut dirs = Vec::with_capacity(4);
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        dirs.push(std::path::PathBuf::from(home).join("Library").join("Fonts"));
    }
    dirs.push(std::path::PathBuf::from("/Library/Fonts"));
    dirs.push(std::path::PathBuf::from("/System/Library/Fonts"));
    dirs.push(std::path::PathBuf::from(
        "/System/Library/Fonts/Supplemental",
    ));

    let mut candidates = Vec::with_capacity(names.len() * dirs.len());
    for dir in &dirs {
        for name in names {
            candidates.push(dir.join(name));
        }
    }
    load_first_font_dedup(&candidates, loaded_by_path, font_data, key_name)
}

pub fn configure_fonts(ctx: &Context) {
    let mut fonts = FontDefinitions::default();
    let mut loaded_by_path: HashMap<PathBuf, String> = HashMap::new();

    fonts.font_data.insert(
        "ibm_plex_regular".to_owned(),
        Arc::new(FontData::from_static(include_bytes!(
            "../../assets/fonts/ibm-plex-sans-400.ttf"
        ))),
    );
    fonts.font_data.insert(
        "ibm_plex_semibold".to_owned(),
        Arc::new(FontData::from_static(include_bytes!(
            "../../assets/fonts/ibm-plex-sans-600.ttf"
        ))),
    );
    fonts.font_data.insert(
        "space_grotesk_bold".to_owned(),
        Arc::new(FontData::from_static(include_bytes!(
            "../../assets/fonts/space-grotesk-700.ttf"
        ))),
    );

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let (sans_fallback, math_fallback) = (
        load_first_font_dedup(
            &[
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            ],
            &mut loaded_by_path,
            &mut fonts.font_data,
            "sys_sans_fallback",
        ),
        load_first_font_dedup(
            &["/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf"],
            &mut loaded_by_path,
            &mut fonts.font_data,
            "sys_math_fallback",
        ),
    );

    #[cfg(target_os = "windows")]
    let (sans_fallback, math_fallback) = (
        load_windows_font_dedup(
            &["segoeui.ttf", "arial.ttf"],
            &mut loaded_by_path,
            &mut fonts.font_data,
            "sys_sans_fallback",
        ),
        load_windows_font_dedup(
            &["seguisym.ttf", "arial.ttf"],
            &mut loaded_by_path,
            &mut fonts.font_data,
            "sys_math_fallback",
        ),
    );

    #[cfg(target_os = "macos")]
    let (sans_fallback, math_fallback) = (
        load_macos_font_dedup(
            &["SFNS.ttf", "Arial.ttf", "HelveticaNeue.ttc"],
            &mut loaded_by_path,
            &mut fonts.font_data,
            "sys_sans_fallback",
        ),
        load_macos_font_dedup(
            &[
                "Apple Symbols.ttf",
                "STIXTwoMath-Regular.otf",
                "STIXGeneral.otf",
                "Arial Unicode.ttf",
            ],
            &mut loaded_by_path,
            &mut fonts.font_data,
            "sys_math_fallback",
        ),
    );

    let mut prop_list = vec!["ibm_plex_regular".to_owned()];
    let mut semi_list = vec!["ibm_plex_semibold".to_owned()];
    let mut display_list = vec![
        "space_grotesk_bold".to_owned(),
        "ibm_plex_semibold".to_owned(),
    ];
    let mut mono_list = vec!["ibm_plex_regular".to_owned()];

    if let Some(k) = sans_fallback {
        prop_list.push(k.clone());
        semi_list.push(k.clone());
        display_list.push(k.clone());
        mono_list.push(k);
    }
    if let Some(k) = math_fallback {
        prop_list.push(k.clone());
        semi_list.push(k.clone());
        display_list.push(k.clone());
        mono_list.push(k);
    }

    if let Some(existing) = fonts.families.get(&FontFamily::Proportional).cloned() {
        prop_list.extend(existing.clone());
        semi_list.extend(existing.clone());
        display_list.extend(existing.clone());
        mono_list.extend(existing);
    }

    fonts.families.insert(FontFamily::Proportional, prop_list);
    fonts
        .families
        .insert(FontFamily::Name("semibold".into()), semi_list);
    fonts
        .families
        .insert(FontFamily::Name("display".into()), display_list);
    fonts.families.insert(FontFamily::Monospace, mono_list);

    ctx.set_fonts(fonts);
}

pub(crate) fn semibold_family() -> FontFamily {
    FontFamily::Name("semibold".into())
}

pub(crate) fn display_family() -> FontFamily {
    FontFamily::Name("display".into())
}

pub(crate) fn with_alpha(c: Color32, a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}

pub(crate) fn paint_top_accent_rule(painter: &Painter, rect: Rect, accent: Color32) {
    let inset_x = (rect.height() * 0.25).clamp(12.0, 24.0);
    if rect.width() <= inset_x * 2.0 + 8.0 {
        return;
    }
    let glint = Rect::from_min_max(
        Pos2::new(rect.left() + inset_x, rect.top() + 1.0),
        Pos2::new(
            rect.right() - inset_x,
            (rect.top() + 2.2).min(rect.bottom()),
        ),
    );
    painter.rect_filled(glint, CornerRadius::same(1), with_alpha(accent, 115));
}

pub(crate) fn build_glass_shapes(
    rect: Rect,
    radius: f32,
    screen_size: Vec2,
    glass_tex_id: Option<TextureId>,
    fill: Color32,
    border: Color32,
) -> Shape {
    // Map legacy compact radii into concentric Liquid Glass geometry
    let resolved_r = if radius <= 5.0 {
        if rect.height() <= 46.0 {
            rect.height() * 0.5
        } else {
            20.0
        }
    } else {
        radius
    };
    let cr = CornerRadius::same(resolved_r.round().clamp(0.0, 255.0) as u8);
    let mut shapes = Vec::with_capacity(6);

    let mut shadow = RectShape::filled(
        rect.translate(Vec2::new(0.0, 10.0)),
        cr,
        Color32::from_black_alpha(128),
    );
    shadow.blur_width = 22.0;
    shapes.push(Shape::Rect(shadow));

    if let Some(tex_id) = glass_tex_id {
        let w = screen_size.x.max(1.0);
        let h = screen_size.y.max(1.0);
        let uv = Rect::from_min_max(
            Pos2::new(
                (rect.min.x / w).clamp(0.0, 1.0),
                (rect.min.y / h).clamp(0.0, 1.0),
            ),
            Pos2::new(
                (rect.max.x / w).clamp(0.0, 1.0),
                (rect.max.y / h).clamp(0.0, 1.0),
            ),
        );
        let mut blur_shape = RectShape::filled(rect, cr, Color32::WHITE);
        blur_shape.brush = Some(Arc::new(Brush {
            fill_texture_id: tex_id,
            uv,
        }));
        shapes.push(Shape::Rect(blur_shape));
    }

    // Smoked obsidian translucent glass body + outer boundary
    shapes.push(Shape::Rect(RectShape::new(
        rect,
        cr,
        fill,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    )));

    // Inner Fresnel specular glass sheen (subtle top luminous rim)
    let inner_rect = rect.shrink(1.0);
    if inner_rect.width() > 4.0 && inner_rect.height() > 4.0 {
        let inner_cr =
            CornerRadius::same((resolved_r - 1.0).max(0.0).round().clamp(0.0, 255.0) as u8);
        shapes.push(Shape::Rect(RectShape::stroke(
            inner_rect,
            inner_cr,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 26)),
            StrokeKind::Inside,
        )));

        let cap_pad = resolved_r.clamp(6.0, inner_rect.width() * 0.35);
        if inner_rect.width() > cap_pad * 2.0 + 4.0 {
            shapes.push(Shape::line_segment(
                [
                    Pos2::new(inner_rect.left() + cap_pad, inner_rect.top() + 0.5),
                    Pos2::new(inner_rect.right() - cap_pad, inner_rect.top() + 0.5),
                ],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 86)),
            ));
        }
    }

    Shape::Vec(shapes)
}

pub(crate) fn paint_glass_panel(
    painter: &Painter,
    rect: Rect,
    radius: f32,
    screen_size: Vec2,
    glass_tex_id: Option<TextureId>,
    fill: Color32,
    border: Color32,
) {
    painter.add(build_glass_shapes(
        rect,
        radius,
        screen_size,
        glass_tex_id,
        fill,
        border,
    ));
}

pub(crate) fn apply_dark_widget_visuals(ui: &mut Ui, theme: &SimTheme) {
    let v = ui.visuals_mut();
    v.dark_mode = true;
    v.panel_fill = INST_BG_ELEVATED;
    v.window_fill = INST_BG_ELEVATED;
    v.window_stroke = Stroke::new(1.0, INST_BORDER_STRONG);
    v.window_corner_radius = CornerRadius::same(16);
    v.popup_shadow.color = Color32::from_black_alpha(140);

    v.widgets.noninteractive.bg_fill = Color32::from_rgba_unmultiplied(16, 22, 34, 210);
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, INST_BORDER_STRONG);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, theme.text_primary);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(12);

    v.widgets.inactive.bg_fill = Color32::from_rgba_unmultiplied(16, 22, 34, 210);
    v.widgets.inactive.weak_bg_fill = Color32::from_rgba_unmultiplied(16, 22, 34, 210);
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, INST_BORDER_STRONG);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, theme.text_primary);
    v.widgets.inactive.corner_radius = CornerRadius::same(12);

    v.widgets.hovered.bg_fill = Color32::from_rgba_unmultiplied(28, 36, 54, 224);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgba_unmultiplied(28, 36, 54, 224);
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, theme.accent_border);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, theme.text_primary);
    v.widgets.hovered.corner_radius = CornerRadius::same(12);

    v.widgets.active.bg_fill = theme.accent_soft;
    v.widgets.active.weak_bg_fill = theme.accent_soft;
    v.widgets.active.bg_stroke = Stroke::new(1.0, theme.accent_border);
    v.widgets.active.fg_stroke = Stroke::new(1.0, theme.accent_bright);
    v.widgets.active.corner_radius = CornerRadius::same(12);

    v.selection.bg_fill = theme.accent_soft;
    v.selection.stroke = Stroke::new(1.0, theme.accent_bright);

    ui.spacing_mut().scroll.bar_width = 4.0;
    ui.spacing_mut().scroll.handle_min_length = 24.0;
}

pub(crate) fn draw_sliders_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.4, color);
    let ys = [center.y - 4.0, center.y, center.y + 4.0];
    let knobs = [center.x - 2.4, center.x + 2.4, center.x - 1.2];
    for (y, kx) in ys.into_iter().zip(knobs) {
        painter.line_segment(
            [Pos2::new(center.x - 5.5, y), Pos2::new(center.x + 5.5, y)],
            stroke,
        );
        painter.circle_filled(Pos2::new(kx, y), 1.6, color);
    }
}

pub(crate) fn draw_help_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.35, color);
    painter.circle_stroke(center, 6.2, stroke);
    let q_galley = painter.layout_job(tracked_job(
        "?",
        FontId::new(10.5, semibold_family()),
        color,
        0.0,
    ));
    painter.galley(
        Pos2::new(
            center.x - q_galley.size().x * 0.5,
            center.y - q_galley.size().y * 0.5,
        ),
        q_galley,
        color,
    );
}

pub(crate) fn draw_eye_icon(painter: &Painter, center: Pos2, color: Color32, slashed: bool) {
    let stroke = Stroke::new(1.35, color);
    let mut top = Vec::with_capacity(9);
    let mut bot = Vec::with_capacity(9);
    for i in 0..=8 {
        let t = i as f32 / 8.0;
        let x = (t - 0.5) * 12.0;
        let arch = (std::f32::consts::PI * t).sin() * 3.6;
        top.push(Pos2::new(center.x + x, center.y - arch));
        bot.push(Pos2::new(center.x + x, center.y + arch));
    }
    painter.line(top, stroke);
    painter.line(bot, stroke);
    painter.circle_stroke(center, 1.8, stroke);
    if slashed {
        painter.line_segment(
            [
                Pos2::new(center.x - 5.2, center.y + 5.2),
                Pos2::new(center.x + 5.2, center.y - 5.2),
            ],
            stroke,
        );
    }
}

pub(crate) fn draw_pause_icon(painter: &Painter, center: Pos2, color: Color32) {
    painter.rect_filled(
        Rect::from_center_size(Pos2::new(center.x - 2.6, center.y), Vec2::new(2.8, 9.5)),
        CornerRadius::same(1),
        color,
    );
    painter.rect_filled(
        Rect::from_center_size(Pos2::new(center.x + 2.6, center.y), Vec2::new(2.8, 9.5)),
        CornerRadius::same(1),
        color,
    );
}

pub(crate) fn draw_play_icon(painter: &Painter, center: Pos2, color: Color32) {
    let pts = vec![
        Pos2::new(center.x - 3.5, center.y - 4.8),
        Pos2::new(center.x + 4.8, center.y),
        Pos2::new(center.x - 3.5, center.y + 4.8),
    ];
    painter.add(Shape::convex_polygon(pts, color, Stroke::NONE));
}

pub(crate) fn draw_swap_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.35, color);
    let y1 = center.y - 2.4;
    let y2 = center.y + 2.4;
    painter.line_segment(
        [Pos2::new(center.x - 5.0, y1), Pos2::new(center.x + 5.0, y1)],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x + 2.4, y1 - 2.2),
            Pos2::new(center.x + 5.0, y1),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x + 2.4, y1 + 2.2),
            Pos2::new(center.x + 5.0, y1),
        ],
        stroke,
    );

    painter.line_segment(
        [Pos2::new(center.x + 5.0, y2), Pos2::new(center.x - 5.0, y2)],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x - 2.4, y2 - 2.2),
            Pos2::new(center.x - 5.0, y2),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x - 2.4, y2 + 2.2),
            Pos2::new(center.x - 5.0, y2),
        ],
        stroke,
    );
}

pub(crate) fn draw_orbit_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.3, color);
    let rot = -22.0_f32.to_radians();
    let (sr, cr) = rot.sin_cos();
    let mut pts = Vec::with_capacity(21);
    for i in 0..=20 {
        let a = (i as f32 / 20.0) * std::f32::consts::TAU;
        let lx = a.cos() * 6.0;
        let ly = a.sin() * 2.6;
        pts.push(Pos2::new(
            center.x + lx * cr - ly * sr,
            center.y + lx * sr + ly * cr,
        ));
    }
    painter.line(pts, stroke);
    painter.circle_filled(center, 2.0, color);
}

pub(crate) fn draw_reset_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.4, color);
    let mut pts = Vec::with_capacity(16);
    let r = 4.6;
    for i in 0..=14 {
        let a = (-155.0_f32 + (i as f32 / 14.0) * 285.0).to_radians();
        pts.push(Pos2::new(center.x + a.cos() * r, center.y + a.sin() * r));
    }
    painter.line(pts, stroke);
    let tip = Pos2::new(center.x - 4.2, center.y - 1.2);
    painter.line_segment([tip, Pos2::new(tip.x, tip.y - 3.2)], stroke);
    painter.line_segment([tip, Pos2::new(tip.x + 3.2, tip.y)], stroke);
}

pub(crate) fn draw_camera_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.3, color);
    painter.rect_stroke(
        Rect::from_center_size(Pos2::new(center.x, center.y + 0.8), Vec2::new(11.5, 8.2)),
        CornerRadius::same(2),
        stroke,
        StrokeKind::Inside,
    );
    painter.line(
        vec![
            Pos2::new(center.x - 2.8, center.y - 3.3),
            Pos2::new(center.x - 1.8, center.y - 5.0),
            Pos2::new(center.x + 1.8, center.y - 5.0),
            Pos2::new(center.x + 2.8, center.y - 3.3),
        ],
        stroke,
    );
    painter.circle_stroke(Pos2::new(center.x, center.y + 0.8), 2.1, stroke);
}

pub(crate) fn draw_close_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.6, color);
    painter.line_segment(
        [
            Pos2::new(center.x - 4.0, center.y - 4.0),
            Pos2::new(center.x + 4.0, center.y + 4.0),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x + 4.0, center.y - 4.0),
            Pos2::new(center.x - 4.0, center.y + 4.0),
        ],
        stroke,
    );
}

pub(crate) fn draw_chevron_icon(painter: &Painter, center: Pos2, color: Color32, open: bool) {
    let stroke = Stroke::new(1.5, color);
    if open {
        painter.line(
            vec![
                Pos2::new(center.x - 3.5, center.y - 1.5),
                Pos2::new(center.x, center.y + 2.0),
                Pos2::new(center.x + 3.5, center.y - 1.5),
            ],
            stroke,
        );
    } else {
        painter.line(
            vec![
                Pos2::new(center.x - 1.5, center.y - 3.5),
                Pos2::new(center.x + 2.0, center.y),
                Pos2::new(center.x - 1.5, center.y + 3.5),
            ],
            stroke,
        );
    }
}

pub(crate) fn draw_chevron_down_icon(painter: &Painter, center: Pos2, color: Color32, open: bool) {
    let stroke = Stroke::new(1.5, color);
    if open {
        painter.line(
            vec![
                Pos2::new(center.x - 3.5, center.y + 1.5),
                Pos2::new(center.x, center.y - 2.0),
                Pos2::new(center.x + 3.5, center.y + 1.5),
            ],
            stroke,
        );
    } else {
        painter.line(
            vec![
                Pos2::new(center.x - 3.5, center.y - 1.5),
                Pos2::new(center.x, center.y + 2.0),
                Pos2::new(center.x + 3.5, center.y - 1.5),
            ],
            stroke,
        );
    }
}

pub(crate) fn draw_home_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.4, color);
    painter.line(
        vec![
            Pos2::new(center.x - 5.5, center.y - 0.5),
            Pos2::new(center.x, center.y - 5.2),
            Pos2::new(center.x + 5.5, center.y - 0.5),
        ],
        stroke,
    );
    painter.line(
        vec![
            Pos2::new(center.x - 4.0, center.y - 1.5),
            Pos2::new(center.x - 4.0, center.y + 4.8),
            Pos2::new(center.x + 4.0, center.y + 4.8),
            Pos2::new(center.x + 4.0, center.y - 1.5),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x - 1.5, center.y + 4.8),
            Pos2::new(center.x - 1.5, center.y + 1.2),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x - 1.5, center.y + 1.2),
            Pos2::new(center.x + 1.5, center.y + 1.2),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x + 1.5, center.y + 1.2),
            Pos2::new(center.x + 1.5, center.y + 4.8),
        ],
        stroke,
    );
}

pub(crate) fn append_math_runs(
    job: &mut LayoutJob,
    text: &str,
    font_id: &FontId,
    color: Color32,
    extra_letter_spacing: f32,
) {
    let mut main_fmt = TextFormat {
        font_id: font_id.clone(),
        extra_letter_spacing,
        color,
        valign: egui::Align::Center,
        ..Default::default()
    };
    let script_size = (font_id.size * 0.74).max(7.2);
    let sub_fmt = TextFormat {
        font_id: FontId::new(script_size, font_id.family.clone()),
        extra_letter_spacing: extra_letter_spacing * 0.6,
        color,
        valign: egui::Align::BOTTOM,
        ..Default::default()
    };
    let sup_fmt = TextFormat {
        font_id: FontId::new(script_size, font_id.family.clone()),
        extra_letter_spacing: extra_letter_spacing * 0.6,
        color,
        valign: egui::Align::TOP,
        ..Default::default()
    };

    let is_script_char = |ch: char| {
        ch.is_alphanumeric()
            || matches!(
                ch,
                '*' | '☉'
                    | '+'
                    | '−'
                    | '-'
                    | 'μ'
                    | 'ν'
                    | 'θ'
                    | 'φ'
                    | 'α'
                    | 'β'
                    | 'γ'
                    | 'κ'
                    | 'ρ'
                    | 'σ'
                    | 'τ'
                    | 'ω'
            )
    };

    let bytes = text.as_bytes();
    let mut i = 0;
    while i < text.len() {
        if bytes[i] == b'_' && i + 1 < text.len() {
            let sub_start = i + 1;
            let first = text[sub_start..].chars().next().unwrap();
            if is_script_char(first) {
                let mut sub_end = sub_start + first.len_utf8();
                while sub_end < text.len() {
                    let ch = text[sub_end..].chars().next().unwrap();
                    if ch.is_alphanumeric() || matches!(ch, '*' | '☉' | 'μ' | 'ν') {
                        sub_end += ch.len_utf8();
                    } else if ch == ','
                        && text[sub_end + 1..]
                            .chars()
                            .next()
                            .is_some_and(|n| n.is_alphanumeric())
                    {
                        sub_end += 1;
                    } else {
                        break;
                    }
                }
                job.append(&text[sub_start..sub_end], 0.0, sub_fmt.clone());
                i = sub_end;
                continue;
            }
        } else if bytes[i] == b'^' && i + 1 < text.len() {
            let sup_start = i + 1;
            if bytes[sup_start] == b'(' {
                if let Some(rel_close) = text[sup_start + 1..].find(')') {
                    let inner_start = sup_start + 1;
                    let inner_end = inner_start + rel_close;
                    if inner_end > inner_start {
                        job.append(&text[inner_start..inner_end], 0.0, sup_fmt.clone());
                        i = inner_end + 1;
                        continue;
                    }
                }
            } else {
                let first = text[sup_start..].chars().next().unwrap();
                if first.is_alphanumeric() || matches!(first, '+' | '-' | '−') {
                    let mut sup_end = sup_start + first.len_utf8();
                    while sup_end < text.len() {
                        let ch = text[sup_end..].chars().next().unwrap();
                        if ch.is_alphanumeric() || matches!(ch, '/' | '-' | '−' | '+') {
                            sup_end += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    job.append(&text[sup_start..sup_end], 0.0, sup_fmt.clone());
                    i = sup_end;
                    continue;
                }
            }
        }

        let ch = text[i..].chars().next().unwrap();
        let next = i + ch.len_utf8();
        main_fmt.valign = egui::Align::Center;
        job.append(&text[i..next], 0.0, main_fmt.clone());
        i = next;
    }
}

pub(crate) fn math_layout_job(
    text: &str,
    font_id: FontId,
    color: Color32,
    extra_letter_spacing: f32,
) -> LayoutJob {
    let mut job = LayoutJob::default();
    job.wrap.max_width = f32::INFINITY;
    append_math_runs(&mut job, text, &font_id, color, extra_letter_spacing);
    job
}

pub(crate) fn tracked_job(
    text: &str,
    font_id: FontId,
    color: Color32,
    extra_letter_spacing: f32,
) -> LayoutJob {
    let mut job = LayoutJob::default();
    job.wrap.max_width = f32::INFINITY;
    job.append(
        text,
        0.0,
        TextFormat {
            font_id,
            extra_letter_spacing,
            color,
            ..Default::default()
        },
    );
    job
}

pub(crate) fn draw_badge(ui: &mut Ui, text: &str, bg: Color32, border: Color32, fg: Color32) {
    let font = FontId::new(10.5, semibold_family());
    let job = tracked_job(text, font, fg, 0.2);
    let galley = ui.painter().layout_job(job);
    let size = Vec2::new(galley.size().x + 16.0, 20.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().rect(
        rect,
        CornerRadius::same(10),
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    let text_pos = Pos2::new(rect.left() + 8.0, rect.center().y - galley.size().y * 0.5);
    ui.painter().galley(text_pos, galley, fg);
}

pub(crate) fn measure_pill_button_width(
    ui: &Ui,
    label: &str,
    warm_dot: bool,
    pad_x: f32,
    has_icon: bool,
    keycap: Option<&str>,
) -> f32 {
    let font = FontId::new(11.5, semibold_family());
    let galley = ui
        .painter()
        .layout_job(tracked_job(label, font, Color32::PLACEHOLDER, 0.15));
    let dot_w = if warm_dot { 11.0 } else { 0.0 };
    let icon_w = if has_icon { 18.0 } else { 0.0 };
    let keycap_w = keycap
        .map(|k| (k.len() as f32 * 6.5 + 8.0).max(16.0) + 5.0)
        .unwrap_or(0.0);
    pad_x * 2.0 + dot_w + icon_w + galley.size().x + keycap_w
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_pill_button(
    ui: &mut Ui,
    label: &str,
    active: bool,
    warm_dot: bool,
    theme: &SimTheme,
    min_height: f32,
    pad_x: f32,
    icon: Option<IconPainter<'_>>,
    keycap: Option<&str>,
) -> egui::Response {
    let font = FontId::new(11.5, semibold_family());
    let galley = ui
        .painter()
        .layout_job(tracked_job(label, font, Color32::PLACEHOLDER, 0.15));

    let dot_w = if warm_dot { 11.0 } else { 0.0 };
    let icon_w = if icon.is_some() { 18.0 } else { 0.0 };
    let keycap_w = keycap
        .map(|k| (k.len() as f32 * 6.5 + 8.0).max(16.0) + 5.0)
        .unwrap_or(0.0);
    let total_w = pad_x * 2.0 + dot_w + icon_w + galley.size().x + keycap_w;

    let (rect, resp) = ui.allocate_exact_size(Vec2::new(total_w, min_height), Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }

    let (fill, border, fg) = if active {
        (
            with_alpha(theme.accent, 34),
            with_alpha(theme.accent, 145),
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

    let cr = CornerRadius::same((min_height * 0.5).round().clamp(8.0, 24.0) as u8);
    ui.painter()
        .rect(rect, cr, fill, Stroke::new(1.0, border), StrokeKind::Inside);

    if active && rect.width() > 20.0 {
        let sheen_pad = (min_height * 0.35).min(rect.width() * 0.3);
        ui.painter().line_segment(
            [
                Pos2::new(rect.left() + sheen_pad, rect.top() + 1.5),
                Pos2::new(rect.right() - sheen_pad, rect.top() + 1.5),
            ],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 110)),
        );
    }

    let mut cursor_x = rect.left() + pad_x;
    let cy = rect.center().y;

    if warm_dot {
        let dot_color = if let Some((warm, _, _)) = theme.warm {
            warm
        } else {
            theme.accent_bright
        };
        ui.painter()
            .circle_filled(Pos2::new(cursor_x + 3.0, cy), 3.0, dot_color);
        cursor_x += dot_w;
    }

    if let Some(draw_fn) = icon {
        draw_fn(ui.painter(), Pos2::new(cursor_x + 6.5, cy), fg);
        cursor_x += icon_w;
    }

    let tw = galley.size().x;
    ui.painter().galley_with_override_text_color(
        Pos2::new(cursor_x, cy - galley.size().y * 0.5),
        galley,
        fg,
    );
    cursor_x += tw;

    if let Some(k) = keycap {
        cursor_x += 5.0;
        let kw = (k.len() as f32 * 6.5 + 8.0).max(16.0);
        let k_rect =
            Rect::from_center_size(Pos2::new(cursor_x + kw * 0.5, cy), Vec2::new(kw, 16.0));
        let k_border = if active {
            with_alpha(theme.accent, 110)
        } else {
            Color32::from_rgba_unmultiplied(235, 240, 248, 36)
        };
        let k_bg = Color32::from_rgba_unmultiplied(235, 240, 248, 12);
        let k_fg = if active {
            theme.accent_bright
        } else {
            theme.text_muted
        };
        ui.painter().rect(
            k_rect,
            CornerRadius::same(2),
            k_bg,
            Stroke::new(1.0, k_border),
            StrokeKind::Inside,
        );
        let k_galley = ui
            .painter()
            .layout_job(tracked_job(k, FontId::monospace(10.0), k_fg, 0.0));
        ui.painter().galley(
            Pos2::new(
                k_rect.center().x - k_galley.size().x * 0.5,
                k_rect.center().y - k_galley.size().y * 0.5,
            ),
            k_galley,
            k_fg,
        );
    }

    resp
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_standalone_glass_pill(
    ui: &mut Ui,
    label: &str,
    active: bool,
    theme: &SimTheme,
    screen_size: Vec2,
    glass_tex_id: Option<TextureId>,
    icon: IconPainter<'_>,
    keycap: Option<&str>,
) -> egui::Response {
    let font = FontId::new(12.0, semibold_family());
    let galley = ui
        .painter()
        .layout_job(tracked_job(label, font, Color32::PLACEHOLDER, 0.2));
    let keycap_w = keycap
        .map(|k| (k.len() as f32 * 6.5 + 8.0).max(16.0) + 6.0)
        .unwrap_or(0.0);
    let w = 12.0 * 2.0 + 20.0 + galley.size().x + keycap_w;
    let h = 34.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }

    let (fill, border, fg) = if active {
        (
            with_alpha(theme.accent, 34),
            theme.accent_border,
            theme.accent_bright,
        )
    } else if resp.hovered() {
        (INST_BG_HOVER, INST_BORDER_STRONG, theme.text_primary)
    } else {
        (INST_BG, INST_BORDER, theme.text_primary)
    };

    paint_glass_panel(
        ui.painter(),
        rect,
        h * 0.5,
        screen_size,
        glass_tex_id,
        fill,
        border,
    );

    let mut x = rect.left() + 12.0;
    let cy = rect.center().y;
    icon(ui.painter(), Pos2::new(x + 7.0, cy), fg);
    x += 20.0;

    let lw = galley.size().x;
    ui.painter().galley_with_override_text_color(
        Pos2::new(x, cy - galley.size().y * 0.5),
        galley,
        fg,
    );
    x += lw;

    if let Some(k) = keycap {
        x += 6.0;
        let kw = (k.len() as f32 * 6.5 + 8.0).max(16.0);
        let k_rect = Rect::from_center_size(Pos2::new(x + kw * 0.5, cy), Vec2::new(kw, 16.0));
        ui.painter().rect(
            k_rect,
            CornerRadius::same(2),
            Color32::from_rgba_unmultiplied(235, 240, 248, 12),
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(235, 240, 248, 36)),
            StrokeKind::Inside,
        );
        let k_galley = ui.painter().layout_job(tracked_job(
            k,
            FontId::monospace(10.0),
            theme.text_muted,
            0.0,
        ));
        ui.painter().galley(
            Pos2::new(
                k_rect.center().x - k_galley.size().x * 0.5,
                k_rect.center().y - k_galley.size().y * 0.5,
            ),
            k_galley,
            theme.text_muted,
        );
    }

    resp
}
