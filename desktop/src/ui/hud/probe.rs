use egui::epaint::CornerRadius;
use egui::{
    Area, Color32, Context, CursorIcon, FontId, Id, LayerId, Order, Pos2, Rect, Sense, Stroke,
    TextureId, Vec2,
};

use crate::renderer::cursor_probe::CursorProbeSnapshot;
use crate::sims::{SimId, SimTheme};
use crate::ui::HudAction;
use crate::ui::theme::{
    HUD_PAD, INST_BG_HOVER, display_family, draw_close_icon, paint_glass_panel,
    paint_top_accent_rule, tracked_job,
};

fn format_temp_k(t: f32) -> String {
    if t <= 50.0 || !t.is_finite() {
        return "—".to_string();
    }
    let rounded = t.round() as i32;
    let s = rounded.abs().to_string();
    let mut out = String::new();
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    let formatted: String = out.chars().rev().collect();
    format!("{formatted} K")
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_cursor_probe_pill(
    ctx: &Context,
    sim_id: SimId,
    snap: &CursorProbeSnapshot,
    cursor_screen_pos: Option<[f32; 2]>,
    theme: &SimTheme,
    screen_size: Vec2,
    glass_tex_id: Option<TextureId>,
    actions: &mut Vec<HudAction>,
) {
    if let Some([cx, cy]) = cursor_screen_pos {
        let p = ctx.layer_painter(LayerId::new(
            Order::Foreground,
            Id::unique("cp_reticle_layer"),
        ));
        let center = Pos2::new(cx, cy);
        p.circle_stroke(center, 8.0, Stroke::new(1.5, theme.accent_bright));
        p.line_segment(
            [Pos2::new(cx - 11.0, cy), Pos2::new(cx + 11.0, cy)],
            Stroke::new(1.0, theme.accent_bright),
        );
        p.line_segment(
            [Pos2::new(cx, cy - 11.0), Pos2::new(cx, cy + 11.0)],
            Stroke::new(1.0, theme.accent_bright),
        );
    }

    let card_w = 276.0_f32;
    let card_h = 138.0_f32;
    let pos = Pos2::new(
        HUD_PAD,
        (screen_size.y - HUD_PAD - 74.0 - card_h).max(HUD_PAD + 114.0),
    );
    let rect = Rect::from_min_size(pos, Vec2::new(card_w, card_h));

    Area::new(Id::unique("hud_cursor_probe"))
        .fixed_pos(pos)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            ui.set_min_size(rect.size());
            ui.set_max_size(rect.size());

            paint_glass_panel(
                ui.painter(),
                rect,
                4.0,
                screen_size,
                glass_tex_id,
                theme.glass_bg_elevated,
                theme.glass_border_strong,
            );
            paint_top_accent_rule(ui.painter(), rect, theme.accent);

            let p = ui.painter();
            let left = rect.left() + 12.0;
            let right = rect.right() - 12.0;
            let mut y = rect.top() + 10.0;

            let title = p.layout_job(tracked_job(
                "Cursor probe",
                FontId::new(11.5, display_family()),
                theme.text_primary,
                0.0,
            ));
            p.galley(Pos2::new(left, y), title, theme.text_primary);

            let close_rect =
                Rect::from_center_size(Pos2::new(right - 9.0, y + 7.0), Vec2::new(18.0, 18.0));
            let close_resp = ui.interact(close_rect, Id::unique("cp_close_btn"), Sense::click());
            if close_resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            p.rect_filled(
                close_rect,
                CornerRadius::same(2),
                if close_resp.hovered() {
                    INST_BG_HOVER
                } else {
                    Color32::from_rgba_unmultiplied(235, 240, 248, 12)
                },
            );
            draw_close_icon(p, close_rect.center(), theme.text_secondary);
            if close_resp.clicked() {
                actions.push(HudAction::ToggleCursorProbe);
            }

            let m0 = snap.data.metrics0;
            let m1 = snap.data.metrics1;
            let hit_code = snap.data.world_hit[3].round() as i32;

            let (region, cells, footer) = if !snap.valid {
                (
                    "HOVER CANVAS",
                    [
                        ("Redshift g", "—".to_string()),
                        ("Impact b", "—".to_string()),
                        ("Plasma T", "—".to_string()),
                        ("Optical τ", "—".to_string()),
                    ],
                    "Move pointer over spacetime view".to_string(),
                )
            } else if sim_id == SimId::Blackhole {
                let reg = match hit_code {
                    1 => "ACCRETION DISK",
                    2 => "EVENT HORIZON",
                    3 => "POLAR JET",
                    _ => "LENSED SKY",
                };
                let g_str = if hit_code == 2 {
                    "0.000 (∞)".to_string()
                } else {
                    format!("{:.3}", m0[0])
                };
                let b_str = format!("{:.2} M", m0[1]);
                let t_str = format_temp_k(m0[2]);
                let tau_str = if m0[3] > 1e-4 {
                    format!("{:.3}", m0[3])
                } else {
                    "0.000".to_string()
                };
                let foot = if hit_code == 1 && m1[3] > 0.1 {
                    format!(
                        "r_min {:.2} M · Δθ {:.1}° · r_hit {:.2} M",
                        m1[0], m1[1], m1[3]
                    )
                } else {
                    format!("r_min {:.2} M · Δθ {:.1}°", m1[0], m1[1])
                };
                (
                    reg,
                    [
                        ("Redshift g", g_str),
                        ("Impact b", b_str),
                        ("Plasma T", t_str),
                        ("Optical τ", tau_str),
                    ],
                    foot,
                )
            } else {
                match sim_id {
                    SimId::Wormhole => {
                        let reg = match hit_code {
                            3 => "THROAT RING",
                            2 => "UNIVERSE B",
                            _ => "UNIVERSE A",
                        };
                        let side = if m0[3] > 0.5 { "Univ A" } else { "Univ B" };
                        (
                            reg,
                            [
                                ("Min |l|", format!("{:.2} M", m0[0])),
                                ("Impact b", format!("{:.2} M", m0[1])),
                                ("Winding", format!("{:.2} rev", m0[2])),
                                ("Side", side.to_string()),
                            ],
                            format!("Δθ {:.1}° · l_cam {:.2} M", m1[1], m1[2]),
                        )
                    }
                    SimId::BinaryBh => {
                        let reg = match hit_code {
                            2 => "EVENT HORIZON",
                            1 => "CIRCUMBINARY DISK",
                            _ => "LENSED SKY",
                        };
                        let g_s = if hit_code == 2 {
                            "0.000 (∞)".into()
                        } else {
                            format!("{:.3}", m0[0])
                        };
                        let k_s = if m0[2] >= 100.0 {
                            format!("{:.1e}", m0[2])
                        } else {
                            format!("{:.3}", m0[2])
                        };
                        (
                            reg,
                            [
                                ("Redshift g", g_s),
                                ("Min r", format!("{:.2} M", m0[1])),
                                ("Tidal K", k_s),
                                ("Flux", format!("{:.2}", m0[3])),
                            ],
                            format!("Sep {:.2} M · Δθ {:.1}° · τ {:.2}", m1[0], m1[1], m1[2]),
                        )
                    }
                    SimId::WarpDrive => {
                        let reg = match hit_code {
                            3 => "T₀₀ SLICE",
                            2 => "CAUSAL HORIZON",
                            1 => "EXOTIC WALL",
                            _ => "FLAT / LENSED SKY",
                        };
                        let t00_s = if m0[0].abs() < 1e-5 {
                            "0.000".into()
                        } else {
                            format!("{:.2e}", m0[0])
                        };
                        let g_s = if hit_code == 2 {
                            "0.000 (H)".into()
                        } else {
                            format!("{:.3}×", m0[2])
                        };
                        (
                            reg,
                            [
                                ("Energy T₀₀", t00_s),
                                ("York θ", format!("{:.3}", m0[1])),
                                ("Doppler g", g_s),
                                ("Shift |β|", format!("{:.2} c", m0[3])),
                            ],
                            format!("r_eff {:.2} M · Δθ {:.1}°", m1[0], m1[1]),
                        )
                    }
                    SimId::Supernova => {
                        let reg = match hit_code {
                            2 => "PULSAR CORE",
                            1 => "EJECTA FILAMENTS",
                            _ => "DEEP SKY",
                        };
                        let tau_s = if m0[0] > 1e-4 {
                            format!("{:.3}", m0[0])
                        } else {
                            "0.000".into()
                        };
                        let age_yr = m1[2];
                        let age_str = if age_yr < 0.01 {
                            format!("{:.1} hr", age_yr * 8765.81)
                        } else if age_yr < 1.0 {
                            format!("{:.1} d", age_yr * 365.25)
                        } else if age_yr >= 1000.0 {
                            format!("{:.2} kyr", age_yr / 1000.0)
                        } else {
                            format!("{} yr", age_yr.round() as i64)
                        };
                        (
                            reg,
                            [
                                ("Optical τ", tau_s),
                                ("Plasma T", format_temp_k(m0[1])),
                                ("Shock v", format!("{} km/s", m0[2].round() as i64)),
                                ("Density σ", format!("{:.3}", m0[3])),
                            ],
                            format!("r {:.2} · Age {}", m1[0], age_str),
                        )
                    }
                    SimId::Pulsar => {
                        let reg = match hit_code {
                            1 => "NEUTRON CRUST",
                            2 => "MAGNETOSPHERE",
                            3 => "PWN / BEAM",
                            _ => "LENSED SKY",
                        };
                        (
                            reg,
                            [
                                ("Redshift g", format!("{:.3}", m0[0])),
                                ("Dipole L / b", format!("{:.2} R*", m0[1])),
                                ("Plasma T", format_temp_k(m0[2])),
                                ("Flux", format!("{:.2}", m0[3])),
                            ],
                            format!("r_min {:.2} R* · Δθ {:.1}°", m1[0], m1[1]),
                        )
                    }
                    SimId::Starflight => {
                        let reg = match hit_code {
                            3 => "CORRIDOR",
                            1 => "BOW BLUESHIFT",
                            2 => "AFT REDSHIFT",
                            _ => "NEUTRAL FIELD",
                        };
                        (
                            reg,
                            [
                                ("Doppler D", format!("{:.3}×", m0[0])),
                                ("Aberration", format!("{:.1}°", m0[1])),
                                ("Speed β", format!("{:.4} c", m0[2])),
                                ("Lorentz γ", format!("{:.2}", m0[3])),
                            ],
                            format!("θ_ship {:.1}° → θ_rest {:.1}°", m1[2], m1[3]),
                        )
                    }
                    SimId::LensCluster => {
                        let reg = match hit_code {
                            1 => "EINSTEIN ARC",
                            2 => "CLUSTER HALO",
                            _ => "BACKGROUND SKY",
                        };
                        (
                            reg,
                            [
                                ("Conv. κ", format!("{:.3}", m0[0])),
                                ("Shear γ", format!("{:.3}", m0[1])),
                                ("Mag. |μ|", format!("{:.2}×", m0[2])),
                                ("Defl. |α|", format!("{:.2}\"", m0[3])),
                            ],
                            format!("β ({:.2}, {:.2}) · θ_E {:.2}\"", m1[0], m1[1], m1[2]),
                        )
                    }
                    SimId::Tde => {
                        let reg = match hit_code {
                            3 => "STELLAR CORE",
                            2 => "EVENT HORIZON",
                            1 => "DEBRIS STREAM",
                            _ => "LENSED SKY",
                        };
                        let g_s = if hit_code == 2 {
                            "0.000 (∞)".into()
                        } else {
                            format!("{:.3}", m0[0])
                        };
                        let tau_s = if m0[3] > 1e-4 {
                            format!("{:.3}", m0[3])
                        } else {
                            "0.000".into()
                        };
                        (
                            reg,
                            [
                                ("Redshift g", g_s),
                                ("Stream T", format_temp_k(m0[1])),
                                ("Density", format!("{:.3}", m0[2])),
                                ("Optical τ", tau_s),
                            ],
                            format!("r_min {:.2} M · Δθ {:.1}°", m1[0], m1[1]),
                        )
                    }
                    SimId::Blackhole => unreachable!(),
                }
            };

            y += 15.0;
            let bg_g = p.layout_job(tracked_job(
                region,
                FontId::proportional(10.0),
                theme.text_muted,
                0.4,
            ));
            p.galley(Pos2::new(left, y), bg_g, theme.text_muted);
            y += 16.0;

            let cell_w = (right - left - 8.0) * 0.5;
            let cell_h = 32.0;
            for (idx, (lbl, val)) in cells.iter().enumerate() {
                let col = (idx % 2) as f32;
                let row = (idx / 2) as f32;
                let cx = left + col * (cell_w + 8.0);
                let cy = y + row * (cell_h + 6.0);
                let c_rect = Rect::from_min_size(Pos2::new(cx, cy), Vec2::new(cell_w, cell_h));
                p.rect(
                    c_rect,
                    CornerRadius::same(3),
                    Color32::from_rgba_unmultiplied(255, 255, 255, 10),
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 18)),
                    egui::epaint::StrokeKind::Inside,
                );
                let lg = p.layout_job(tracked_job(
                    lbl,
                    FontId::proportional(9.5),
                    theme.text_secondary,
                    0.0,
                ));
                let vg = p.layout_job(tracked_job(
                    val,
                    FontId::monospace(11.0),
                    theme.text_primary,
                    0.0,
                ));
                p.galley(Pos2::new(cx + 6.0, cy + 3.0), lg, theme.text_secondary);
                p.galley(Pos2::new(cx + 6.0, cy + 15.5), vg, theme.text_primary);
            }

            let foot_y = rect.bottom() - 18.0;
            p.line_segment(
                [
                    Pos2::new(left, foot_y - 4.0),
                    Pos2::new(right, foot_y - 4.0),
                ],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 18)),
            );
            let fg = p.layout_job(tracked_job(
                &footer,
                FontId::monospace(9.0),
                theme.text_muted,
                0.0,
            ));
            p.galley(Pos2::new(left, foot_y), fg, theme.text_muted);

            let hk_g = p.layout_job(tracked_job(
                "Hot-key: X",
                FontId::monospace(9.0),
                theme.text_muted,
                0.0,
            ));
            p.galley(
                Pos2::new(right - hk_g.size().x, foot_y),
                hk_g,
                theme.text_muted,
            );
        });
}
