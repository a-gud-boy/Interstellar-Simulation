use std::time::Instant;

use interstellar_desktop::sims::SimInput;
use winit::keyboard::{KeyCode, ModifiersState};

pub struct InputTracker {
    pub modifiers: ModifiersState,
    pub cursor_pos: Option<[f64; 2]>,
    pub pending_drag_delta: [f32; 2],
    pub pending_primary_click_pos: Option<[f32; 2]>,
    pub pending_scroll_y: f32,
    pub left_down_canvas: bool,
    pub right_down_canvas: bool,
    pub middle_down_canvas: bool,
    pub last_left_click_at: Option<(Instant, [f64; 2])>,
    pub key_w: bool,
    pub key_s: bool,
    pub key_a: bool,
    pub key_d: bool,
    pub key_q: bool,
    pub key_e: bool,
    pub key_up: bool,
    pub key_down: bool,
    pub key_left: bool,
    pub key_right: bool,
}

impl Default for InputTracker {
    fn default() -> Self {
        Self {
            modifiers: ModifiersState::empty(),
            cursor_pos: None,
            pending_drag_delta: [0.0; 2],
            pending_primary_click_pos: None,
            pending_scroll_y: 0.0,
            left_down_canvas: false,
            right_down_canvas: false,
            middle_down_canvas: false,
            last_left_click_at: None,
            key_w: false,
            key_s: false,
            key_a: false,
            key_d: false,
            key_q: false,
            key_e: false,
            key_up: false,
            key_down: false,
            key_left: false,
            key_right: false,
        }
    }
}

impl InputTracker {
    pub fn clear(&mut self) {
        self.pending_drag_delta = [0.0; 2];
        self.pending_primary_click_pos = None;
        self.pending_scroll_y = 0.0;
        self.left_down_canvas = false;
        self.right_down_canvas = false;
        self.middle_down_canvas = false;
        self.key_w = false;
        self.key_s = false;
        self.key_a = false;
        self.key_d = false;
        self.key_q = false;
        self.key_e = false;
        self.key_up = false;
        self.key_down = false;
        self.key_left = false;
        self.key_right = false;
    }

    pub fn set_nav_key(&mut self, code: KeyCode, pressed: bool) {
        match code {
            KeyCode::KeyW => self.key_w = pressed,
            KeyCode::KeyS => self.key_s = pressed,
            KeyCode::KeyA => self.key_a = pressed,
            KeyCode::KeyD => self.key_d = pressed,
            KeyCode::KeyQ => self.key_q = pressed,
            KeyCode::KeyE => self.key_e = pressed,
            KeyCode::ArrowUp => self.key_up = pressed,
            KeyCode::ArrowDown => self.key_down = pressed,
            KeyCode::ArrowLeft => self.key_left = pressed,
            KeyCode::ArrowRight => self.key_right = pressed,
            _ => {}
        }
    }

    pub fn is_dragging(&self) -> bool {
        self.left_down_canvas || self.right_down_canvas || self.middle_down_canvas
    }

    pub fn any_key_held(&self) -> bool {
        self.key_w
            || self.key_s
            || self.key_a
            || self.key_d
            || self.key_q
            || self.key_e
            || self.key_up
            || self.key_down
            || self.key_left
            || self.key_right
    }

    pub fn take_sim_input(&mut self, viewport_w: f32, viewport_h: f32) -> SimInput {
        let delta = self.pending_drag_delta;
        let click_pos = self.pending_primary_click_pos.take();
        let scroll = self.pending_scroll_y;
        self.pending_drag_delta = [0.0; 2];
        self.pending_scroll_y = 0.0;

        SimInput {
            viewport_w,
            viewport_h,
            primary_drag: self.left_down_canvas || self.middle_down_canvas,
            secondary_drag: self.right_down_canvas,
            shift_down: self.modifiers.shift_key() || self.middle_down_canvas,
            drag_delta: delta,
            primary_click_pos: click_pos,
            scroll_y: scroll,
            key_w: self.key_w,
            key_s: self.key_s,
            key_a: self.key_a,
            key_d: self.key_d,
            key_q: self.key_q,
            key_e: self.key_e,
            key_up: self.key_up,
            key_down: self.key_down,
            key_left: self.key_left,
            key_right: self.key_right,
        }
    }
}
