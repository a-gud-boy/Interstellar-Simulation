use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const MAP_IDLE: u8 = 0;
const MAP_PENDING: u8 = 1;
const MAP_READY: u8 = 2;
const MAP_FAILED: u8 = 3;

use bytemuck::{Pod, Zeroable};

pub const CURSOR_PROBE_BYTES: u64 = 64;
pub const CURSOR_PROBE_REQ_BYTES: u64 = 16;
const RING_LEN: usize = 2;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct CursorProbeData {
    pub metrics0: [f32; 4],
    pub metrics1: [f32; 4],
    pub world_hit: [f32; 4],
    pub probe_meta: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct CursorProbeReq {
    xy_enabled_frame: [f32; 4],
}

#[derive(Clone, Debug, Default)]
pub struct CursorProbeSnapshot {
    pub enabled: bool,
    pub active: bool,
    pub valid: bool,
    pub data: CursorProbeData,
}

struct ProbeStagingSlot {
    buffer: Arc<wgpu::Buffer>,
    map_state: Arc<AtomicU8>,
    in_flight: bool,
}

pub struct CursorProbe {
    enabled: bool,
    active: bool,
    nx: f32,
    ny: f32,
    last_px: i32,
    last_py: i32,
    dirty: bool,
    uploaded_enabled: bool,

    bgl: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    req_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    ring: Vec<ProbeStagingSlot>,
    pending_slot_idx: Option<usize>,
    latest: CursorProbeData,
    valid: bool,
}

impl CursorProbe {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cursor-probe-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let req_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cursor-probe-req"),
            size: CURSOR_PROBE_REQ_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cursor-probe-out"),
            size: CURSOR_PROBE_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&req_buf, 0, bytemuck::bytes_of(&CursorProbeReq::default()));
        queue.write_buffer(&out_buf, 0, bytemuck::bytes_of(&CursorProbeData::default()));

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cursor-probe-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: req_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut ring = Vec::with_capacity(RING_LEN);
        for i in 0..RING_LEN {
            let buffer = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("cursor-probe-stage-{i}")),
                size: CURSOR_PROBE_BYTES,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            ring.push(ProbeStagingSlot {
                buffer,
                map_state: Arc::new(AtomicU8::new(MAP_IDLE)),
                in_flight: false,
            });
        }

        Self {
            enabled: false,
            active: false,
            nx: 0.5,
            ny: 0.5,
            last_px: -1,
            last_py: -1,
            dirty: false,
            uploaded_enabled: false,
            bgl,
            bind_group,
            req_buf,
            out_buf,
            ring,
            pending_slot_idx: None,
            latest: CursorProbeData::default(),
            valid: false,
        }
    }

    pub fn bgl(&self) -> &wgpu::BindGroupLayout {
        &self.bgl
    }

    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled == enabled {
            return;
        }
        self.enabled = enabled;
        if enabled {
            self.dirty = true;
        } else {
            self.active = false;
            self.dirty = false;
        }
    }

    pub fn set_cursor_normalized(&mut self, nx: f32, ny: f32, active: bool) {
        let clamped_x = if nx.is_finite() {
            nx.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let clamped_y = if ny.is_finite() {
            ny.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let changed = (clamped_x - self.nx).abs() > 1e-5
            || (clamped_y - self.ny).abs() > 1e-5
            || (active && !self.active);
        self.nx = clamped_x;
        self.ny = clamped_y;
        self.active = active;
        if self.enabled && self.active && changed {
            self.dirty = true;
        }
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn has_active_target(&self) -> bool {
        self.enabled && self.active
    }

    pub fn has_in_flight(&self) -> bool {
        self.ring.iter().any(|s| s.in_flight)
    }

    pub fn prepare_frame(
        &mut self,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        frame_index: u32,
        force_disable: bool,
    ) {
        let effective_enabled = self.enabled && self.active && !force_disable;
        if !effective_enabled {
            if !self.uploaded_enabled {
                return;
            }
            self.uploaded_enabled = false;
            queue.write_buffer(
                &self.req_buf,
                0,
                bytemuck::bytes_of(&CursorProbeReq::default()),
            );
            return;
        }
        let w = width.max(1) as i32;
        let h = height.max(1) as i32;
        let px = ((self.nx * w as f32).floor() as i32).clamp(0, w - 1);
        let py = ((self.ny * h as f32).floor() as i32).clamp(0, h - 1);
        if px != self.last_px || py != self.last_py {
            self.last_px = px;
            self.last_py = py;
            self.dirty = true;
        }
        let req = CursorProbeReq {
            xy_enabled_frame: [px as f32, py as f32, 1.0, frame_index as f32],
        };
        self.uploaded_enabled = true;
        queue.write_buffer(&self.req_buf, 0, bytemuck::bytes_of(&req));
    }

    pub fn encode_readback(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.pending_slot_idx = None;
        if !self.enabled || !self.active {
            return;
        }
        let Some(slot_idx) = self.ring.iter().position(|s| !s.in_flight) else {
            return;
        };
        encoder.copy_buffer_to_buffer(
            &self.out_buf,
            0,
            &self.ring[slot_idx].buffer,
            0,
            CURSOR_PROBE_BYTES,
        );
        let slot = &mut self.ring[slot_idx];
        slot.in_flight = true;
        slot.map_state.store(MAP_PENDING, Ordering::Release);
        self.pending_slot_idx = Some(slot_idx);
        self.dirty = false;
    }

    pub fn after_submit(&mut self) {
        let Some(slot_idx) = self.pending_slot_idx.take() else {
            return;
        };
        let slot = &self.ring[slot_idx];
        let map_state = slot.map_state.clone();
        slot.buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let next = if res.is_ok() { MAP_READY } else { MAP_FAILED };
                map_state.store(next, Ordering::Release);
            });
    }

    pub fn poll_completed(&mut self) {
        for slot in &mut self.ring {
            if !slot.in_flight {
                continue;
            }
            let state = slot.map_state.load(Ordering::Acquire);
            if state != MAP_READY && state != MAP_FAILED {
                continue;
            }
            if state == MAP_READY {
                if let Ok(view) = slot.buffer.slice(..).get_mapped_range()
                    && view.len() >= CURSOR_PROBE_BYTES as usize
                {
                    let data = *bytemuck::from_bytes::<CursorProbeData>(&view[..64]);
                    self.latest = data;
                    self.valid = data.probe_meta[2] > 0.5;
                }
                slot.buffer.unmap();
            }
            slot.map_state.store(MAP_IDLE, Ordering::Release);
            slot.in_flight = false;
        }
    }

    pub fn snapshot(&self) -> CursorProbeSnapshot {
        CursorProbeSnapshot {
            enabled: self.enabled,
            active: self.active,
            valid: self.valid,
            data: self.latest,
        }
    }
}
