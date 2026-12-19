use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc;

const MAP_IDLE: u8 = 0;
const MAP_PENDING: u8 = 1;
const MAP_READY: u8 = 2;
const MAP_FAILED: u8 = 3;

const READBACK_RING_LEN: usize = 3;

pub fn optional_device_features(
    adapter: &wgpu::Adapter,
    include_timestamps: bool,
) -> wgpu::Features {
    let available = adapter.features();
    let mut required = wgpu::Features::empty();
    if available.contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE) {
        required |= wgpu::Features::RG11B10UFLOAT_RENDERABLE;
    }
    if include_timestamps && available.contains(wgpu::Features::TIMESTAMP_QUERY) {
        required |= wgpu::Features::TIMESTAMP_QUERY;
    }
    if available.contains(wgpu::Features::SHADER_F16) {
        required |= wgpu::Features::SHADER_F16;
    }
    if available.contains(wgpu::Features::PIPELINE_CACHE) {
        required |= wgpu::Features::PIPELINE_CACHE;
    }
    required
}

pub fn request_device_with_fallback(
    adapter: &wgpu::Adapter,
    label: &str,
    include_timestamps: bool,
) -> Result<(wgpu::Device, wgpu::Queue), wgpu::RequestDeviceError> {
    let make_desc = |features: wgpu::Features| wgpu::DeviceDescriptor {
        label: Some(label),
        required_features: features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    };

    let primary = optional_device_features(adapter, include_timestamps);
    match pollster::block_on(adapter.request_device(&make_desc(primary))) {
        Ok(pair) => Ok(pair),
        Err(first_err) => {
            let without_f16 = primary & !wgpu::Features::SHADER_F16;
            if primary.contains(wgpu::Features::SHADER_F16) {
                eprintln!(
                    "[wgpu] Device creation with SHADER_F16 failed ({first_err}); retrying without SHADER_F16"
                );
                if let Ok(pair) =
                    pollster::block_on(adapter.request_device(&make_desc(without_f16)))
                {
                    return Ok(pair);
                }
            }
            let without_cache = without_f16 & !wgpu::Features::PIPELINE_CACHE;
            if without_f16.contains(wgpu::Features::PIPELINE_CACHE) {
                eprintln!(
                    "[wgpu] Device creation with PIPELINE_CACHE failed ({first_err}); retrying without PIPELINE_CACHE"
                );
                if let Ok(pair) =
                    pollster::block_on(adapter.request_device(&make_desc(without_cache)))
                {
                    return Ok(pair);
                }
            }
            if !without_cache.is_empty() {
                eprintln!(
                    "[wgpu] Device creation with optional features {:?} failed ({first_err}); retrying with baseline features",
                    without_cache
                );
                return pollster::block_on(
                    adapter.request_device(&make_desc(wgpu::Features::empty())),
                );
            }
            Err(first_err)
        }
    }
}

fn fnv1a_64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

pub fn pipeline_cache_filename(adapter_info: &wgpu::AdapterInfo) -> String {
    pipeline_cache_filename_from_parts(
        adapter_info.backend,
        adapter_info.vendor,
        adapter_info.device,
        &adapter_info.driver,
        &adapter_info.driver_info,
    )
}

fn pipeline_cache_filename_from_parts(
    backend: wgpu::Backend,
    vendor: u32,
    device: u32,
    driver: &str,
    driver_info: &str,
) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h = fnv1a_64_update(h, &(backend as u8).to_le_bytes());
    h = fnv1a_64_update(h, &vendor.to_le_bytes());
    h = fnv1a_64_update(h, &device.to_le_bytes());
    h = fnv1a_64_update(h, driver.as_bytes());
    h = fnv1a_64_update(h, &[0xff]);
    h = fnv1a_64_update(h, driver_info.as_bytes());
    h = fnv1a_64_update(h, &[0xff]);
    h = fnv1a_64_update(h, env!("CARGO_PKG_VERSION").as_bytes());
    format!("pipelines_{vendor:04x}_{device:04x}_{h:016x}.bin")
}

pub fn pipeline_cache_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.is_empty()
    {
        return Some(
            PathBuf::from(local)
                .join("InterstellarObservatory")
                .join("pipeline-cache"),
        );
    }

    #[cfg(target_os = "macos")]
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return Some(
            PathBuf::from(home)
                .join("Library")
                .join("Caches")
                .join("InterstellarObservatory")
                .join("pipeline-cache"),
        );
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
            && !xdg.is_empty()
        {
            return Some(
                PathBuf::from(xdg)
                    .join("interstellar-observatory")
                    .join("pipeline-cache"),
            );
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.is_empty()
        {
            return Some(
                PathBuf::from(home)
                    .join(".cache")
                    .join("interstellar-observatory")
                    .join("pipeline-cache"),
            );
        }
    }

    None
}

fn write_atomic_file(path: &PathBuf, bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    if let Some(parent) = path.parent()
        && fs::create_dir_all(parent).is_err()
    {
        return false;
    }
    let tmp_name = format!(
        "{}.tmp.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("pipeline_cache"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    if fs::write(&tmp_path, bytes).is_err() {
        let _ = fs::remove_file(&tmp_path);
        return false;
    }
    if fs::rename(&tmp_path, path).is_err() {
        let _ = fs::remove_file(&tmp_path);
        return false;
    }
    true
}

pub struct PersistentPipelineCache {
    cache: wgpu::PipelineCache,
    path: PathBuf,
}

impl PersistentPipelineCache {
    pub fn load_or_create(
        device: &wgpu::Device,
        adapter_info: &wgpu::AdapterInfo,
    ) -> Option<Self> {
        if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }
        let path = pipeline_cache_dir()?.join(pipeline_cache_filename(adapter_info));
        let initial_data = fs::read(&path).ok().filter(|d| !d.is_empty());
        // SAFETY: wgpu validates the serialized header and `fallback: true` cleanly constructs an
        // empty cache if the driver rejects stale or corrupted bytes.
        let cache = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("interstellar-pipeline-cache"),
                data: initial_data.as_deref(),
                fallback: true,
            })
        };
        Some(Self { cache, path })
    }

    pub fn cache(&self) -> &wgpu::PipelineCache {
        &self.cache
    }

    pub fn save(&self) -> bool {
        let Some(bytes) = self.cache.get_data() else {
            return false;
        };
        write_atomic_file(&self.path, &bytes)
    }

    pub fn save_async(&self) {
        let Some(bytes) = self.cache.get_data() else {
            return;
        };
        if bytes.is_empty() {
            return;
        }
        let path = self.path.clone();
        std::thread::spawn(move || {
            let _ = write_atomic_file(&path, &bytes);
        });
    }
}

pub fn format_adapter_label(info: &wgpu::AdapterInfo) -> String {
    let backend = match info.backend {
        wgpu::Backend::Vulkan => "Vulkan",
        wgpu::Backend::Metal => "Metal",
        wgpu::Backend::Dx12 => "DX12",
        wgpu::Backend::Gl => "OpenGL",
        wgpu::Backend::BrowserWebGpu => "WebGPU",
        wgpu::Backend::Noop => "Noop",
    };
    if info.name.is_empty() {
        format!("Native wgpu · {backend}")
    } else {
        format!("Native wgpu · {backend} ({})", info.name)
    }
}

pub(super) fn make_standard_sim_bgl(
    device: &wgpu::Device,
    label: &str,
    with_tidal: bool,
) -> wgpu::BindGroupLayout {
    let stage = wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
    let mut entries = vec![
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: stage,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: stage,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: stage,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        tex2d_stage(3, stage),
        tex2d_stage(4, stage),
        wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: stage,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        tex2d_stage(6, stage),
        wgpu::BindGroupLayoutEntry {
            binding: 7,
            visibility: stage,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        tex2d_stage(8, stage),
    ];

    if with_tidal {
        entries.push(tex2d_stage(9, stage));
    }

    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

pub(super) fn make_wormhole_sim_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("wormhole-sim-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            tex2d_compute(3),
            tex2d_compute(4),
            tex2d_compute(5),
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            tex2d_compute(7),
        ],
    })
}

pub(super) fn tex2d_compute(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

pub(super) fn tex2d_frag(binding: u32) -> wgpu::BindGroupLayoutEntry {
    tex2d_stage(binding, wgpu::ShaderStages::FRAGMENT)
}

fn tex2d_stage(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

#[inline]
pub fn padded_rgba8_bytes_per_row(width: u32) -> u32 {
    let unpadded = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    unpadded.div_ceil(align) * align
}

fn unpack_rgba8_rows(
    mapped: &[u8],
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    out: &mut Vec<u8>,
) {
    let unpadded_bytes_per_row = (width as usize) * 4;
    let total_bytes = unpadded_bytes_per_row * (height as usize);
    out.resize(total_bytes, 0);
    if padded_bytes_per_row as usize == unpadded_bytes_per_row {
        out.copy_from_slice(&mapped[..total_bytes]);
    } else {
        for y in 0..height as usize {
            let src_start = y * padded_bytes_per_row as usize;
            let dst_start = y * unpadded_bytes_per_row;
            out[dst_start..dst_start + unpadded_bytes_per_row]
                .copy_from_slice(&mapped[src_start..src_start + unpadded_bytes_per_row]);
        }
    }
}

/// Encodes a `copy_texture_to_buffer` for an RGBA8 texture into an existing `CommandEncoder`
/// so the caller can submit rendering + readback copy in a single queue submission.
pub fn encode_rgba8_readback_into(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> (wgpu::Buffer, u32) {
    let padded_bytes_per_row = padded_rgba8_bytes_per_row(width);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("capture-staging"),
        size: (padded_bytes_per_row as u64) * (height as u64),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    (staging, padded_bytes_per_row)
}

/// Maps and reads back a staging buffer previously populated by `encode_rgba8_readback_into`.
pub fn map_rgba8_readback_buffer(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
) -> Vec<u8> {
    let slice = staging.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().expect("Failed to map readback buffer");

    let mapped = slice
        .get_mapped_range()
        .expect("Failed to get mapped buffer view");
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    unpack_rgba8_rows(&mapped, width, height, padded_bytes_per_row, &mut out);
    drop(mapped);
    staging.unmap();
    out
}

pub fn readback_rgba8_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("capture-copy"),
    });
    let (staging, padded_bytes_per_row) =
        encode_rgba8_readback_into(device, &mut encoder, texture, width, height);
    queue.submit([encoder.finish()]);
    map_rgba8_readback_buffer(device, &staging, width, height, padded_bytes_per_row)
}

struct ReadbackRingSlot {
    buffer: Option<Arc<wgpu::Buffer>>,
    capacity: u64,
    map_state: Arc<AtomicU8>,
    in_flight: bool,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    frame_number: u32,
}

impl ReadbackRingSlot {
    fn new() -> Self {
        Self {
            buffer: None,
            capacity: 0,
            map_state: Arc::new(AtomicU8::new(MAP_IDLE)),
            in_flight: false,
            width: 0,
            height: 0,
            padded_bytes_per_row: 0,
            frame_number: 0,
        }
    }
}

/// Triple-buffered async `MAP_READ` staging ring for zero-stall Cinema Recorder frame capture.
/// Encodes `copy_texture_to_buffer` into the frame's own `CommandEncoder` and polls completion
/// across subsequent frames without blocking on `device.poll(wait_indefinitely)`.
pub struct AsyncRgbaReadbackRing {
    slots: Vec<ReadbackRingSlot>,
    pending_slot_idx: Option<usize>,
}

impl Default for AsyncRgbaReadbackRing {
    fn default() -> Self {
        Self::new()
    }
}

impl AsyncRgbaReadbackRing {
    pub fn new() -> Self {
        let mut slots = Vec::with_capacity(READBACK_RING_LEN);
        for _ in 0..READBACK_RING_LEN {
            slots.push(ReadbackRingSlot::new());
        }
        Self {
            slots,
            pending_slot_idx: None,
        }
    }

    pub fn has_in_flight(&self) -> bool {
        self.slots.iter().any(|s| s.in_flight)
    }

    pub fn poll_completed<FAlloc, FFrame>(&mut self, mut take_buf: FAlloc, mut on_frame: FFrame)
    where
        FAlloc: FnMut(usize) -> Vec<u8>,
        FFrame: FnMut(u32, u32, u32, Vec<u8>),
    {
        for slot in &mut self.slots {
            if !slot.in_flight {
                continue;
            }
            let state = slot.map_state.load(Ordering::Acquire);
            if state != MAP_READY && state != MAP_FAILED {
                continue;
            }
            if state == MAP_READY
                && let Some(buf) = &slot.buffer
            {
                let copy_bytes = (slot.padded_bytes_per_row as u64) * (slot.height as u64);
                if let Ok(mapped) = buf.slice(..copy_bytes).get_mapped_range() {
                    let byte_len = (slot.width as usize) * (slot.height as usize) * 4;
                    let mut rgba = take_buf(byte_len);
                    unpack_rgba8_rows(
                        &mapped,
                        slot.width,
                        slot.height,
                        slot.padded_bytes_per_row,
                        &mut rgba,
                    );
                    drop(mapped);
                    buf.unmap();
                    on_frame(slot.frame_number, slot.width, slot.height, rgba);
                } else {
                    buf.unmap();
                }
            }
            slot.map_state.store(MAP_IDLE, Ordering::Release);
            slot.in_flight = false;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_capture<FAlloc, FFrame>(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
        frame_number: u32,
        mut take_buf: FAlloc,
        mut on_frame: FFrame,
    ) where
        FAlloc: FnMut(usize) -> Vec<u8>,
        FFrame: FnMut(u32, u32, u32, Vec<u8>),
    {
        self.pending_slot_idx = None;
        self.poll_completed(&mut take_buf, &mut on_frame);

        let slot_idx = if let Some(idx) = self.slots.iter().position(|s| !s.in_flight) {
            idx
        } else {
            let _ = device.poll(wgpu::PollType::Poll);
            self.poll_completed(&mut take_buf, &mut on_frame);
            if let Some(idx) = self.slots.iter().position(|s| !s.in_flight) {
                idx
            } else {
                // Backpressure: GPU is 3 full frames behind; wait for one slot so no frame is dropped.
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                self.poll_completed(&mut take_buf, &mut on_frame);
                self.slots
                    .iter()
                    .position(|s| !s.in_flight)
                    .expect("Readback ring must yield a slot after wait_indefinitely")
            }
        };

        let padded_bytes_per_row = padded_rgba8_bytes_per_row(width);
        let required_bytes = (padded_bytes_per_row as u64) * (height as u64);

        let slot = &mut self.slots[slot_idx];
        if slot.buffer.is_none() || slot.capacity < required_bytes {
            slot.buffer = Some(Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("recorder-stage-{slot_idx}")),
                size: required_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })));
            slot.capacity = required_bytes;
        }
        let buf = slot.buffer.as_ref().unwrap();
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        slot.width = width;
        slot.height = height;
        slot.padded_bytes_per_row = padded_bytes_per_row;
        slot.frame_number = frame_number;
        slot.in_flight = true;
        slot.map_state.store(MAP_PENDING, Ordering::Release);
        self.pending_slot_idx = Some(slot_idx);
    }

    pub fn after_submit(&mut self) {
        let Some(slot_idx) = self.pending_slot_idx.take() else {
            return;
        };
        let slot = &self.slots[slot_idx];
        let Some(buf) = &slot.buffer else {
            return;
        };
        let copy_bytes = (slot.padded_bytes_per_row as u64) * (slot.height as u64);
        let map_state = slot.map_state.clone();
        buf.slice(..copy_bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let next = if res.is_ok() { MAP_READY } else { MAP_FAILED };
                map_state.store(next, Ordering::Release);
            });
    }

    pub fn flush_all<FAlloc, FFrame>(
        &mut self,
        device: &wgpu::Device,
        mut take_buf: FAlloc,
        mut on_frame: FFrame,
    ) where
        FAlloc: FnMut(usize) -> Vec<u8>,
        FFrame: FnMut(u32, u32, u32, Vec<u8>),
    {
        while self.has_in_flight() {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            self.poll_completed(&mut take_buf, &mut on_frame);
        }
    }

    pub fn release_buffers(&mut self) {
        for slot in &mut self.slots {
            if !slot.in_flight {
                slot.buffer = None;
                slot.capacity = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_cache_filename_tracks_adapter_and_driver() {
        let a = pipeline_cache_filename_from_parts(
            wgpu::Backend::Vulkan,
            0x10de,
            0x2786,
            "NVIDIA",
            "550.54",
        );
        let b = pipeline_cache_filename_from_parts(
            wgpu::Backend::Vulkan,
            0x10de,
            0x2786,
            "NVIDIA",
            "550.54",
        );
        let c = pipeline_cache_filename_from_parts(
            wgpu::Backend::Vulkan,
            0x10de,
            0x2786,
            "NVIDIA",
            "560.12",
        );
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.starts_with("pipelines_10de_2786_"));
        assert!(a.ends_with(".bin"));
    }

    #[test]
    fn unpack_rgba8_rows_handles_aligned_and_padded_strides() {
        let mut out = Vec::new();
        let aligned = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        unpack_rgba8_rows(&aligned, 2, 1, 8, &mut out);
        assert_eq!(out, aligned);

        let mut padded = vec![0u8; 256 * 2];
        padded[0..8].copy_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
        padded[256..264].copy_from_slice(&[90, 100, 110, 120, 130, 140, 150, 160]);
        unpack_rgba8_rows(&padded, 2, 2, 256, &mut out);
        assert_eq!(
            out,
            vec![
                10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160
            ]
        );
    }
}
