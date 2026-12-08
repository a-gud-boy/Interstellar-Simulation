use std::sync::{Mutex, MutexGuard};

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

pub fn gpu_test_lock() -> MutexGuard<'static, ()> {
    GPU_TEST_LOCK.lock().unwrap_or_else(|err| err.into_inner())
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits & 0x7c00) >> 10) as u32;
    let mant = (bits & 0x03ff) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127_u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

pub fn open_phase3_gpu_assets() -> Option<interstellar_desktop::renderer::SharedGpuAssets> {
    use interstellar_desktop::renderer::{SharedGpuAssets, request_device_with_fallback};
    use std::sync::Arc;

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    let info = adapter.get_info();
    let (device, queue) = request_device_with_fallback(&adapter, "phase3-gpu-physics", false)
        .expect("Failed to create Phase 3 GPU test device");
    Some(SharedGpuAssets::new(
        Arc::new(device),
        Arc::new(queue),
        info,
        false,
        None,
        None,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn encode_and_probe_pixel(
    assets: &mut interstellar_desktop::renderer::SharedGpuAssets,
    sim: &mut dyn interstellar_desktop::sims::Simulation,
    w: u32,
    h: u32,
    nx: f32,
    ny: f32,
    frame_idx: u32,
    interactive: bool,
) -> interstellar_desktop::renderer::cursor_probe::CursorProbeData {
    let usage = if sim.requires_scene_storage() {
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING
    } else {
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
    };
    let fmt = if sim.requires_scene_storage() {
        wgpu::TextureFormat::Rgba16Float
    } else {
        assets.scene_hdr_format
    };
    let scene_tex = assets.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("phase3-probe-scene"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: fmt,
        usage,
        view_formats: &[],
    });
    let scene_view = scene_tex.create_view(&wgpu::TextureViewDescriptor::default());

    assets.cursor_probe.set_enabled(true);
    assets.cursor_probe.set_cursor_normalized(nx, ny, true);
    assets
        .cursor_probe
        .prepare_frame(&assets.queue, w, h, frame_idx, false);
    let mut enc = assets
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("phase3-probe-enc"),
        });
    sim.encode_frame(
        assets,
        &mut enc,
        &scene_view,
        w,
        h,
        frame_idx,
        [0.0, 0.0],
        0.016,
        interactive,
    );
    assets.cursor_probe.encode_readback(&mut enc);
    assets.queue.submit([enc.finish()]);
    assets.cursor_probe.after_submit();
    let _ = assets.device.poll(wgpu::PollType::wait_indefinitely());
    assets.cursor_probe.poll_completed();
    let snap = assets.cursor_probe.snapshot();
    assert!(snap.valid, "Expected valid GPU cursor probe readback");
    assert_eq!(snap.data.probe_meta[3].round() as u32, frame_idx);
    snap.data
}
