use crate::common::gpu_test_lock;

#[test]
fn validate_blackhole_cursor_probe_readback() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::renderer::SharedGpuAssets;
    use interstellar_desktop::renderer::cursor_probe::CursorProbeSnapshot;
    use interstellar_desktop::sims::blackhole::BlackholeSim;
    use interstellar_desktop::sims::{SimInput, Simulation};
    use std::sync::Arc;

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });

    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .or_else(|_| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..Default::default()
        }))
    });

    let adapter = match adapter {
        Ok(adapter) => adapter,
        Err(err) => {
            eprintln!(
                "Skipping validate_blackhole_cursor_probe_readback (no adapter available: {err:?})"
            );
            return;
        }
    };

    let adapter_info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("cursor-probe-test-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request wgpu device");

    let mut assets = SharedGpuAssets::new(
        Arc::new(device),
        Arc::new(queue),
        adapter_info,
        false,
        None,
        None,
    );

    let mut sim = BlackholeSim::new(&mut assets);
    assert!(sim.supports_cursor_probe());

    let w = 256_u32;
    let h = 144_u32;
    let scene_tex = assets.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("probe-test-scene-rt"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let scene_view = scene_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let input = SimInput {
        viewport_w: w as f32,
        viewport_h: h as f32,
        ..Default::default()
    };
    let _ = sim.step(0.0, &input);

    let mut probe_at = |nx: f32, ny: f32, frame_idx: u32| -> CursorProbeSnapshot {
        assets.cursor_probe.set_enabled(true);
        assets.cursor_probe.set_cursor_normalized(nx, ny, true);
        assets
            .cursor_probe
            .prepare_frame(&assets.queue, w, h, frame_idx, false);
        let mut encoder = assets
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("probe-test-enc"),
            });
        sim.encode_frame(
            &assets,
            &mut encoder,
            &scene_view,
            w,
            h,
            frame_idx,
            [0.0, 0.0],
            0.0,
            true,
        );
        assets.cursor_probe.encode_readback(&mut encoder);
        assets.queue.submit([encoder.finish()]);
        assets.cursor_probe.after_submit();
        let _ = assets.device.poll(wgpu::PollType::wait_indefinitely());
        assets.cursor_probe.poll_completed();
        assets.cursor_probe.snapshot()
    };

    // 1. Center pixel -> Event Horizon Shadow (hitCode == 2.0, g == 0.0)
    let center = probe_at(0.50, 0.50, 1);
    assert!(
        center.valid
            && (center.data.world_hit[3] - 2.0).abs() < 0.1
            && center.data.metrics0[0].abs() < 1e-4
            && center.data.metrics0[1] < 2.5,
        "Expected horizon shadow at center (0.5, 0.5), got {center:?}"
    );

    // 2. Left equatorial disk pixel -> Accretion Disk (hitCode == 1.0, g > 0.2, T > 1000 K, tau > 0)
    let disk = probe_at(0.34, 0.50, 2);
    assert!(
        disk.valid
            && (disk.data.world_hit[3] - 1.0).abs() < 0.1
            && disk.data.metrics0[0] > 0.2
            && disk.data.metrics0[2] > 1000.0
            && disk.data.metrics0[3] > 0.0
            && disk.data.metrics0[1] > 2.0,
        "Expected accretion disk at (0.34, 0.50), got {disk:?}"
    );
}

#[test]
fn validate_fleet_cursor_probe_readback() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::renderer::SharedGpuAssets;
    use interstellar_desktop::sims::Simulation;
    use std::sync::Arc;

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("No GPU adapter available for Phase 16 fleet cursor probe test");

    let mut features = wgpu::Features::empty();
    let avail = adapter.features();
    if avail.contains(wgpu::Features::FLOAT32_FILTERABLE) {
        features |= wgpu::Features::FLOAT32_FILTERABLE;
    }
    if avail.contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE) {
        features |= wgpu::Features::RG11B10UFLOAT_RENDERABLE;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("phase16-fleet-probe-validation"),
        required_features: features,
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("Failed to create GPU device");

    let device = Arc::new(device);
    let queue = Arc::new(queue);
    let mut assets = SharedGpuAssets::new(
        device.clone(),
        queue.clone(),
        adapter.get_info(),
        false,
        None,
        None,
    );

    let w = 64u32;
    let h = 48u32;
    let storage_scene = assets.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fleet-probe-storage-scene"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let storage_view = storage_scene.create_view(&wgpu::TextureViewDescriptor::default());

    let rt_scene = assets.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fleet-probe-rt-scene"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: assets.scene_hdr_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let rt_view = rt_scene.create_view(&wgpu::TextureViewDescriptor::default());

    let mut sims: Vec<Box<dyn Simulation>> = vec![
        Box::new(interstellar_desktop::sims::blackhole::BlackholeSim::new(
            &mut assets,
        )),
        Box::new(interstellar_desktop::sims::wormhole::WormholeSim::new(
            &mut assets,
        )),
        Box::new(interstellar_desktop::sims::binary::BinaryBhSim::new(
            &mut assets,
        )),
        Box::new(interstellar_desktop::sims::warp::WarpDriveSim::new(
            &mut assets,
        )),
        Box::new(interstellar_desktop::sims::supernova::SupernovaSim::new(
            &mut assets,
        )),
        Box::new(interstellar_desktop::sims::pulsar::PulsarSim::new(
            &mut assets,
        )),
        Box::new(interstellar_desktop::sims::starflight::StarflightSim::new(
            &mut assets,
        )),
        Box::new(interstellar_desktop::sims::lens_cluster::LensClusterSim::new(&mut assets)),
        Box::new(interstellar_desktop::sims::tde::TdeSim::new(&mut assets)),
    ];

    assets.cursor_probe.set_enabled(true);
    let val_scope = assets
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    for (idx, sim) in sims.iter_mut().enumerate() {
        let id = sim.id();
        assert!(
            sim.supports_cursor_probe(),
            "Sim {:?} must report supports_cursor_probe() == true",
            id
        );
        assets.cursor_probe.set_cursor_normalized(0.5, 0.5, true);
        assets
            .cursor_probe
            .prepare_frame(&assets.queue, w, h, idx as u32 + 10, false);

        let target_view = if sim.requires_scene_storage() {
            &storage_view
        } else {
            &rt_view
        };
        let mut enc = assets
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        sim.encode_frame(
            &assets,
            &mut enc,
            target_view,
            w,
            h,
            idx as u32 + 10,
            [0.0, 0.0],
            0.016,
            true,
        );
        assets.cursor_probe.encode_readback(&mut enc);
        assets.queue.submit([enc.finish()]);
        assets.cursor_probe.after_submit();
        let _ = assets.device.poll(wgpu::PollType::wait_indefinitely());
        assets.cursor_probe.poll_completed();

        let snap = assets.cursor_probe.snapshot();
        assert!(
            snap.valid,
            "Expected valid CursorProbe readback for {:?}, got {:?}",
            id, snap
        );
        assert_eq!(
            snap.data.probe_meta[3].round() as u32,
            idx as u32 + 10,
            "Stale probe frame tag for {:?}",
            id
        );
        assert!(
            snap.data.metrics0.iter().all(|v| v.is_finite())
                && snap.data.metrics1.iter().all(|v| v.is_finite())
                && snap.data.world_hit.iter().all(|v| v.is_finite()),
            "Non-finite probe values for {:?}: {:?}",
            id,
            snap.data
        );
    }
    let err = pollster::block_on(val_scope.pop());
    assert!(
        err.is_none(),
        "Phase 16 fleet cursor probe validation error: {err:?}"
    );
}
