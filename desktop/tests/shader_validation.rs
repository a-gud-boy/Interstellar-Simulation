use interstellar_desktop::shaders;
use std::sync::{Mutex, MutexGuard};

/// Serializes headless `wgpu::Instance` / `Device` creation across integration
/// tests so software DX12 WARP (Windows CI) and Vulkan/Lavapipe drivers never
/// race on concurrent device lifecycles (`0xc0000005` / `SIGSEGV`).
static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    GPU_TEST_LOCK.lock().unwrap_or_else(|err| err.into_inner())
}

#[test]
fn validate_all_wgsl_shaders_with_naga() {
    let f32_caps =
        naga::valid::Capabilities::all().difference(naga::valid::Capabilities::SHADER_FLOAT16);
    let mut f32_validator =
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), f32_caps);

    for (name, source) in shaders::all_named() {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "Shader '{}' (f32) failed naga WGSL parse:\n{}",
                name,
                err.emit_to_string(source)
            )
        });
        f32_validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "Shader '{}' (f32) failed naga validation:\n{}",
                name,
                err.emit_to_string(source)
            )
        });
        println!("  [OK naga f32] {}", name);
    }

    let mut f16_validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    for (name, source) in shaders::post_f16_capable() {
        assert!(
            shaders::supports_shader_f16(source),
            "Expected promoted shader '{}' to support shader-f16",
            name
        );
        let transformed = shaders::apply_shader_f16(source, true);
        assert!(
            transformed.starts_with("enable f16;\n") && transformed.contains("alias Half = f16;"),
            "Expected apply_shader_f16('{}', true) to emit enable f16; and Half alias",
            name
        );
        let module = naga::front::wgsl::parse_str(transformed.as_ref()).unwrap_or_else(|err| {
            panic!(
                "Shader '{}' (f16) failed naga WGSL parse:\n{}",
                name,
                err.emit_to_string(transformed.as_ref())
            )
        });
        f16_validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "Shader '{}' (f16) failed naga validation:\n{}",
                name,
                err.emit_to_string(transformed.as_ref())
            )
        });
        println!("  [OK naga f16] {}", name);
    }

    for (name, source) in [
        ("post_taa", shaders::POST_TAA),
        ("post_composite", shaders::POST_COMPOSITE),
        ("post_histogram", shaders::POST_HISTOGRAM),
        ("post_exposure", shaders::POST_EXPOSURE),
        ("post_cinema_accum", shaders::POST_CINEMA_ACCUM),
        ("blackhole", shaders::BLACKHOLE),
        ("pulsar", shaders::PULSAR),
        ("starflight", shaders::STARFLIGHT),
    ] {
        let kept = shaders::apply_shader_f16(source, true);
        assert!(
            !kept.contains("enable f16;"),
            "Shader '{}' must remain strictly f32",
            name
        );
    }
}

#[test]
fn validate_all_wgsl_shaders_with_wgpu() {
    let _gpu_guard = gpu_test_lock();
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
                "Skipping wgpu runtime shader_validation (no hardware or software adapter available: {err:?}); pure-CPU naga validation already ran."
            );
            return;
        }
    };

    println!("Validating shaders on adapter: {:?}", adapter.get_info());

    let (device, _queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("shader-validation-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request wgpu device");

    for (name, source) in shaders::all_named() {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl((*source).into()),
        });
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Shader '{}' failed wgpu/naga validation: {:?}",
            name,
            err
        );
        println!("  [OK wgpu f32] {}", name);
    }

    if adapter.features().contains(wgpu::Features::SHADER_F16) {
        let (f16_device, _f16_queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("shader-validation-f16-device"),
                required_features: wgpu::Features::SHADER_F16,
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            }))
            .expect("Failed to request SHADER_F16 wgpu device");

        for (name, source) in shaders::post_f16_capable() {
            let f16_src = shaders::apply_shader_f16(source, true);
            let scope = f16_device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _module = f16_device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(f16_src.as_ref().into()),
            });
            let err = pollster::block_on(scope.pop());
            assert!(
                err.is_none(),
                "Shader '{}' (f16) failed wgpu validation: {:?}",
                name,
                err
            );
            println!("  [OK wgpu f16] {}", name);
        }
    }
}

#[test]
fn validate_auto_exposure_compute_pipeline() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::renderer::post::{ExposureState, PostPipeline};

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
                "Skipping validate_auto_exposure_compute_pipeline (no adapter available: {err:?})"
            );
            return;
        }
    };

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("auto-exposure-test-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request wgpu device");

    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("test-linear-clamp"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let mut post = PostPipeline::new(
        &device,
        &queue,
        sampler,
        wgpu::TextureFormat::Rgba8Unorm,
        128,
        128,
        1.0,
        1.0,
        1.0,
    );

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("exposure-readback"),
        size: std::mem::size_of::<ExposureState>() as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let run_step = |post: &mut PostPipeline, rgb: f64, dt: f32, snap: bool| -> ExposureState {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("auto-exp-test-enc"),
        });
        {
            let _clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fill-taa-rt"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &post.taa_rts[post.taa_read_idx].view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: rgb,
                            g: rgb,
                            b: rgb,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        post.encode_auto_exposure_step(&queue, &mut encoder, dt, snap);
        encoder.copy_buffer_to_buffer(
            post.exposure_state_buffer(),
            0,
            &staging,
            0,
            std::mem::size_of::<ExposureState>() as u64,
        );
        queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let state = {
            let view = slice
                .get_mapped_range()
                .expect("Failed to map exposure state buffer");
            *bytemuck::from_bytes::<ExposureState>(&view)
        };
        staging.unmap();
        state
    };

    // 1. Dark scene (luma=0.04) with snap=true -> adapted_exposure ~= 0.18 / 0.04 = 4.5
    let s_dark = run_step(&mut post, 0.04, 0.0, true);
    assert!(
        s_dark.flags > 0.5 && (s_dark.adapted_exposure - 4.5).abs() < 0.4,
        "Expected dark snap exposure ~4.5, got {s_dark:?}"
    );

    // 2. Bright scene (luma=1.5) with dt=0.05, snap=false -> monotonic step down toward 0.15
    let s_adapt = run_step(&mut post, 1.5, 0.05, false);
    assert!(
        s_adapt.adapted_exposure < s_dark.adapted_exposure
            && s_adapt.adapted_exposure > 0.15
            && (s_adapt.target_exposure - 0.15).abs() < 0.02,
        "Expected smooth downward adaptation toward 0.15, got {s_adapt:?}"
    );

    // 3. Bright scene with snap=true -> snaps directly to minExposure=0.15
    let s_bright_snap = run_step(&mut post, 1.5, 0.0, true);
    assert!(
        (s_bright_snap.adapted_exposure - 0.15).abs() < 0.02,
        "Expected bright snap exposure ~0.15, got {s_bright_snap:?}"
    );

    // 4. Pure black scene -> finite fallback target_exposure=1.0
    let s_black = run_step(&mut post, 0.0, 0.0, true);
    assert!(
        s_black.adapted_exposure.is_finite() && (s_black.target_exposure - 1.0).abs() < 0.01,
        "Expected finite black fallback exposure=1.0, got {s_black:?}"
    );
}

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

fn f16_to_f32(bits: u16) -> f32 {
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

#[test]
fn validate_compute_bloom_and_anamorphic_pipeline() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::renderer::post::{PostFrameParams, PostPipeline, PostTuning};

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
                "Skipping validate_compute_bloom_and_anamorphic_pipeline (no adapter available: {err:?})"
            );
            return;
        }
    };

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("bloom-compute-test-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request wgpu device");

    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("bloom-test-linear-clamp"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let mut post = PostPipeline::new(
        &device,
        &queue,
        sampler,
        wgpu::TextureFormat::Rgba8Unorm,
        128,
        128,
        1.0,
        1.0,
        1.0,
    );

    // Deterministic 128x128 Rgba16Float input with a 4x4 center impulse at rgb = 10.0 (f16 0x4900)
    const ONE_F16: u16 = 0x3c00;
    const TEN_F16: u16 = 0x4900;
    let mut src_u16 = vec![0_u16; 128 * 128 * 4];
    for y in 0..128_usize {
        for x in 0..128_usize {
            let idx = (y * 128 + x) * 4;
            let v = if (62..66).contains(&x) && (62..66).contains(&y) {
                TEN_F16
            } else {
                0
            };
            src_u16[idx] = v;
            src_u16[idx + 1] = v;
            src_u16[idx + 2] = v;
            src_u16[idx + 3] = ONE_F16;
        }
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &post.taa_rts[post.taa_read_idx].texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&src_u16),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(128 * 8),
            rows_per_image: Some(128),
        },
        wgpu::Extent3d {
            width: 128,
            height: 128,
            depth_or_array_layers: 1,
        },
    );

    let params = PostFrameParams {
        exposure: 1.0,
        bloom_intensity: 0.8,
        anamorphic_intensity: 0.8,
        paused: true,
        camera_moved: false,
        sim_time: 0.0,
        resolution_scale: 1.0,
        tuning: PostTuning::default(),
    };

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("bloom-compute-enc"),
    });
    post.encode_post_and_composite(&queue, &mut encoder, &params, false);
    queue.submit([encoder.finish()]);
    let val_err = pollster::block_on(scope.pop());
    assert!(
        val_err.is_none(),
        "Compute bloom/anamorphic encode hit validation error: {val_err:?}"
    );

    let readback_rgba16f = |tex: &wgpu::Texture, w: u32, h: u32| -> Vec<[f32; 4]> {
        let unpadded = w * 8;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom-readback-staging"),
            size: (padded as u64) * (h as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bloom-readback-copy"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice
            .get_mapped_range()
            .expect("Failed to map bloom staging");
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h as usize {
            let row_start = y * padded as usize;
            let row_bytes = &view[row_start..row_start + (w as usize) * 8];
            let words: &[u16] = bytemuck::cast_slice(row_bytes);
            for c in words.as_chunks::<4>().0 {
                out.push([
                    f16_to_f32(c[0]),
                    f16_to_f32(c[1]),
                    f16_to_f32(c[2]),
                    f16_to_f32(c[3]),
                ]);
            }
        }
        drop(view);
        staging.unmap();
        out
    };

    let bloom = readback_rgba16f(
        &post.bloom_up_rts[0].texture,
        post.bloom_up_rts[0].width,
        post.bloom_up_rts[0].height,
    );
    assert!(
        bloom
            .iter()
            .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[3].is_finite()),
        "Found non-finite texel in bloom_up_rts[0]"
    );
    let b_idx = |x: usize, y: usize| -> f32 {
        let p = bloom[y * post.bloom_up_rts[0].width as usize + x];
        0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
    };
    let b_center = b_idx(32, 32);
    let b_horiz = b_idx(24, 32);
    let b_vert = b_idx(32, 24);
    assert!(
        b_center > 0.25 && b_horiz > 1e-4 && b_vert > 1e-4,
        "Expected radial bloom glow around (32,32); got center={b_center}, h={b_horiz}, v={b_vert}"
    );

    let ana = readback_rgba16f(
        &post.ana_rt_b.texture,
        post.ana_rt_b.width,
        post.ana_rt_b.height,
    );
    assert!(
        ana.iter()
            .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[3].is_finite()),
        "Found non-finite texel in ana_rt_b"
    );
    let a_idx = |x: usize, y: usize| -> f32 {
        let p = ana[y * post.ana_rt_b.width as usize + x];
        0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
    };
    let a_center = a_idx(16, 16);
    let a_left = a_idx(6, 16);
    let a_right = a_idx(25, 16);
    let a_top = a_idx(16, 4);
    assert!(
        a_center > 0.002
            && a_left > 0.001
            && a_right > 0.001
            && (a_left - a_right).abs() < 1e-4
            && a_top < 1e-5,
        "Expected horizontal anamorphic streak at y=16; got center={a_center}, left={a_left}, right={a_right}, top={a_top}"
    );

    // Odd dimensions (127x95) validation check across full mip chain
    assert!(post.resize(&device, &queue, 127, 95, 1.0, 1.0, 1.0));
    let odd_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut odd_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("bloom-odd-enc"),
    });
    post.encode_post_and_composite(&queue, &mut odd_enc, &params, false);
    queue.submit([odd_enc.finish()]);
    let odd_err = pollster::block_on(odd_scope.pop());
    assert!(
        odd_err.is_none(),
        "Odd-dimension (127x95) compute bloom/anamorphic validation error: {odd_err:?}"
    );
}

#[test]
fn validate_cinema_accum_f32_precision() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::renderer::post::PostPipeline;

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
                "Skipping validate_cinema_accum_f32_precision (no adapter available: {err:?})"
            );
            return;
        }
    };

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("cinema-accum-test-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request wgpu device");

    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("cinema-test-linear-clamp"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let mut post = PostPipeline::new(
        &device,
        &queue,
        sampler,
        wgpu::TextureFormat::Rgba8Unorm,
        64,
        64,
        1.0,
        1.0,
        1.0,
    );

    let scene_fmt = post.scene_hdr_format;
    let write_scene_constant = |tex: &wgpu::Texture, val_f16: u16, r11: u32, b10: u32| {
        if scene_fmt == wgpu::TextureFormat::Rg11b10Ufloat {
            let packed: u32 = r11 | (r11 << 11) | (b10 << 22);
            let data = vec![packed; 64 * 64];
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(64 * 4),
                    rows_per_image: Some(64),
                },
                wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
            );
        } else {
            let mut data = vec![0_u16; 64 * 64 * 4];
            for px in data.as_chunks_mut::<4>().0 {
                px[0] = val_f16;
                px[1] = val_f16;
                px[2] = val_f16;
                px[3] = 0x3c00;
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(64 * 8),
                    rows_per_image: Some(64),
                },
                wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
            );
        }
    };

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

    // 128 samples at exact 1.0
    write_scene_constant(&post.scene_rt.texture, 0x3c00, 0x3c0, 0x1e0);
    let mut enc1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("cinema-accum-batch-1"),
    });
    for i in 0..128_u32 {
        assert!(post.encode_cinema_accum(&device, &queue, &mut enc1, i == 0));
    }
    queue.submit([enc1.finish()]);

    // 128 samples at exact 1.0625 (1 + 1/16): beyond f16 EMA precision at sample 128, exact in f32 accumBuf
    write_scene_constant(&post.scene_rt.texture, 0x3c40, 0x3c4, 0x1e2);
    let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("cinema-accum-batch-2"),
    });
    for _ in 0..128_u32 {
        assert!(post.encode_cinema_accum(&device, &queue, &mut enc2, false));
    }
    queue.submit([enc2.finish()]);

    let val_err = pollster::block_on(scope.pop());
    assert!(
        val_err.is_none(),
        "Cinema accum pipeline hit validation error: {val_err:?}"
    );
    assert_eq!(post.cinema_accum_samples(), 256);

    let accum_buf = post
        .cinema_accum_buffer()
        .expect("cinema_accum_buffer should be allocated after accumulation");
    let buf_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cinema-accum-buf-staging"),
        size: (64 * 64 * 16) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut copy_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("cinema-readback-copy"),
    });
    copy_enc.copy_buffer_to_buffer(accum_buf, 0, &buf_staging, 0, (64 * 64 * 16) as u64);

    let tex_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cinema-taa-tex-staging"),
        size: (64 * 8 * 64) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    copy_enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &post.taa_rts[post.taa_read_idx].texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &tex_staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(64 * 8),
                rows_per_image: Some(64),
            },
        },
        wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([copy_enc.finish()]);

    {
        let slice = buf_staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice
            .get_mapped_range()
            .expect("Failed to map cinema buf staging");
        let words: &[f32] = bytemuck::cast_slice(&view);
        for px in words.as_chunks::<4>().0 {
            assert!(
                (px[0] - 264.0).abs() < 1e-4
                    && (px[1] - 264.0).abs() < 1e-4
                    && (px[2] - 264.0).abs() < 1e-4
                    && (px[3] - 256.0).abs() < 1e-4,
                "Expected exact f32 accumulation [264, 264, 264, 256], got {px:?}"
            );
        }
    }
    buf_staging.unmap();

    {
        let slice = tex_staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice
            .get_mapped_range()
            .expect("Failed to map cinema tex staging");
        let words: &[u16] = bytemuck::cast_slice(&view);
        for c in words.as_chunks::<4>().0 {
            let r = f16_to_f32(c[0]);
            let g = f16_to_f32(c[1]);
            let b = f16_to_f32(c[2]);
            let a = f16_to_f32(c[3]);
            assert!(
                (r - 1.03125).abs() < 1e-3
                    && (g - 1.03125).abs() < 1e-3
                    && (b - 1.03125).abs() < 1e-3
                    && (a - 1.0).abs() < 1e-3,
                "Expected resolved mean [1.03125, 1.03125, 1.03125, 1.0], got [{r}, {g}, {b}, {a}]"
            );
        }
    }
    tex_staging.unmap();

    // Verify reset_flag resets accumulation to sample count 1 and release_cinema_accum frees the buffer
    write_scene_constant(&post.scene_rt.texture, 0x4000, 0x400, 0x200);
    let mut enc_reset = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("cinema-accum-reset"),
    });
    assert!(post.encode_cinema_accum(&device, &queue, &mut enc_reset, true));
    let accum_buf_after = post
        .cinema_accum_buffer()
        .expect("cinema_accum_buffer should stay active on reset");
    enc_reset.copy_buffer_to_buffer(accum_buf_after, 0, &buf_staging, 0, 16);
    queue.submit([enc_reset.finish()]);
    {
        let slice = buf_staging.slice(0..16);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice
            .get_mapped_range()
            .expect("Failed to map cinema reset staging");
        let words: &[f32] = bytemuck::cast_slice(&view);
        assert!(
            (words[0] - 2.0).abs() < 1e-4
                && (words[1] - 2.0).abs() < 1e-4
                && (words[2] - 2.0).abs() < 1e-4
                && (words[3] - 1.0).abs() < 1e-4,
            "Expected reset f32 accumulation [2, 2, 2, 1], got {words:?}"
        );
    }
    buf_staging.unmap();

    assert_eq!(post.cinema_accum_samples(), 1);
    post.release_cinema_accum();
    assert!(post.cinema_accum_buffer().is_none());
    assert_eq!(post.cinema_accum_samples(), 0);
}

#[test]
fn validate_reprojected_taa_motion_and_disocclusion() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::renderer::post::{FramePlan, PostPipeline, TaaCameraFrame};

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
                "Skipping validate_reprojected_taa_motion_and_disocclusion (no adapter available: {err:?})"
            );
            return;
        }
    };

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("taa-reproj-test-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request wgpu device");

    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("taa-reproj-linear-clamp"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let w = 64_u32;
    let h = 64_u32;
    let mut post = PostPipeline::new(
        &device,
        &queue,
        sampler,
        wgpu::TextureFormat::Rgba8Unorm,
        w,
        h,
        1.0,
        1.0,
        1.0,
    );
    let scene_fmt = post.scene_hdr_format;
    assert!(
        scene_fmt == wgpu::TextureFormat::Rg11b10Ufloat
            || scene_fmt == wgpu::TextureFormat::Rgba16Float
    );

    let encode_f11 = |v: f32| -> u32 {
        if v <= 0.0 {
            0
        } else if (v - 1.0).abs() < 1e-4 {
            0x3c0
        } else if (v - 2.0).abs() < 1e-4 {
            0x400
        } else {
            0x440
        }
    };
    let encode_f10 = |v: f32| -> u32 {
        if v <= 0.0 {
            0
        } else if (v - 1.0).abs() < 1e-4 {
            0x1e0
        } else if (v - 2.0).abs() < 1e-4 {
            0x200
        } else {
            0x220
        }
    };
    let encode_f16 = |v: f32| -> u16 {
        if v <= 0.0 {
            0
        } else if (v - 1.0).abs() < 1e-4 {
            0x3c00
        } else if (v - 2.0).abs() < 1e-4 {
            0x4000
        } else {
            0x4400
        }
    };

    let write_scene_fn = |tex: &wgpu::Texture, f: &dyn Fn(usize, usize) -> f32| {
        if scene_fmt == wgpu::TextureFormat::Rg11b10Ufloat {
            let mut buf = vec![0_u32; (w * h) as usize];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let v = f(x, y);
                    let r11 = encode_f11(v);
                    let g11 = encode_f11(v);
                    let b10 = encode_f10(v);
                    buf[y * w as usize + x] = r11 | (g11 << 11) | (b10 << 22);
                }
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&buf),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        } else {
            let mut buf = vec![0_u16; (w * h * 4) as usize];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let v = encode_f16(f(x, y));
                    let idx = (y * w as usize + x) * 4;
                    buf[idx] = v;
                    buf[idx + 1] = v;
                    buf[idx + 2] = v;
                    buf[idx + 3] = 0x3c00;
                }
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&buf),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 8),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
    };

    let read_taa_px = |post_ref: &PostPipeline| -> Vec<[f32; 4]> {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("taa-reproj-staging"),
            size: (w * 8 * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut copy_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("taa-reproj-copy"),
        });
        copy_enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &post_ref.taa_rts[post_ref.taa_read_idx].texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 8),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([copy_enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice.get_mapped_range().expect("Failed to map TAA staging");
        let words: &[u16] = bytemuck::cast_slice(&view);
        words
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                [
                    f16_to_f32(c[0]),
                    f16_to_f32(c[1]),
                    f16_to_f32(c[2]),
                    f16_to_f32(c[3]),
                ]
            })
            .collect()
    };

    let fov_y = std::f32::consts::FRAC_PI_2;
    let theta = 0.25_f32.atan();
    let sin_t = theta.sin();
    let cos_t = theta.cos();

    let cam_prev_rot =
        TaaCameraFrame::rotation_only([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], fov_y);
    let cam_cur_rot = TaaCameraFrame::rotation_only(
        [cos_t, 0.0, -sin_t],
        [0.0, 1.0, 0.0],
        [sin_t, 0.0, cos_t],
        fov_y,
    );

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

    // Part A + B: Yaw rotation + off-screen disocclusion rejection
    // Frame 1 (seed history): bright 7x7 patch around center (32, 32) = 2.0, plus bright right border (x >= 60) = 4.0
    write_scene_fn(&post.scene_rt.texture, &|x, y| {
        if (29..=35).contains(&x) && (29..=35).contains(&y) {
            2.0
        } else if x >= 60 {
            4.0
        } else {
            0.0
        }
    });
    post.set_camera_frame(Some(cam_prev_rot));
    let mut enc1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("taa-reproj-enc1"),
    });
    post.encode_taa(
        &device,
        &queue,
        &mut enc1,
        &FramePlan {
            run_raytrace: true,
            run_post: true,
            jitter: [0.0, 0.0],
            blend_factor: 1.0,
            is_progressive: false,
        },
    );
    queue.submit([enc1.finish()]);

    // Frame 2 (yaw right by atan(0.25) -> center feature shifts from x=32 to x=24):
    // Put a 3x3 ring of 2.0 around x=24, y=32 with center pixel (24,32) = 0.0 (jittered dark center)
    // Put a 3x3 ring of 2.0 around off-screen-disoccluded edge (58,32) with center (58,32) = 0.0
    write_scene_fn(&post.scene_rt.texture, &|x, y| {
        let in_shifted = (23..=25).contains(&x) && (31..=33).contains(&y) && !(x == 24 && y == 32);
        let in_edge = (57..=59).contains(&x) && (31..=33).contains(&y) && !(x == 58 && y == 32);
        if in_shifted || in_edge { 2.0 } else { 0.0 }
    });
    post.set_camera_frame(Some(cam_cur_rot));
    let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("taa-reproj-enc2"),
    });
    post.encode_taa(
        &device,
        &queue,
        &mut enc2,
        &FramePlan {
            run_raytrace: true,
            run_post: true,
            jitter: [0.0, 0.0],
            blend_factor: 0.28,
            is_progressive: false,
        },
    );
    queue.submit([enc2.finish()]);

    let px_rot = read_taa_px(&post);
    for c in &px_rot {
        assert!(
            c.iter().all(|v| v.is_finite()),
            "Non-finite TAA output: {c:?}"
        );
    }
    let shifted_val = px_rot[32 * w as usize + 24][0];
    let old_spot_val = px_rot[32 * w as usize + 32][0];
    let edge_disocc_val = px_rot[32 * w as usize + 58][0];
    assert!(
        shifted_val > 0.70,
        "Expected reprojected history at rotated pixel (24, 32) > 0.70, got {shifted_val}"
    );
    assert!(
        old_spot_val < 1e-4,
        "Expected zero ghosting at old pixel (32, 32), got {old_spot_val}"
    );
    assert!(
        edge_disocc_val < 1e-4,
        "Expected off-screen disocclusion rejection at (58, 32) to equal current (0.0), got {edge_disocc_val}"
    );

    // Part C: Orbital focus-plane parallax retains centered subject around origin
    post.reset_accumulation(true);
    let cam_prev_orb = TaaCameraFrame::from_axes(
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -10.0],
        fov_y,
    );
    let cam_cur_orb = TaaCameraFrame::from_axes(
        [cos_t, 0.0, -sin_t],
        [0.0, 1.0, 0.0],
        [sin_t, 0.0, cos_t],
        [-10.0 * sin_t, 0.0, -10.0 * cos_t],
        fov_y,
    );

    // Seed Frame 1 with centered subject around (32, 32) = 4.0 (while x=40 is 0.0)
    write_scene_fn(&post.scene_rt.texture, &|x, y| {
        if (29..=35).contains(&x) && (29..=35).contains(&y) {
            4.0
        } else {
            0.0
        }
    });
    post.set_camera_frame(Some(cam_prev_orb));
    let mut enc3 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("taa-orbit-enc3"),
    });
    post.encode_taa(
        &device,
        &queue,
        &mut enc3,
        &FramePlan {
            run_raytrace: true,
            run_post: true,
            jitter: [0.0, 0.0],
            blend_factor: 1.0,
            is_progressive: false,
        },
    );
    queue.submit([enc3.finish()]);

    // Frame 2: center subject remains at (32, 32) during orbital sweep; center pixel (32, 32) = 1.0 surrounded by 4.0 ring
    write_scene_fn(&post.scene_rt.texture, &|x, y| {
        if x == 32 && y == 32 {
            1.0
        } else if (31..=33).contains(&x) && (31..=33).contains(&y) {
            4.0
        } else {
            0.0
        }
    });
    post.set_camera_frame(Some(cam_cur_orb));
    let mut enc4 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("taa-orbit-enc4"),
    });
    post.encode_taa(
        &device,
        &queue,
        &mut enc4,
        &FramePlan {
            run_raytrace: true,
            run_post: true,
            jitter: [0.0, 0.0],
            blend_factor: 0.28,
            is_progressive: false,
        },
    );
    queue.submit([enc4.finish()]);

    let val_err = pollster::block_on(scope.pop());
    assert!(
        val_err.is_none(),
        "Reprojected TAA pipeline hit validation error: {val_err:?}"
    );

    let px_orb = read_taa_px(&post);
    let orb_center = px_orb[32 * w as usize + 32][0];
    assert!(
        orb_center > 2.20,
        "Expected orbital focus-plane reprojection to preserve center subject > 2.20, got {orb_center}"
    );
}

#[test]
fn validate_shader_f16_post_pipeline_parity() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::renderer::post::{PostFrameParams, PostPipeline, PostTuning};
    use interstellar_desktop::renderer::{optional_device_features, readback_rgba8_texture};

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
            eprintln!("Skipping validate_shader_f16_post_pipeline_parity (no adapter: {err:?})");
            return;
        }
    };

    let required_features = optional_device_features(&adapter, false);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("f16-parity-device"),
        required_features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request wgpu device");

    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("f16-parity-sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let has_f16 = device.features().contains(wgpu::Features::SHADER_F16);
    let mut post_f32 = PostPipeline::new_with_f16(
        &device,
        &queue,
        sampler.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        128,
        128,
        1.0,
        1.0,
        1.0,
        Some(false),
    );
    assert!(!post_f32.shader_f16);

    let mut post_auto = PostPipeline::new_with_f16(
        &device,
        &queue,
        sampler,
        wgpu::TextureFormat::Rgba8Unorm,
        128,
        128,
        1.0,
        1.0,
        1.0,
        None,
    );
    assert_eq!(post_auto.shader_f16, has_f16);

    if !has_f16 {
        eprintln!("Adapter does not expose SHADER_F16; verified f32 fallback path only.");
        return;
    }

    let f32_to_f16_bits = |val: f32| -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = bits & 0x7fffff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
    };

    let w = 128_u32;
    let h = 128_u32;
    let mut hdr_u16 = vec![0_u16; (w * h * 4) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * w as usize + x) * 4;
            if x == 12 && y == 12 {
                // Intentional f16 NaN + +Inf payload to test sanitizer parity
                hdr_u16[idx] = 0x7e00;
                hdr_u16[idx + 1] = 0x7c00;
                hdr_u16[idx + 2] = 0x7e00;
                hdr_u16[idx + 3] = 0x3c00;
            } else {
                let (r, g, b) = if (60..68).contains(&x) && (60..68).contains(&y) {
                    (14.0_f32, 9.5_f32, 6.0_f32)
                } else if (48..56).contains(&x) && (60..68).contains(&y) {
                    (4.5_f32, 3.2_f32, 2.0_f32)
                } else if (20..40).contains(&x) && (20..40).contains(&y) {
                    (0.8_f32, 0.6_f32, 0.4_f32)
                } else {
                    (0.02_f32, 0.03_f32, 0.05_f32)
                };
                hdr_u16[idx] = f32_to_f16_bits(r);
                hdr_u16[idx + 1] = f32_to_f16_bits(g);
                hdr_u16[idx + 2] = f32_to_f16_bits(b);
                hdr_u16[idx + 3] = 0x3c00;
            }
        }
    }

    let params = PostFrameParams {
        exposure: 1.0,
        bloom_intensity: 1.0,
        anamorphic_intensity: 1.0,
        paused: true,
        camera_moved: false,
        sim_time: 0.0,
        resolution_scale: 1.0,
        tuning: PostTuning::default(),
    };

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    for pipe in [&mut post_f32, &mut post_auto] {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &pipe.taa_rts[pipe.taa_read_idx].texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&hdr_u16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 8),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("f16-parity-enc"),
        });
        pipe.encode_post_and_composite(&queue, &mut enc, &params, false);
        queue.submit([enc.finish()]);
    }
    let val_err = pollster::block_on(scope.pop());
    assert!(
        val_err.is_none(),
        "f16 post parity hit validation error: {val_err:?}"
    );

    let readback_rgba16f = |tex: &wgpu::Texture, rw: u32, rh: u32| -> Vec<[f32; 4]> {
        let unpadded = rw * 8;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("f16-parity-staging"),
            size: (padded as u64) * (rh as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("f16-parity-copy"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(rh),
                },
            },
            wgpu::Extent3d {
                width: rw,
                height: rh,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice
            .get_mapped_range()
            .expect("Failed to map f16 parity staging");
        let mut out = Vec::with_capacity((rw * rh) as usize);
        for y in 0..rh as usize {
            let row_start = y * padded as usize;
            let row_bytes = &view[row_start..row_start + (rw as usize) * 8];
            let words: &[u16] = bytemuck::cast_slice(row_bytes);
            for c in words.as_chunks::<4>().0 {
                out.push([
                    f16_to_f32(c[0]),
                    f16_to_f32(c[1]),
                    f16_to_f32(c[2]),
                    f16_to_f32(c[3]),
                ]);
            }
        }
        drop(view);
        staging.unmap();
        out
    };

    let check_hdr_parity = |label: &str, a: &[[f32; 4]], b: &[[f32; 4]]| {
        assert_eq!(a.len(), b.len());
        let mut max_diff = 0.0_f32;
        let mut max_rel_diff = 0.0_f32;
        let mut sum_diff = 0.0_f64;
        let mut max_energy = 0.0_f32;
        for (pa, pb) in a.iter().zip(b.iter()) {
            for c in 0..3 {
                assert!(
                    pa[c].is_finite() && pb[c].is_finite(),
                    "{label} produced non-finite pixel"
                );
                max_energy = max_energy.max(pa[c]);
                let d = (pa[c] - pb[c]).abs();
                let rel = d / pa[c].abs().max(1.0);
                max_diff = max_diff.max(d);
                max_rel_diff = max_rel_diff.max(rel);
                sum_diff += d as f64;
            }
        }
        let mean_diff = sum_diff / ((a.len() * 3) as f64);
        println!(
            "[{label} f16 vs f32] max_energy={max_energy:.4} max_diff={max_diff:.6} max_rel_diff={max_rel_diff:.6} mean_diff={mean_diff:.6}"
        );
        assert!(max_energy > 0.1, "{label} had trivial energy {max_energy}");
        assert!(
            max_rel_diff < 0.005,
            "{label} max_rel_diff {max_rel_diff} >= 0.005"
        );
        assert!(mean_diff < 0.003, "{label} mean_diff {mean_diff} >= 0.003");
    };

    let bloom32 = readback_rgba16f(
        &post_f32.bloom_up_rts[0].texture,
        post_f32.bloom_up_rts[0].width,
        post_f32.bloom_up_rts[0].height,
    );
    let bloom16 = readback_rgba16f(
        &post_auto.bloom_up_rts[0].texture,
        post_auto.bloom_up_rts[0].width,
        post_auto.bloom_up_rts[0].height,
    );
    check_hdr_parity("bloom_up_0", &bloom32, &bloom16);

    let ana32 = readback_rgba16f(
        &post_f32.ana_rt_b.texture,
        post_f32.ana_rt_b.width,
        post_f32.ana_rt_b.height,
    );
    let ana16 = readback_rgba16f(
        &post_auto.ana_rt_b.texture,
        post_auto.ana_rt_b.width,
        post_auto.ana_rt_b.height,
    );
    check_hdr_parity("ana_rt_b", &ana32, &ana16);

    let comp32 = readback_rgba8_texture(&device, &queue, &post_f32.composite_rt.texture, w, h);
    let comp16 = readback_rgba8_texture(&device, &queue, &post_auto.composite_rt.texture, w, h);
    let mut max_u8_diff = 0_u8;
    let mut mse = 0.0_f64;
    for (p32, p16) in comp32
        .as_chunks::<4>()
        .0
        .iter()
        .zip(comp16.as_chunks::<4>().0.iter())
    {
        for c in 0..3 {
            let d = p32[c].abs_diff(p16[c]);
            max_u8_diff = max_u8_diff.max(d);
            mse += (d as f64) * (d as f64);
        }
    }
    mse /= (w as f64) * (h as f64) * 3.0;
    let psnr = if mse == 0.0 {
        99.9
    } else {
        10.0 * ((255.0_f64 * 255.0_f64) / mse).log10()
    };
    println!("[composite_rt f16 vs f32] max_u8_diff={max_u8_diff} PSNR={psnr:.2} dB");
    assert!(
        max_u8_diff <= 2,
        "composite_rt max_u8_diff {max_u8_diff} > 2"
    );
    assert!(psnr > 50.0, "composite_rt PSNR {psnr:.2} <= 50.0 dB");
}

#[test]
fn validate_adaptive_tile_classify_and_indirect_refine() {
    let _gpu_guard = gpu_test_lock();
    use std::sync::Arc;

    use interstellar_desktop::renderer::SharedGpuAssets;
    use interstellar_desktop::renderer::adaptive_tiles::AdaptiveTilePass;
    use interstellar_desktop::renderer::post::{PostPipeline, RenderTarget};
    use interstellar_desktop::sims::wormhole::WormholeSim;
    use interstellar_desktop::sims::{SimInput, Simulation};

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
            eprintln!("Skipping validate_adaptive_tile_classify_and_indirect_refine ({err:?})");
            return;
        }
    };

    let required_features =
        interstellar_desktop::renderer::optional_device_features(&adapter, false);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("adaptive-tile-test-device"),
        required_features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request wgpu device");

    let device = Arc::new(device);
    let queue = Arc::new(queue);

    // 1. Synthetic 64x64 texture (8x8 = 64 tiles): expect ONLY tile (2,1) (contrast edge) and tile (5,6) (curv hint)
    let w = 64_u32;
    let h = 64_u32;
    let scene_tex = RenderTarget::new(
        &device,
        "adaptive-synthetic-scene",
        w,
        h,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::STORAGE_BINDING,
    );

    let mut pixels = vec![0_u16; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            let tx = x / 8;
            let ty = y / 8;
            if tx == 2 && ty == 1 && (x % 8) >= 4 {
                // Sharp luminance step -> contrast > threshold
                pixels[idx] = 0x3e00; // 1.5
                pixels[idx + 1] = 0x3e00;
                pixels[idx + 2] = 0x3e00;
                pixels[idx + 3] = 0x0000;
            } else if tx == 5 && ty == 6 {
                // High photon-sphere curvature hint in alpha channel
                pixels[idx] = 0x2400; // 0.015625
                pixels[idx + 1] = 0x2400;
                pixels[idx + 2] = 0x2400;
                pixels[idx + 3] = 0x3b00; // 0.875
            } else {
                // Flat dim sky
                pixels[idx] = 0x2400;
                pixels[idx + 1] = 0x2400;
                pixels[idx + 2] = 0x2400;
                pixels[idx + 3] = 0x0000;
            }
        }
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &scene_tex.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&pixels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 8),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );

    let mut tile_pass = AdaptiveTilePass::new(&device, &queue);
    tile_pass.ensure_size(&device, &queue, w, h);

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("synthetic-tile-classify-enc"),
    });
    tile_pass.encode_classify(&device, &mut enc, &scene_tex.view, None);
    let args_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("synthetic-args-staging"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let worklist_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("synthetic-worklist-staging"),
        size: (tile_pass.total_tiles() as u64) * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_buffer_to_buffer(tile_pass.dispatch_args_buffer(), 0, &args_staging, 0, 16);
    enc.copy_buffer_to_buffer(
        tile_pass.tile_worklist_buffer(),
        0,
        &worklist_staging,
        0,
        (tile_pass.total_tiles() as u64) * 4,
    );
    queue.submit([enc.finish()]);
    let syn_err = pollster::block_on(scope.pop());
    assert!(
        syn_err.is_none(),
        "Synthetic tile_classify validation error: {syn_err:?}"
    );

    {
        let slice = args_staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice
            .get_mapped_range()
            .expect("Failed to map args staging");
        let words: &[u32] = bytemuck::cast_slice(&view);
        assert_eq!(
            words[0], 2,
            "Expected strictly 2 flagged tiles, got {}",
            words[0]
        );
        assert_eq!(words[1], 1);
        assert_eq!(words[2], 1);
    }
    args_staging.unmap();

    {
        let slice = worklist_staging.slice(0..8);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice
            .get_mapped_range()
            .expect("Failed to map worklist staging");
        let words: &[u32] = bytemuck::cast_slice(&view);
        let mut coords: Vec<(u32, u32)> = words
            .iter()
            .map(|&packed| (packed & 0xFFFF, packed >> 16))
            .collect();
        coords.sort_unstable();
        assert_eq!(
            coords,
            vec![(2, 1), (5, 6)],
            "Worklist coordinates did not match exact flagged tiles"
        );
    }
    worklist_staging.unmap();

    // 2. End-to-end WormholeSim compute primary -> tile_classify -> dispatchWorkgroupsIndirect cs_refine
    let mut assets = SharedGpuAssets::new(
        device.clone(),
        queue.clone(),
        adapter.get_info(),
        false,
        None,
        None,
    );
    let mut wormhole = WormholeSim::new(&mut assets);
    assert!(wormhole.requires_scene_storage());
    let _ = wormhole.step(
        0.0,
        &SimInput {
            viewport_w: 128.0,
            viewport_h: 72.0,
            ..Default::default()
        },
    );

    let mut post = PostPipeline::new(
        &assets.device,
        &assets.queue,
        assets.s_linear_clamp.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        128,
        72,
        1.0,
        1.0,
        1.0,
    );
    post.set_scene_storage_required(&assets.device, wormhole.requires_scene_storage());

    let wh_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut wh_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wormhole-adaptive-e2e-enc"),
    });
    wormhole.encode_frame(
        &assets,
        &mut wh_enc,
        &post.scene_rt.view,
        post.render_width,
        post.render_height,
        1,
        [0.0, 0.0],
        0.0,
        true,
    );
    let wh_args_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wh-args-staging"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    wh_enc.copy_buffer_to_buffer(
        wormhole.adaptive_tiles().dispatch_args_buffer(),
        0,
        &wh_args_staging,
        0,
        16,
    );
    let scene_bytes = (post.render_width * post.render_height * 8) as u64;
    let scene_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wh-scene-staging"),
        size: scene_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    wh_enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &post.scene_rt.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &scene_staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(post.render_width * 8),
                rows_per_image: Some(post.render_height),
            },
        },
        wgpu::Extent3d {
            width: post.render_width,
            height: post.render_height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([wh_enc.finish()]);
    let wh_err = pollster::block_on(wh_scope.pop());
    assert!(
        wh_err.is_none(),
        "Wormhole compute + indirect refine hit validation error: {wh_err:?}"
    );

    {
        let slice = wh_args_staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice
            .get_mapped_range()
            .expect("Failed to map wormhole dispatch args");
        let words: &[u32] = bytemuck::cast_slice(&view);
        let flagged = words[0];
        let total = wormhole.adaptive_tiles().total_tiles();
        println!(
            "[wormhole adaptive tiles 128x72] flagged={flagged}/{total} y={} z={}",
            words[1], words[2]
        );
        assert!(
            flagged > 0 && flagged < total && words[1] == 1 && words[2] == 1,
            "Expected selective wormhole tile refinement (0 < flagged < {total}), got {:?}",
            words
        );
    }
    wh_args_staging.unmap();

    {
        let slice = scene_staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice
            .get_mapped_range()
            .expect("Failed to map wormhole scene_rt");
        let words: &[u16] = bytemuck::cast_slice(&view);
        let mut max_rgb = 0.0_f32;
        let mut max_curv = 0.0_f32;
        for c in words.as_chunks::<4>().0 {
            let r = f16_to_f32(c[0]);
            let g = f16_to_f32(c[1]);
            let b = f16_to_f32(c[2]);
            let a = f16_to_f32(c[3]);
            assert!(
                r.is_finite() && g.is_finite() && b.is_finite() && a.is_finite(),
                "Non-finite HDR pixel in wormhole scene_rt"
            );
            max_rgb = max_rgb.max(r).max(g).max(b);
            max_curv = max_curv.max(a);
        }
        assert!(
            max_rgb > 0.1 && max_curv > 0.5,
            "Expected non-trivial wormhole HDR radiance ({max_rgb}) & curvature ({max_curv})"
        );
    }
    scene_staging.unmap();
}

#[test]
fn validate_lens_cluster_compute_field_and_caustic_bake() {
    let _gpu_guard = gpu_test_lock();
    use std::sync::Arc;

    use interstellar_desktop::renderer::SharedGpuAssets;
    use interstellar_desktop::renderer::post::PostPipeline;
    use interstellar_desktop::sims::lens_cluster::{FIELD_GRID_SIZE, LensClusterSim};
    use interstellar_desktop::sims::{SimInput, Simulation};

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
            eprintln!("Skipping validate_lens_cluster_compute_field_and_caustic_bake ({err:?})");
            return;
        }
    };

    let required_features =
        interstellar_desktop::renderer::optional_device_features(&adapter, false);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("lens-bake-test-device"),
        required_features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request wgpu device");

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
    let mut lens = LensClusterSim::new(&mut assets);
    let post = PostPipeline::new(
        &assets.device,
        &assets.queue,
        assets.s_linear_clamp.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        128,
        72,
        1.0,
        1.0,
        1.0,
    );

    let readback_field_map = |tex: &wgpu::Texture| -> Vec<[f32; 4]> {
        let row_bytes = FIELD_GRID_SIZE * 16;
        let padded = row_bytes.div_ceil(256) * 256;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lens-field-staging"),
            size: (padded * FIELD_GRID_SIZE) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lens-field-copy-enc"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(FIELD_GRID_SIZE),
                },
            },
            wgpu::Extent3d {
                width: FIELD_GRID_SIZE,
                height: FIELD_GRID_SIZE,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice
            .get_mapped_range()
            .expect("Failed to map field map staging");
        let mut out = Vec::with_capacity((FIELD_GRID_SIZE * FIELD_GRID_SIZE) as usize);
        for y in 0..FIELD_GRID_SIZE as usize {
            let start = y * padded as usize;
            let row: &[f32] = bytemuck::cast_slice(&view[start..start + row_bytes as usize]);
            for c in row.as_chunks::<4>().0 {
                out.push(*c);
            }
        }
        drop(view);
        staging.unmap();
        out
    };

    let readback_caustic_map = |tex: &wgpu::Texture| -> Vec<[f32; 4]> {
        let row_bytes = FIELD_GRID_SIZE * 8;
        let padded = row_bytes.div_ceil(256) * 256;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lens-caustic-staging"),
            size: (padded * FIELD_GRID_SIZE) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lens-caustic-copy-enc"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(FIELD_GRID_SIZE),
                },
            },
            wgpu::Extent3d {
                width: FIELD_GRID_SIZE,
                height: FIELD_GRID_SIZE,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice
            .get_mapped_range()
            .expect("Failed to map caustic map staging");
        let mut out = Vec::with_capacity((FIELD_GRID_SIZE * FIELD_GRID_SIZE) as usize);
        for y in 0..FIELD_GRID_SIZE as usize {
            let start = y * padded as usize;
            let words: &[u16] = bytemuck::cast_slice(&view[start..start + row_bytes as usize]);
            for c in words.as_chunks::<4>().0 {
                out.push([
                    f16_to_f32(c[0]),
                    f16_to_f32(c[1]),
                    f16_to_f32(c[2]),
                    f16_to_f32(c[3]),
                ]);
            }
        }
        drop(view);
        staging.unmap();
        out
    };

    // 1. Point Mass preset -> analytical deflection check near (thetaE, 0)
    lens.apply_preset(0);
    let _ = lens.step(
        0.0,
        &SimInput {
            viewport_w: 128.0,
            viewport_h: 72.0,
            ..Default::default()
        },
    );
    let scope1 = device.push_error_scope(wgpu::ErrorFilter::Validation);
    {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lens-pm-bake-enc"),
        });
        lens.encode_frame(
            &assets,
            &mut enc,
            &post.scene_rt.view,
            post.render_width,
            post.render_height,
            1,
            [0.0, 0.0],
            0.0,
            true,
        );
        queue.submit([enc.finish()]);
    }
    let err1 = pollster::block_on(scope1.pop());
    assert!(
        err1.is_none(),
        "Point mass lens bake validation error: {err1:?}"
    );

    let pm_field = readback_field_map(lens.field_map_texture());
    assert!(
        pm_field.iter().all(|p| p.iter().all(|v| v.is_finite())),
        "Non-finite values in baked lens field_map"
    );
    let half_ext = (5.8_f32 * 2.10_f32).max(10.0_f32);
    let ix = (((0.5 + 2.10 / (2.0 * half_ext)) * (FIELD_GRID_SIZE as f32) - 0.5).round() as usize)
        .min((FIELD_GRID_SIZE - 1) as usize);
    let iy = (FIELD_GRID_SIZE as usize) / 2;
    let sample_pm = pm_field[iy * (FIELD_GRID_SIZE as usize) + ix];
    assert!(
        (sample_pm[0] - 2.10).abs() < 0.12 && sample_pm[1].abs() < 0.12,
        "Expected Point Mass alpha ~= (2.10, 0), got ({}, {})",
        sample_pm[0],
        sample_pm[1]
    );

    // 2. SIE Einstein Cross preset -> check non-zero marching-squares caustic splats + custom clump
    lens.apply_preset(1);
    let _ = lens.step(
        0.0,
        &SimInput {
            viewport_w: 128.0,
            viewport_h: 72.0,
            ..Default::default()
        },
    );
    let scope2 = device.push_error_scope(wgpu::ErrorFilter::Validation);
    {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lens-sie-bake-enc"),
        });
        lens.encode_frame(
            &assets,
            &mut enc,
            &post.scene_rt.view,
            post.render_width,
            post.render_height,
            2,
            [0.0, 0.0],
            0.0,
            false,
        );
        queue.submit([enc.finish()]);
    }
    let err2 = pollster::block_on(scope2.pop());
    assert!(
        err2.is_none(),
        "SIE lens caustic bake validation error: {err2:?}"
    );

    let caustics = readback_caustic_map(lens.caustic_map_texture());
    let mut max_caustic_r = 0.0_f32;
    for p in &caustics {
        assert!(
            p.iter().all(|v| v.is_finite()),
            "Non-finite texel in caustic_map"
        );
        max_caustic_r = max_caustic_r.max(p[0]);
    }
    assert!(
        max_caustic_r > 0.05,
        "Expected non-zero tangential caustic intensity in SIE caustic_map, got {max_caustic_r}"
    );

    let field_before_clump = readback_field_map(lens.field_map_texture());
    lens.add_custom_clump(1.0, 0.0, 0.25);
    let scope3 = device.push_error_scope(wgpu::ErrorFilter::Validation);
    {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lens-clump-bake-enc"),
        });
        lens.encode_frame(
            &assets,
            &mut enc,
            &post.scene_rt.view,
            post.render_width,
            post.render_height,
            3,
            [0.0, 0.0],
            0.0,
            false,
        );
        queue.submit([enc.finish()]);
    }
    let err3 = pollster::block_on(scope3.pop());
    assert!(
        err3.is_none(),
        "Custom clump lens bake validation error: {err3:?}"
    );
    let field_after_clump = readback_field_map(lens.field_map_texture());
    let max_delta = field_before_clump
        .iter()
        .zip(field_after_clump.iter())
        .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
        .fold(0.0_f32, f32::max);
    assert!(
        max_delta > 0.05,
        "Expected custom mass clump to modify baked deflection field significantly (max_delta={max_delta})"
    );
    let _ = post.render_width;
}

#[test]
fn validate_supernova_3d_shadow_lut_bake() {
    let _gpu_guard = gpu_test_lock();
    use std::sync::Arc;

    use interstellar_desktop::renderer::SharedGpuAssets;
    use interstellar_desktop::renderer::post::PostPipeline;
    use interstellar_desktop::sims::supernova::{REMNANT_LUT_SIZE, SupernovaSim};
    use interstellar_desktop::sims::{SimInput, Simulation};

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
            eprintln!("Skipping validate_supernova_3d_shadow_lut_bake ({err:?})");
            return;
        }
    };

    let required_features =
        interstellar_desktop::renderer::optional_device_features(&adapter, false);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("supernova-lut-test-device"),
        required_features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request wgpu device");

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
    let mut supernova = SupernovaSim::new(&mut assets);
    let post = PostPipeline::new(
        &assets.device,
        &assets.queue,
        assets.s_linear_clamp.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        128,
        72,
        1.0,
        1.0,
        1.0,
    );

    let readback_z40_slice = |tex: &wgpu::Texture| -> Vec<[f32; 4]> {
        let row_bytes = REMNANT_LUT_SIZE * 8;
        let padded = row_bytes.div_ceil(256) * 256;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sn-lut-slice-staging"),
            size: (padded * REMNANT_LUT_SIZE) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sn-lut-slice-copy-enc"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: REMNANT_LUT_SIZE / 2,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(REMNANT_LUT_SIZE),
                },
            },
            wgpu::Extent3d {
                width: REMNANT_LUT_SIZE,
                height: REMNANT_LUT_SIZE,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice
            .get_mapped_range()
            .expect("Failed to map supernova LUT slice");
        let mut out = Vec::with_capacity((REMNANT_LUT_SIZE * REMNANT_LUT_SIZE) as usize);
        for y in 0..REMNANT_LUT_SIZE as usize {
            let start = y * padded as usize;
            let words: &[u16] = bytemuck::cast_slice(&view[start..start + row_bytes as usize]);
            for c in words.as_chunks::<4>().0 {
                out.push([
                    f16_to_f32(c[0]),
                    f16_to_f32(c[1]),
                    f16_to_f32(c[2]),
                    f16_to_f32(c[3]),
                ]);
            }
        }
        drop(view);
        staging.unmap();
        out
    };

    // Preset 4: hubble_sho (dense dust + Bok globules)
    supernova.apply_preset(4);
    let _ = supernova.step(
        0.0,
        &SimInput {
            viewport_w: 128.0,
            viewport_h: 72.0,
            ..Default::default()
        },
    );
    let scope1 = device.push_error_scope(wgpu::ErrorFilter::Validation);
    {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sn-sho-bake-enc"),
        });
        supernova.encode_frame(
            &assets,
            &mut enc,
            &post.scene_rt.view,
            post.render_width,
            post.render_height,
            1,
            [0.0, 0.0],
            0.0,
            true,
        );
        queue.submit([enc.finish()]);
    }
    let err1 = pollster::block_on(scope1.pop());
    assert!(
        err1.is_none(),
        "Supernova 3D LUT bake validation error: {err1:?}"
    );

    let slice_high = readback_z40_slice(supernova.remnant_lut_texture());
    let mut inner_tau_sum = 0.0_f64;
    let mut inner_n = 0usize;
    let mut outer_tau_sum = 0.0_f64;
    let mut outer_n = 0usize;
    for y in 0..REMNANT_LUT_SIZE as usize {
        for x in 0..REMNANT_LUT_SIZE as usize {
            let v = slice_high[y * (REMNANT_LUT_SIZE as usize) + x];
            assert!(
                v.iter().all(|c| c.is_finite()),
                "Non-finite voxel in remnant LUT"
            );
            assert!(
                v[0] >= 0.0 && v[2] >= 0.0,
                "Negative extinction/tau in remnant LUT"
            );
            assert!(
                v[3] >= 0.0 && v[3] <= 1.01,
                "Out-of-range transmittance {}",
                v[3]
            );
            let expected_trans = (-v[2].min(30.0)).exp();
            assert!(
                (v[3] - expected_trans).abs() < 0.03,
                "Transmittance mismatch: trans={} vs exp(-tau)={}",
                v[3],
                expected_trans
            );
            let ux = ((x as f32 + 0.5) / (REMNANT_LUT_SIZE as f32) * 2.0 - 1.0) * 1.50;
            let uy = ((y as f32 + 0.5) / (REMNANT_LUT_SIZE as f32) * 2.0 - 1.0) * 1.50;
            let r_norm = ux.hypot(uy);
            if r_norm < 0.25 {
                inner_tau_sum += v[2] as f64;
                inner_n += 1;
            } else if (1.10..=1.35).contains(&r_norm) {
                outer_tau_sum += v[2] as f64;
                outer_n += 1;
            }
        }
    }
    let inner_mean = inner_tau_sum / (inner_n.max(1) as f64);
    let outer_mean_high = outer_tau_sum / (outer_n.max(1) as f64);
    assert!(
        outer_mean_high > inner_mean && outer_mean_high > 0.1,
        "Expected outer radial tau ({outer_mean_high:.4}) > inner core tau ({inner_mean:.4})"
    );

    // Lower dustOpacity & verify dirty re-bake reduces outer radial shadow tau
    assert!(supernova.set_f32("dustOpacity", 0.05));
    let scope2 = device.push_error_scope(wgpu::ErrorFilter::Validation);
    {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sn-lowdust-bake-enc"),
        });
        supernova.encode_frame(
            &assets,
            &mut enc,
            &post.scene_rt.view,
            post.render_width,
            post.render_height,
            2,
            [0.0, 0.0],
            0.0,
            false,
        );
        queue.submit([enc.finish()]);
    }
    let err2 = pollster::block_on(scope2.pop());
    assert!(
        err2.is_none(),
        "Supernova low-dust LUT re-bake error: {err2:?}"
    );

    let slice_low = readback_z40_slice(supernova.remnant_lut_texture());
    let mut low_outer_sum = 0.0_f64;
    let mut low_outer_n = 0usize;
    for y in 0..REMNANT_LUT_SIZE as usize {
        for x in 0..REMNANT_LUT_SIZE as usize {
            let ux = ((x as f32 + 0.5) / (REMNANT_LUT_SIZE as f32) * 2.0 - 1.0) * 1.50;
            let uy = ((y as f32 + 0.5) / (REMNANT_LUT_SIZE as f32) * 2.0 - 1.0) * 1.50;
            let r_norm = ux.hypot(uy);
            if (1.10..=1.35).contains(&r_norm) {
                low_outer_sum += slice_low[y * (REMNANT_LUT_SIZE as usize) + x][2] as f64;
                low_outer_n += 1;
            }
        }
    }
    let outer_mean_low = low_outer_sum / (low_outer_n.max(1) as f64);
    assert!(
        outer_mean_low < outer_mean_high * 0.65,
        "Expected re-bake with low dustOpacity to drop outer tau ({outer_mean_high:.4} -> {outer_mean_low:.4})"
    );
}

#[test]
fn validate_starflight_catalog_compute_cull() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::assets::star_catalog;
    use interstellar_desktop::renderer::SharedGpuAssets;
    use interstellar_desktop::renderer::post::PostPipeline;
    use interstellar_desktop::sims::starflight::StarflightSim;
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
            eprintln!("Skipping validate_starflight_catalog_compute_cull ({err:?})");
            return;
        }
    };

    let required_features =
        interstellar_desktop::renderer::optional_device_features(&adapter, false);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("starflight-catalog-test-device"),
        required_features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request wgpu device");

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

    let (count, payload) = star_catalog::parse_star_catalog();
    assert_eq!(count, 65_536);

    let pipes = assets.get_or_create_starflight_pipelines();
    let ubo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sf-test-ubo"),
        size: 176,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let cat_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sf-test-cat"),
        size: payload.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&cat_buf, 0, payload);
    let vis_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sf-test-vis"),
        size: (count as u64) * 32,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let ind_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sf-test-ind"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sf-test-cull-bg"),
        layout: &pipes.cull_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: cat_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: vis_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: ind_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&assets.blackbody_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(&assets.s_linear_clamp),
            },
        ],
    });
    let ind_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sf-test-ind-stage"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let vis_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sf-test-vis-stage"),
        size: 64 * 32,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let run_cull = |aberration: f32, ship_pos_pc: f32| -> (u32, Vec<[f32; 8]>) {
        let eta = 1.472219_f32;
        let beta = eta.tanh();
        let gamma = eta.cosh();
        let one_minus_beta = (-eta).exp() / gamma;
        let fov = (64.0_f32).to_radians();
        let ubo_f32: [f32; 44] = [
            1280.0,
            720.0,
            0.0,
            1.0,
            0.0,
            0.0,
            fov,
            0.0,
            -1.0,
            0.0,
            0.0,
            if aberration > 0.5 { beta } else { 0.0 },
            0.0,
            1.0,
            0.0,
            if aberration > 0.5 { gamma } else { 1.0 },
            0.0,
            0.0,
            1.0,
            if aberration > 0.5 {
                one_minus_beta
            } else {
                1.0
            },
            1.0,
            0.0,
            if aberration > 0.5 { eta } else { 0.0 },
            1.0,
            0.75,
            1.25,
            1.20,
            aberration,
            1.25,
            1.15,
            1.0,
            1.0,
            0.95,
            0.0,
            0.22,
            0.16,
            1.0,
            0.0,
            0.0,
            1.6,
            1.0,
            1.0,
            1.0,
            ship_pos_pc,
        ];
        queue.write_buffer(&ubo, 0, bytemuck::cast_slice(&ubo_f32));
        let reset_args: [u32; 4] = [6, 0, 0, 0];
        queue.write_buffer(&ind_buf, 0, bytemuck::cast_slice(&reset_args));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sf-test-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sf-test-cull"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipes.cull_pipeline);
            pass.set_bind_group(0, &cull_bg, &[]);
            pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
        }
        enc.copy_buffer_to_buffer(&ind_buf, 0, &ind_stage, 0, 16);
        enc.copy_buffer_to_buffer(&vis_buf, 0, &vis_stage, 0, 64 * 32);
        queue.submit([enc.finish()]);

        let s_ind = ind_stage.slice(..);
        s_ind.map_async(wgpu::MapMode::Read, |_| {});
        let s_vis = vis_stage.slice(..);
        s_vis.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let inst_count = {
            let v = s_ind.get_mapped_range().expect("map ind");
            bytemuck::cast_slice::<u8, u32>(&v)[1]
        };
        let mut vis_rows = Vec::with_capacity(64);
        {
            let v = s_vis.get_mapped_range().expect("map vis");
            let floats: &[f32] = bytemuck::cast_slice(&v);
            vis_rows.extend_from_slice(floats.as_chunks::<8>().0);
        }
        ind_stage.unmap();
        vis_stage.unmap();
        (inst_count, vis_rows)
    };

    let (cnt_sr, stars_sr) = run_cull(1.0, 0.0);
    let (cnt_rest, stars_rest) = run_cull(0.0, 0.0);
    let (cnt_par, _) = run_cull(1.0, 8.0);
    assert!(
        cnt_sr > 500 && cnt_rest > 500 && cnt_par > 500,
        "Expected hundreds of visible catalog stars: sr={cnt_sr}, rest={cnt_rest}, parallax={cnt_par}"
    );
    assert!(
        cnt_sr > cnt_rest,
        "Expected forward relativistic aberration to concentrate more stars into forward FOV (sr={cnt_sr} vs rest={cnt_rest})"
    );
    for row in stars_sr.iter().chain(stars_rest.iter()).take(32) {
        assert!(
            row.iter().all(|v| v.is_finite()),
            "Non-finite visible star fields"
        );
        assert!(row[0].abs() <= 1.07 && row[1].abs() <= 1.07);
        assert!(row[4] >= 0.0 && row[5] >= 0.0 && row[6] >= 0.0);
    }

    // Also validate full StarflightSim render encoding (cull + draw_indirect + raymarch pass)
    let mut sim = StarflightSim::new(&mut assets);
    let post = PostPipeline::new(
        &assets.device,
        &assets.queue,
        assets.s_linear_clamp.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        128,
        72,
        1.0,
        1.0,
        1.0,
    );
    let _ = sim.step(
        0.016,
        &SimInput {
            viewport_w: 128.0,
            viewport_h: 72.0,
            ..Default::default()
        },
    );
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sf-full-frame"),
        });
        sim.encode_frame(
            &assets,
            &mut enc,
            &post.scene_rt.view,
            post.render_width,
            post.render_height,
            1,
            [0.0, 0.0],
            0.016,
            true,
        );
        queue.submit([enc.finish()]);
    }
    assert!(
        pollster::block_on(scope.pop()).is_none(),
        "StarflightSim full frame validation error"
    );
}

#[test]
fn validate_binary_tidal_fluid_advection() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::renderer::SharedGpuAssets;
    use interstellar_desktop::renderer::post::PostPipeline;
    use interstellar_desktop::sims::binary::{BinaryBhSim, compute_binary_state};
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
            eprintln!("Skipping validate_binary_tidal_fluid_advection ({err:?})");
            return;
        }
    };

    let required_features =
        interstellar_desktop::renderer::optional_device_features(&adapter, false);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("binary-tidal-test-device"),
        required_features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request wgpu device");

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

    const SZ: u32 = 384;
    let (tidal_bgl, init_pipe, step_pipe) = assets.get_or_create_tidal_pipelines();
    let ubo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bin-tidal-test-ubo"),
        size: 64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mk_tex = |lbl: &str| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(lbl),
            size: wgpu::Extent3d {
                width: SZ,
                height: SZ,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let tex_a = mk_tex("tidal-test-a");
    let tex_b = mk_tex("tidal-test-b");
    let views = [
        tex_a.create_view(&wgpu::TextureViewDescriptor::default()),
        tex_b.create_view(&wgpu::TextureViewDescriptor::default()),
    ];
    let bgs = [
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tidal-test-bg-0"),
            layout: &tidal_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&assets.s_linear_clamp),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&views[1]),
                },
            ],
        }),
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tidal-test-bg-1"),
            layout: &tidal_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&assets.s_linear_clamp),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&views[0]),
                },
            ],
        }),
    ];

    let readback = |tex: &wgpu::Texture| -> Vec<[f32; 4]> {
        let row_bytes = SZ * 8;
        let padded = row_bytes.div_ceil(256) * 256;
        let stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tidal-test-stage"),
            size: (padded * SZ) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tidal-test-copy"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &stage,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(SZ),
                },
            },
            wgpu::Extent3d {
                width: SZ,
                height: SZ,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = stage.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = slice.get_mapped_range().expect("map tidal");
        let mut out = Vec::with_capacity((SZ * SZ) as usize);
        for y in 0..SZ as usize {
            let start = y * padded as usize;
            let words: &[u16] = bytemuck::cast_slice(&view[start..start + row_bytes as usize]);
            for c in words.as_chunks::<4>().0 {
                out.push([
                    f16_to_f32(c[0]),
                    f16_to_f32(c[1]),
                    f16_to_f32(c[2]),
                    f16_to_f32(c[3]),
                ]);
            }
        }
        drop(view);
        stage.unmap();
        out
    };

    let bin = compute_binary_state(1.0, 7.4, 0.0);
    let half_sz = (28.0_f32 * 1.15).max(bin.d as f32 * 3.8);
    let run_sim = |ringdown: f32| -> Vec<[f32; 4]> {
        let ubo_f32: [f32; 16] = [
            bin.d as f32,
            bin.q as f32,
            bin.omega as f32,
            1.15,
            1.25,
            28.0,
            half_sz,
            0.0,
            0.028,
            0.0,
            bin.roche_l1 as f32,
            bin.roche_l2 as f32,
            bin.r_cavity as f32,
            ringdown,
            0.0,
            0.0,
        ];
        queue.write_buffer(&ubo, 0, bytemuck::cast_slice(&ubo_f32));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tidal-fluid-enc"),
        });
        let wg = SZ.div_ceil(8);
        let mut read_idx = 0usize;
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tidal-test-init"),
                timestamp_writes: None,
            });
            p.set_pipeline(&init_pipe);
            p.set_bind_group(0, &bgs[read_idx], &[]);
            p.dispatch_workgroups(wg, wg, 1);
        }
        read_idx ^= 1;
        for _ in 0..32 {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tidal-test-step"),
                timestamp_writes: None,
            });
            p.set_pipeline(&step_pipe);
            p.set_bind_group(0, &bgs[read_idx], &[]);
            p.dispatch_workgroups(wg, wg, 1);
            read_idx ^= 1;
        }
        queue.submit([enc.finish()]);
        readback(if read_idx == 0 { &tex_a } else { &tex_b })
    };

    let base_field = run_sim(0.0);
    let blast_field = run_sim(1.0);
    let mut nonzero_dens = 0usize;
    let mut cav_inner_dens = 0usize;
    let mut base_inner_t = 0.0_f64;
    let mut blast_inner_t = 0.0_f64;
    let mut inner_cnt = 0usize;

    for y in 0..SZ as usize {
        for x in 0..SZ as usize {
            let v = base_field[y * (SZ as usize) + x];
            let vb = blast_field[y * (SZ as usize) + x];
            assert!(
                v.iter().all(|c| c.is_finite()),
                "Non-finite texel in tidal field"
            );
            assert!(v[0] >= 0.0 && v[1] >= 0.79 && (v[2].hypot(v[3]) <= 0.75));
            if v[0] > 0.05 {
                nonzero_dens += 1;
            }
            let px = (((x as f32) + 0.5) / (SZ as f32) * 2.0 - 1.0) * half_sz;
            let py = (((y as f32) + 0.5) / (SZ as f32) * 2.0 - 1.0) * half_sz;
            let r = px.hypot(py);
            if r < 11.0 && v[0] > 0.04 {
                cav_inner_dens += 1;
            }
            if r < 10.0 {
                base_inner_t += v[1] as f64;
                blast_inner_t += vb[1] as f64;
                inner_cnt += 1;
            }
        }
    }
    assert!(
        nonzero_dens > 10_000 && cav_inner_dens > 150,
        "Expected populated advected CBD & cavity streams: nonzero={nonzero_dens}, inner={cav_inner_dens}"
    );
    assert!(
        blast_inner_t > base_inner_t,
        "Expected post-merger ringdown shockwave heating in inner disk ({} vs {})",
        blast_inner_t / (inner_cnt.max(1) as f64),
        base_inner_t / (inner_cnt.max(1) as f64),
    );

    let mut sim = BinaryBhSim::new(&mut assets);
    let post = PostPipeline::new(
        &assets.device,
        &assets.queue,
        assets.s_linear_clamp.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        128,
        72,
        1.0,
        1.0,
        1.0,
    );
    let _ = sim.step(
        0.016,
        &SimInput {
            viewport_w: 128.0,
            viewport_h: 72.0,
            ..Default::default()
        },
    );
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bin-full-frame"),
        });
        sim.encode_frame(
            &assets,
            &mut enc,
            &post.scene_rt.view,
            post.render_width,
            post.render_height,
            1,
            [0.0, 0.0],
            0.016,
            true,
        );
        queue.submit([enc.finish()]);
    }
    assert!(
        pollster::block_on(scope.pop()).is_none(),
        "BinaryBhSim full frame validation error"
    );
}

#[test]
fn validate_tde_kerr_particles_and_voxel_splat() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::renderer::SharedGpuAssets;
    use interstellar_desktop::renderer::post::PostPipeline;
    use interstellar_desktop::sims::tde::{TdeSim, compute_tde_telemetry};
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
            eprintln!("Skipping validate_tde_kerr_particles_and_voxel_splat ({err:?})");
            return;
        }
    };

    let required_features =
        interstellar_desktop::renderer::optional_device_features(&adapter, false);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("tde-splat-test-device"),
        required_features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request wgpu device");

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

    const N_PART: u32 = 65_536;
    const GX: u32 = 128;
    const GY: u32 = 48;
    const GZ: u32 = 128;
    const N_VOX: u32 = GX * GY * GZ;

    let pipes = assets.get_or_create_tde_pipelines();
    let p_ubo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tde-test-p-ubo"),
        size: 96,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let p_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tde-test-p-buf"),
        size: (N_PART as u64) * 48,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let splat_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tde-test-splat-buf"),
        size: (N_VOX as u64) * 32,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let mk_3d = |lbl: &str| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(lbl),
            size: wgpu::Extent3d {
                width: GX,
                height: GY,
                depth_or_array_layers: GZ,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let dt_tex = mk_3d("tde-test-dt");
    let vel_tex = mk_3d("tde-test-vel");
    let dt_view = dt_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let vel_view = vel_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let p_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tde-test-p-bg"),
        layout: &pipes.particles_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: p_ubo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: p_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&dt_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&vel_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(&assets.s_linear_clamp),
            },
        ],
    });
    let clr_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tde-test-clr-bg"),
        layout: &pipes.splat_clear_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 2,
            resource: splat_buf.as_entire_binding(),
        }],
    });
    let dep_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tde-test-dep-bg"),
        layout: &pipes.splat_deposit_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: p_ubo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: p_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: splat_buf.as_entire_binding(),
            },
        ],
    });
    let res_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tde-test-res-bg"),
        layout: &pipes.splat_resolve_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 2,
                resource: splat_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&dt_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&vel_view),
            },
        ],
    });

    let tel = compute_tde_telemetry(3.2, 1.0, 1.85, 0.54, 0.78);
    let ubo_f32: [f32; 24] = [
        0.78,
        tel.horizon_r as f32,
        tel.rp_vis as f32,
        0.54,
        tel.ecc as f32,
        0.122,
        0.045,
        1.15,
        tel.core_pos_local[0] as f32,
        0.0,
        tel.core_pos_local[2] as f32,
        tel.core_radius_vis as f32,
        tel.shock_pos_local[0] as f32,
        0.0,
        tel.shock_pos_local[2] as f32,
        11200.0,
        34.0,
        10.0,
        N_PART as f32,
        1.85,
        0.0,
        1.35,
        1.45,
        0.0,
    ];
    queue.write_buffer(&p_ubo, 0, bytemuck::cast_slice(&ubo_f32));

    let splat_once = |enc: &mut wgpu::CommandEncoder| {
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            p.set_pipeline(&pipes.splat_clear_pipeline);
            p.set_bind_group(0, &clr_bg, &[]);
            p.dispatch_workgroups(N_VOX.div_ceil(256), 1, 1);
        }
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            p.set_pipeline(&pipes.splat_deposit_pipeline);
            p.set_bind_group(0, &dep_bg, &[]);
            p.dispatch_workgroups(N_PART.div_ceil(128), 1, 1);
        }
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            p.set_pipeline(&pipes.splat_resolve_pipeline);
            p.set_bind_group(0, &res_bg, &[]);
            p.dispatch_workgroups(GX / 4, GY / 4, GZ / 4);
        }
    };

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("tde-test-run"),
    });
    {
        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        p.set_pipeline(&pipes.particles_init_pipeline);
        p.set_bind_group(0, &p_bg, &[]);
        p.dispatch_workgroups(N_PART.div_ceil(128), 1, 1);
    }
    splat_once(&mut enc);
    for _ in 0..8 {
        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        p.set_pipeline(&pipes.particles_step_pipeline);
        p.set_bind_group(0, &p_bg, &[]);
        p.dispatch_workgroups(N_PART.div_ceil(128), 1, 1);
    }
    splat_once(&mut enc);

    let p_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tde-p-stage"),
        size: 128 * 48,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let row_bytes = GX * 8;
    let padded = row_bytes.div_ceil(256) * 256;
    let slice_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tde-vox-stage"),
        size: (padded * GY) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_buffer_to_buffer(&p_buf, 0, &p_stage, 0, 128 * 48);
    // Copy midplane Z = GZ / 2 (y in 0..GY, x in 0..GX)
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &dt_tex,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: GZ / 2,
            },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &slice_stage,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(GY),
            },
        },
        wgpu::Extent3d {
            width: GX,
            height: GY,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);

    let s_p = p_stage.slice(..);
    s_p.map_async(wgpu::MapMode::Read, |_| {});
    let s_v = slice_stage.slice(..);
    s_v.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());

    {
        let vp = s_p.get_mapped_range().expect("map particles");
        let pf: &[f32] = bytemuck::cast_slice(&vp);
        for chunk in pf.as_chunks::<12>().0 {
            assert!(
                chunk.iter().all(|v| v.is_finite()),
                "Non-finite TDE particle"
            );
            let v_mag = (chunk[4] * chunk[4] + chunk[5] * chunk[5] + chunk[6] * chunk[6]).sqrt();
            assert!(
                v_mag > 0.01 && v_mag <= 0.75,
                "Unexpected TDE particle speed {v_mag}"
            );
        }
    }
    let mut populated_vox = 0usize;
    let mut shock_vox = 0usize;
    {
        let vv = s_v.get_mapped_range().expect("map vox slice");
        for y in 0..GY as usize {
            let start = y * padded as usize;
            let words: &[u16] = bytemuck::cast_slice(&vv[start..start + row_bytes as usize]);
            for c in words.as_chunks::<4>().0 {
                let d = f16_to_f32(c[0]);
                let t = f16_to_f32(c[1]);
                let sh = f16_to_f32(c[2]);
                let tf = f16_to_f32(c[3]);
                assert!(d.is_finite() && t.is_finite() && sh.is_finite() && tf.is_finite());
                if d > 0.01 {
                    populated_vox += 1;
                }
                if sh > 0.02 {
                    shock_vox += 1;
                }
            }
        }
    }
    p_stage.unmap();
    slice_stage.unmap();

    assert!(
        populated_vox > 80 && shock_vox > 5,
        "Expected splatted TDE midplane voxels ({populated_vox}) and self-intersection shock voxels ({shock_vox})"
    );

    let mut sim = TdeSim::new(&mut assets);
    let post = PostPipeline::new(
        &assets.device,
        &assets.queue,
        assets.s_linear_clamp.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        128,
        72,
        1.0,
        1.0,
        1.0,
    );
    let _ = sim.step(
        0.016,
        &SimInput {
            viewport_w: 128.0,
            viewport_h: 72.0,
            ..Default::default()
        },
    );
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tde-full-frame"),
        });
        sim.encode_frame(
            &assets,
            &mut enc,
            &post.scene_rt.view,
            post.render_width,
            post.render_height,
            1,
            [0.0, 0.0],
            0.016,
            true,
        );
        queue.submit([enc.finish()]);
    }
    assert!(
        pollster::block_on(scope.pop()).is_none(),
        "TdeSim full frame validation error"
    );
}

#[test]
fn validate_blackhole_mri_and_photon_ring_refine() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::renderer::SharedGpuAssets;
    use interstellar_desktop::renderer::post::PostPipeline;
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
    }));
    let Ok(adapter) = adapter else {
        eprintln!("Skipping validate_blackhole_mri_and_photon_ring_refine (no adapter)");
        return;
    };
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("bh-mri-test-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request device");

    let mut assets =
        SharedGpuAssets::new(Arc::new(device), Arc::new(queue), info, false, None, None);
    let mut sim = BlackholeSim::new(&mut assets);
    assert!(sim.requires_scene_storage());

    let w = 128_u32;
    let h = 72_u32;
    let mut post = PostPipeline::new(
        &assets.device,
        &assets.queue,
        assets.s_linear_clamp.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        w,
        h,
        1.0,
        1.0,
        1.0,
    );
    post.set_scene_storage_required(&assets.device, sim.requires_scene_storage());
    let scene_view = post
        .scene_rt
        .texture
        .create_view(&wgpu::TextureViewDescriptor::default());

    let padded =
        (w * 8).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let render_and_read = |sim_ref: &mut BlackholeSim, pol_mode: i32| -> Vec<[f32; 4]> {
        let _ = sim_ref.set_i32("polarizationMode", pol_mode);
        for f in 1..=3_u32 {
            let _ = sim_ref.step(
                0.016,
                &SimInput {
                    viewport_w: w as f32,
                    viewport_h: h as f32,
                    ..Default::default()
                },
            );
            let mut enc = assets
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bh-mri-enc"),
                });
            sim_ref.encode_frame(
                &assets,
                &mut enc,
                &scene_view,
                w,
                h,
                f,
                [0.0, 0.0],
                0.016,
                f == 1,
            );
            assets.queue.submit([enc.finish()]);
        }
        let stage = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bh-mri-read-stage"),
            size: (padded * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = assets
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bh-mri-copy"),
            });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &post.scene_rt.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &stage,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        assets.queue.submit([enc.finish()]);
        let sl = stage.slice(..);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        let _ = assets.device.poll(wgpu::PollType::wait_indefinitely());
        let mut out = Vec::with_capacity((w * h) as usize);
        {
            let v = sl.get_mapped_range().expect("map bh scene");
            for y in 0..h as usize {
                let row = y * padded as usize;
                let words: &[u16] = bytemuck::cast_slice(&v[row..row + (w * 8) as usize]);
                for c in words.as_chunks::<4>().0 {
                    out.push([
                        f16_to_f32(c[0]),
                        f16_to_f32(c[1]),
                        f16_to_f32(c[2]),
                        f16_to_f32(c[3]),
                    ]);
                }
            }
        }
        stage.unmap();
        out
    };

    let base_px = render_and_read(&mut sim, 0);
    let args_stage = assets.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bh-args-stage"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    {
        let mut enc = assets
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bh-args-copy"),
            });
        enc.copy_buffer_to_buffer(
            sim.adaptive_tiles().dispatch_args_buffer(),
            0,
            &args_stage,
            0,
            16,
        );
        assets.queue.submit([enc.finish()]);
    }
    let args_sl = args_stage.slice(..);
    args_sl.map_async(wgpu::MapMode::Read, |_| {});
    let _ = assets.device.poll(wgpu::PollType::wait_indefinitely());
    let flagged = {
        let v = args_sl.get_mapped_range().expect("map args");
        bytemuck::cast_slice::<u8, u32>(&v)[0]
    };
    args_stage.unmap();
    let total_tiles = w.div_ceil(8) * h.div_ceil(8);
    assert!(
        flagged > 0 && flagged <= total_tiles,
        "Expected adaptive photon-ring tiles flagged (0 < {flagged} <= {total_tiles})"
    );
    let pol_px = render_and_read(&mut sim, 2);

    let mut luma_sum = 0.0_f64;
    let mut pol_diff = 0.0_f64;
    for (a, b) in base_px.iter().zip(pol_px.iter()) {
        assert!(a.iter().all(|v| v.is_finite()) && b.iter().all(|v| v.is_finite()));
        luma_sum += (0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2]) as f64;
        pol_diff += ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) as f64;
    }
    assert!(
        luma_sum > 10.0 && pol_diff > 1.0,
        "Expected bright MRI disk & polarization overlay diff: luma={luma_sum}, diff={pol_diff}"
    );
}

#[test]
fn validate_pulsar_mag_bake_and_pwn_particles() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::renderer::SharedGpuAssets;
    use interstellar_desktop::sims::pulsar::PulsarSim;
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
    }));
    let Ok(adapter) = adapter else {
        eprintln!("Skipping validate_pulsar_mag_bake_and_pwn_particles (no adapter)");
        return;
    };
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pulsar-pwn-test-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("Failed to request device");

    let mut assets =
        SharedGpuAssets::new(Arc::new(device), Arc::new(queue), info, false, None, None);
    let mut sim = PulsarSim::new(&mut assets);
    assert!(sim.supports_cursor_probe());

    let w = 128_u32;
    let h = 72_u32;
    let scene_tex = assets.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pulsar-test-scene-rt"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: assets.scene_hdr_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let scene_view = scene_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let scope = assets
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    for f in 1..=3_u32 {
        let _ = sim.step(
            0.016,
            &SimInput {
                viewport_w: w as f32,
                viewport_h: h as f32,
                ..Default::default()
            },
        );
        let mut enc = assets
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pulsar-test-enc"),
            });
        sim.encode_frame(
            &assets,
            &mut enc,
            &scene_view,
            w,
            h,
            f,
            [0.0, 0.0],
            0.016,
            f == 1,
        );
        assets.queue.submit([enc.finish()]);
    }
    assert!(
        pollster::block_on(scope.pop()).is_none(),
        "PulsarSim Phase 14 validation error"
    );

    let bpp = if assets.scene_hdr_format == wgpu::TextureFormat::Rgba16Float {
        8_u32
    } else {
        4_u32
    };
    let padded =
        (w * bpp).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let stage = assets.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pulsar-read-stage"),
        size: (padded * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    {
        let mut enc = assets
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &scene_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &stage,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        assets.queue.submit([enc.finish()]);
    }
    let sl = stage.slice(..);
    sl.map_async(wgpu::MapMode::Read, |_| {});
    let _ = assets.device.poll(wgpu::PollType::wait_indefinitely());
    let mut luma_sum = 0.0_f64;
    {
        let v = sl.get_mapped_range().expect("map pulsar scene");
        if bpp == 8 {
            for y in 0..h as usize {
                let row = y * padded as usize;
                let words: &[u16] = bytemuck::cast_slice(&v[row..row + (w * 8) as usize]);
                for c in words.as_chunks::<4>().0 {
                    let r = f16_to_f32(c[0]);
                    let g = f16_to_f32(c[1]);
                    let b = f16_to_f32(c[2]);
                    assert!(r.is_finite() && g.is_finite() && b.is_finite());
                    luma_sum += (0.2126 * r + 0.7152 * g + 0.0722 * b) as f64;
                }
            }
        } else {
            let decode_f11 = |bits: u32| -> f32 {
                let exp = (bits >> 6) & 0x1f;
                let mant = bits & 0x3f;
                if exp == 0 {
                    (mant as f32) * (1.0 / 64.0) * 2.0_f32.powi(-14)
                } else if exp == 31 {
                    if mant == 0 { f32::INFINITY } else { f32::NAN }
                } else {
                    (1.0 + (mant as f32) / 64.0) * 2.0_f32.powi(exp as i32 - 15)
                }
            };
            let decode_f10 = |bits: u32| -> f32 {
                let exp = (bits >> 5) & 0x1f;
                let mant = bits & 0x1f;
                if exp == 0 {
                    (mant as f32) * (1.0 / 32.0) * 2.0_f32.powi(-14)
                } else if exp == 31 {
                    if mant == 0 { f32::INFINITY } else { f32::NAN }
                } else {
                    (1.0 + (mant as f32) / 32.0) * 2.0_f32.powi(exp as i32 - 15)
                }
            };
            for y in 0..h as usize {
                let row = y * padded as usize;
                let words: &[u32] = bytemuck::cast_slice(&v[row..row + (w * 4) as usize]);
                for &px in words {
                    let r = decode_f11(px & 0x7ff);
                    let g = decode_f11((px >> 11) & 0x7ff);
                    let b = decode_f10((px >> 22) & 0x3ff);
                    assert!(r.is_finite() && g.is_finite() && b.is_finite());
                    luma_sum += (0.2126 * r + 0.7152 * g + 0.0722 * b) as f64;
                }
            }
        }
    }
    stage.unmap();
    assert!(
        luma_sum > 20.0,
        "Expected bright Pulsar scene with baked magnetosphere + PWN, got luma_sum={luma_sum}"
    );
}

#[test]
fn validate_warp_metric_bake_and_t00_reduce() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::renderer::SharedGpuAssets;
    use interstellar_desktop::sims::Simulation;
    use std::sync::Arc;

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("No GPU adapter available for Phase 15 Warp validation");

    let mut features = wgpu::Features::empty();
    let avail = adapter.features();
    if avail.contains(wgpu::Features::FLOAT32_FILTERABLE) {
        features |= wgpu::Features::FLOAT32_FILTERABLE;
    }
    if avail.contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE) {
        features |= wgpu::Features::RG11B10UFLOAT_RENDERABLE;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("warp-phase15-validation"),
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

    let mut warp = interstellar_desktop::sims::warp::WarpDriveSim::new(&mut assets);
    assert!(warp.supports_cursor_probe());

    let w = 96u32;
    let h = 64u32;
    let scene_tex = assets.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("warp-val-scene"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: assets.scene_hdr_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let scene_view = scene_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let val_scope = assets
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    assets.cursor_probe.set_enabled(true);
    assets.cursor_probe.set_cursor_normalized(0.5, 0.5, true);
    assets
        .cursor_probe
        .prepare_frame(&assets.queue, w, h, 0, false);
    {
        let mut enc = assets
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        warp.encode_frame(
            &assets,
            &mut enc,
            &scene_view,
            w,
            h,
            0,
            [0.0, 0.0],
            0.016,
            true,
        );
        assets.cursor_probe.encode_readback(&mut enc);
        assets.queue.submit([enc.finish()]);
    }
    assets.cursor_probe.after_submit();
    let _ = assets.device.poll(wgpu::PollType::wait_indefinitely());
    assets.cursor_probe.poll_completed();
    let integral_alc = warp.poll_energy_integral(&assets);
    assert!(
        integral_alc[0] < -0.1 && integral_alc[2] > 0.01 && integral_alc[3] > 0.0,
        "Expected valid Alcubierre T00 integral & hazard, got {:?}",
        integral_alc
    );

    // Switch to Phase 15 Twin Asymmetric metricType=3 + Equatorial T00 slice overlay=1
    warp.set_i32("metricType", 3);
    warp.set_i32("energySliceOverlay", 1);
    assets.cursor_probe.set_cursor_normalized(0.5, 0.55, true);
    assets
        .cursor_probe
        .prepare_frame(&assets.queue, w, h, 1, false);
    {
        let mut enc = assets
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        warp.encode_frame(
            &assets,
            &mut enc,
            &scene_view,
            w,
            h,
            1,
            [0.0, 0.0],
            0.016,
            true,
        );
        assets.cursor_probe.encode_readback(&mut enc);
        assets.queue.submit([enc.finish()]);
    }
    assets.cursor_probe.after_submit();
    let _ = assets.device.poll(wgpu::PollType::wait_indefinitely());
    assets.cursor_probe.poll_completed();
    let integral_twin = warp.poll_energy_integral(&assets);
    assert!(
        integral_twin[0] < -0.05 && integral_twin[2] > 0.005,
        "Expected Twin Asymmetric T00 integral, got {:?}",
        integral_twin
    );

    let err = pollster::block_on(val_scope.pop());
    assert!(err.is_none(), "Phase 15 Warp GPU validation error: {err:?}");

    let snap = assets.cursor_probe.snapshot();
    assert!(
        snap.valid,
        "Expected valid Warp CursorProbe snapshot, got {:?}",
        snap
    );
    assert!(snap.data.metrics0[2].is_finite() && snap.data.metrics1[1].is_finite());
    assert_eq!(
        snap.data.metrics1[2].round() as i32,
        3,
        "Expected metricType == 3 in probe"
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
