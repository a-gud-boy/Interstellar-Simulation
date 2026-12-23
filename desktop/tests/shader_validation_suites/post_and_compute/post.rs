use crate::common::{f16_to_f32, gpu_test_lock};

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
    // Verify production targets omit unnecessary COPY_SRC on bloom/anamorphic intermediates
    assert!(
        !post.bloom_up_rts[0]
            .texture
            .usage()
            .contains(wgpu::TextureUsages::COPY_SRC)
    );
    assert!(
        !post
            .ana_rt_b
            .texture
            .usage()
            .contains(wgpu::TextureUsages::COPY_SRC)
    );
    assert!(
        post.composite_rt
            .texture
            .usage()
            .contains(wgpu::TextureUsages::COPY_SRC)
    );
    post.set_debug_readback(&device, &queue, true);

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

    // Casual paused progressive TAA must NOT allocate cinema_accum_buf until cinema capture is active
    {
        let mut casual_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("casual-pause-no-cinema-buf"),
        });
        post.encode_taa(
            &device,
            &queue,
            &mut casual_enc,
            &interstellar_desktop::renderer::post::FramePlan {
                run_raytrace: true,
                run_post: true,
                jitter: [0.0, 0.0],
                blend_factor: 1.0,
                is_progressive: true,
            },
        );
        queue.submit([casual_enc.finish()]);
        assert!(
            post.cinema_accum_buffer().is_none(),
            "Casual paused progressive TAA must not allocate 133 MB@4K cinema_accum_buf"
        );
    }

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
    post_f32.set_debug_readback(&device, &queue, true);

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
    post_auto.set_debug_readback(&device, &queue, true);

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
