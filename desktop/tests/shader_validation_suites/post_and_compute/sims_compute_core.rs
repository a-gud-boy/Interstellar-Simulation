use crate::common::{f16_to_f32, gpu_test_lock};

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
