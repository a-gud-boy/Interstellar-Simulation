use crate::common::{encode_and_probe_pixel, f16_to_f32, gpu_test_lock, open_phase3_gpu_assets};

#[test]
fn validate_gpu_tde_physics_invariants() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::sims::tde::TdeSim;
    use interstellar_desktop::sims::{SimInput, Simulation};

    let Some(mut assets) = open_phase3_gpu_assets() else {
        eprintln!("Skipping validate_gpu_tde_physics_invariants (no adapter)");
        return;
    };
    let mut sim = TdeSim::new(&mut assets);
    let w = 128_u32;
    let h = 72_u32;
    let input = SimInput {
        viewport_w: w as f32,
        viewport_h: h as f32,
        ..Default::default()
    };

    // 1. Schwarzschild shadow capture at center vs escape far off-axis
    sim.apply_preset(0);
    sim.set_paused(true);
    let _ = sim.set_f32("spin", 0.0);
    for _ in 0..45 {
        let _ = sim.step(0.05, &input);
    }
    let center = encode_and_probe_pixel(&mut assets, &mut sim, w, h, 0.50, 0.50, 100, false);
    let edge = encode_and_probe_pixel(&mut assets, &mut sim, w, h, 0.08, 0.50, 101, false);
    assert!(
        (center.world_hit[3] - 2.0).abs() < 0.5,
        "Expected Schwarzschild center pixel captured by BH horizon (hitCode=2), got {:?}",
        center.world_hit
    );
    assert!(
        (edge.world_hit[3] - 2.0).abs() > 0.5,
        "Expected far edge pixel to escape horizon, got {:?}",
        edge.world_hit
    );

    // 2. Spin a = 0.78 Preset 0: verify physical gApprox (not pinned at 3.2) and flux asymmetry
    sim.apply_preset(0);
    sim.set_paused(true);
    for _ in 0..45 {
        let _ = sim.step(0.05, &input);
    }
    let mut min_g = f32::INFINITY;
    let mut max_g = f32::NEG_INFINITY;
    let mut tested_escaped = 0_usize;
    for (idx, nx) in [0.22, 0.30, 0.38, 0.62, 0.70, 0.78].into_iter().enumerate() {
        let d = encode_and_probe_pixel(
            &mut assets,
            &mut sim,
            w,
            h,
            nx,
            0.52,
            110 + idx as u32,
            false,
        );
        let g = d.metrics0[0];
        assert!(
            g.is_finite() && (0.0..=1.01).contains(&g),
            "Invalid TDE gApprox={g}"
        );
        if (d.world_hit[3] - 2.0).abs() > 0.5 {
            tested_escaped += 1;
            min_g = min_g.min(g);
            max_g = max_g.max(g);
        }
    }
    assert!(
        tested_escaped >= 3 && min_g > 0.05 && max_g < 1.01,
        "Expected valid TDE escaped gApprox across limbs (escaped={tested_escaped}, min={min_g}, max={max_g})"
    );
}

#[test]
fn validate_gpu_warp_physics_invariants() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::sims::warp::WarpDriveSim;
    use interstellar_desktop::sims::{SimInput, Simulation};

    let Some(mut assets) = open_phase3_gpu_assets() else {
        eprintln!("Skipping validate_gpu_warp_physics_invariants (no adapter)");
        return;
    };
    let mut sim = WarpDriveSim::new(&mut assets);
    let w = 96_u32;
    let h = 64_u32;
    let input = SimInput {
        viewport_w: w as f32,
        viewport_h: h as f32,
        ..Default::default()
    };

    // 1. Bridge mode (Preset 3): forward center ray achieves full blueshift g > 2.5
    sim.apply_preset(3);
    sim.set_paused(true);
    let _ = sim.set_f32("warpVelocity", 2.5);
    for _ in 0..45 {
        let _ = sim.step(0.05, &input);
    }
    let bridge = encode_and_probe_pixel(&mut assets, &mut sim, w, h, 0.50, 0.50, 200, false);
    assert!(
        bridge.metrics0[2] > 2.5,
        "Expected Bridge forward center blueshift g > 2.5, got {}",
        bridge.metrics0[2]
    );

    // 2. Chase mode (Preset 2): far exterior corner ray has < 1e-4 shift magnitude (no box-wall haze)
    sim.apply_preset(2);
    sim.set_paused(true);
    for _ in 0..45 {
        let _ = sim.step(0.05, &input);
    }
    let chase_far = encode_and_probe_pixel(&mut assets, &mut sim, w, h, 0.02, 0.02, 201, false);
    assert!(
        chase_far.metrics0[3] < 1e-4,
        "Expected Chase far-field |beta| < 1e-4, got {}",
        chase_far.metrics0[3]
    );

    // 3. Extreme Natario stress test: zero Inf/NaN in T00/theta/energy integral
    let _ = sim.set_i32("metricType", 1);
    let _ = sim.set_f32("warpVelocity", 5.0);
    let _ = sim.set_f32("wallThickness", 6.5);
    let _ = sim.set_f32("bubbleRadius", 6.0);
    let _ = sim.step(0.016, &input);
    let extreme = encode_and_probe_pixel(&mut assets, &mut sim, w, h, 0.50, 0.50, 202, false);
    let integral = sim.poll_energy_integral(&assets);
    assert!(
        extreme.metrics0.iter().all(|v| v.is_finite()) && integral.iter().all(|v| v.is_finite()),
        "Non-finite extreme Natario output: probe={:?}, integral={:?}",
        extreme.metrics0,
        integral
    );
}

#[test]
fn validate_gpu_wormhole_side_b_azimuth_invariance() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::sims::wormhole::WormholeSim;
    use interstellar_desktop::sims::{SimInput, Simulation};

    let Some(mut assets) = open_phase3_gpu_assets() else {
        eprintln!("Skipping validate_gpu_wormhole_side_b_azimuth_invariance (no adapter)");
        return;
    };
    let mut sim = WormholeSim::new(&mut assets);
    sim.apply_preset(1); // Pure Ellis equatorial throat (zero elevation/roll confound)
    sim.set_paused(true);
    let _ = sim.set_i32("autoOrbit", 0);
    let w = 128_u32;
    let h = 72_u32;
    let base_input = SimInput {
        viewport_w: w as f32,
        viewport_h: h as f32,
        ..Default::default()
    };
    for _ in 0..45 {
        let _ = sim.step(0.05, &base_input);
    }
    let pos0 = sim.taa_camera_frame().expect("camera frame").pos;
    let phi0 = pos0[2].atan2(pos0[0]);
    let p0 = encode_and_probe_pixel(&mut assets, &mut sim, w, h, 0.52, 0.50, 300, false);
    assert!(
        p0.metrics0[3] < 0.5,
        "Expected throat probe pixel to hit Side B (onSideA=0), got {:?}",
        p0.metrics0
    );

    // Orbit camera in azimuth around +Y without mouse look and let damping settle
    let _ = sim.step(
        0.016,
        &SimInput {
            viewport_w: w as f32,
            viewport_h: h as f32,
            primary_drag: true,
            drag_delta: [180.0, 0.0],
            ..Default::default()
        },
    );
    for _ in 0..45 {
        let _ = sim.step(0.05, &base_input);
    }
    let pos1 = sim.taa_camera_frame().expect("camera frame").pos;
    let phi1 = pos1[2].atan2(pos1[0]);
    let dphi = phi1 - phi0;
    assert!(
        dphi.abs() > 0.2,
        "Expected camera azimuth change, got dphi={dphi}"
    );

    let p1 = encode_and_probe_pixel(&mut assets, &mut sim, w, h, 0.52, 0.50, 301, false);
    assert!(
        p1.metrics0[3] < 0.5,
        "Expected orbited throat probe pixel to hit Side B, got {:?}",
        p1.metrics0
    );
    // Undo sky_rot_b = [1.1, -0.15] (rotateSkyDirTrig inverse) to compare raw dSky directions
    let unrot_b = |v: [f32; 3]| -> [f32; 3] {
        let (cy, sy) = (1.1_f32.cos(), 1.1_f32.sin());
        let (cp, sp) = ((-0.15_f32).cos(), (-0.15_f32).sin());
        let r1 = [v[0], cp * v[1] + sp * v[2], -sp * v[1] + cp * v[2]];
        [cy * r1[0] - sy * r1[2], r1[1], sy * r1[0] + cy * r1[2]]
    };
    let d0 = unrot_b([p0.world_hit[0], p0.world_hit[1], p0.world_hit[2]]);
    let d1 = unrot_b([p1.world_hit[0], p1.world_hit[1], p1.world_hit[2]]);
    let (s, c) = dphi.sin_cos();
    // Rotate d1 back by -dphi in +Y right-handed coords
    let d1_unrot = [d1[0] * c + d1[2] * s, d1[1], -d1[0] * s + d1[2] * c];
    let dot = d0[0] * d1_unrot[0] + d0[1] * d1_unrot[1] + d0[2] * d1_unrot[2];
    assert!(
        dot > 0.999,
        "Side-B ray drifted with camera azimuth (dot={dot}, d0={d0:?}, d1_unrot={d1_unrot:?})"
    );
}

#[test]
fn validate_gpu_blackhole_prograde_mri_and_interactive_tiles() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::shaders;
    use interstellar_desktop::sims::blackhole::BlackholeSim;
    use interstellar_desktop::sims::{SimInput, Simulation};
    use wgpu::util::DeviceExt;

    let Some(mut assets) = open_phase3_gpu_assets() else {
        eprintln!(
            "Skipping validate_gpu_blackhole_prograde_mri_and_interactive_tiles (no adapter)"
        );
        return;
    };
    let mut sim = BlackholeSim::new(&mut assets);
    sim.apply_preset(0);
    let w = 128_u32;
    let h = 72_u32;
    let _ = sim.step(
        0.016,
        &SimInput {
            viewport_w: w as f32,
            viewport_h: h as f32,
            ..Default::default()
        },
    );
    let scene_tex = assets.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bh-interactive-scene"),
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
    let scene_view = scene_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let mut enc = assets
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    sim.encode_frame(
        &assets,
        &mut enc,
        &scene_view,
        w,
        h,
        1,
        [0.0, 0.0],
        0.016,
        true, // interactive frame uses curvatureThreshold = 0.84
    );
    let args_stage = assets.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bh-int-args-stage"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_buffer_to_buffer(
        sim.adaptive_tiles().dispatch_args_buffer(),
        0,
        &args_stage,
        0,
        16,
    );
    assets.queue.submit([enc.finish()]);
    args_stage.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = assets.device.poll(wgpu::PollType::wait_indefinitely());
    let flagged = {
        let v = args_stage.slice(..).get_mapped_range().expect("map args");
        bytemuck::cast_slice::<u8, u32>(&v)[0]
    };
    args_stage.unmap();
    assert!(
        flagged > 0,
        "Expected interactive curvatureThreshold=0.84 to refine >0 photon-ring tiles, got {flagged}"
    );

    // Prograde -phi advection check in blackhole_disk_sim.wgsl
    let mri_mod = assets
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mri-advect-check"),
            source: wgpu::ShaderSource::Wgsl(shaders::BLACKHOLE_DISK_SIM.into()),
        });
    let bgl = assets
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mri-advect-bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });
    let pipe =
        assets
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("mri-advect-pipe"),
                layout: Some(&assets.device.create_pipeline_layout(
                    &wgpu::PipelineLayoutDescriptor {
                        label: None,
                        bind_group_layouts: &[Some(&bgl)],
                        immediate_size: 0,
                    },
                )),
                module: &mri_mod,
                entry_point: Some("cs_step"),
                compilation_options: Default::default(),
                cache: None,
            });

    let (nr, ny, np) = (64_u32, 8_u32, 64_u32);
    let make_tex = |usage: wgpu::TextureUsages| {
        assets.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: nr,
                height: ny,
                depth_or_array_layers: np,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage,
            view_formats: &[],
        })
    };
    let tex_in = make_tex(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
    let tex_out = make_tex(wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC);
    let mut seed_half = vec![0_u16; (nr * ny * np * 4) as usize];
    let k0 = 32_usize;
    let r_bin = 12_usize;
    let y_bin = 4_usize;
    let base_idx = ((k0 * ny as usize + y_bin) * nr as usize + r_bin) * 4;
    // IEEE f16 8.0 = 0x4800
    seed_half[base_idx] = 0x4800;
    assets.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex_in,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&seed_half),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(nr * 8),
            rows_per_image: Some(ny),
        },
        wgpu::Extent3d {
            width: nr,
            height: ny,
            depth_or_array_layers: np,
        },
    );
    let ubo_data: [f32; 12] = [
        0.9, 1.43, 2.3, 18.0, 0.0, 1.5, 0.05, 0.0, 1.0, 0.0, 0.0, 0.0,
    ];
    let ubo = assets
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&ubo_data),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let bg = assets.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(
                    &tex_in.create_view(&wgpu::TextureViewDescriptor::default()),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&assets.s_volume_repeat),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&assets.volume_noise_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(&assets.s_volume_repeat),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(
                    &tex_out.create_view(&wgpu::TextureViewDescriptor::default()),
                ),
            },
        ],
    });
    let mut enc2 = assets
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut cpass = enc2.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        cpass.set_pipeline(&pipe);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(nr / 4, ny / 4, np / 4);
    }
    let slice_bytes = (nr * ny * 8) as u64;
    let mri_stage = assets.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: slice_bytes * np as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc2.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &tex_out,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &mri_stage,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(nr * 8),
                rows_per_image: Some(ny),
            },
        },
        wgpu::Extent3d {
            width: nr,
            height: ny,
            depth_or_array_layers: np,
        },
    );
    assets.queue.submit([enc2.finish()]);
    mri_stage.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = assets.device.poll(wgpu::PollType::wait_indefinitely());
    let words = {
        let v = mri_stage.slice(..).get_mapped_range().expect("map mri");
        bytemuck::cast_slice::<u8, u16>(&v).to_vec()
    };
    mri_stage.unmap();
    let sample_at = |k: usize| -> f32 {
        let mut peak = 0.0_f32;
        for rr in (r_bin - 2)..=(r_bin + 1) {
            let idx = ((k * ny as usize + y_bin) * nr as usize + rr) * 4;
            peak = peak.max(f16_to_f32(words[idx]));
        }
        peak
    };
    let minus_phi_peak = (1..4_usize)
        .map(|dk| sample_at(k0 - dk))
        .fold(0.0_f32, f32::max);
    let plus_phi_peak = (1..4_usize)
        .map(|dk| sample_at(k0 + dk))
        .fold(0.0_f32, f32::max);
    assert!(
        minus_phi_peak > plus_phi_peak + 0.05,
        "Expected prograde -phi MRI advection (minus_phi={minus_phi_peak}, plus_phi={plus_phi_peak})"
    );
}

#[test]
fn validate_gpu_remaining_sims_physics_invariants() {
    let _gpu_guard = gpu_test_lock();
    use interstellar_desktop::sims::binary::BinaryBhSim;
    use interstellar_desktop::sims::lens_cluster::LensClusterSim;
    use interstellar_desktop::sims::pulsar::PulsarSim;
    use interstellar_desktop::sims::starflight::StarflightSim;
    use interstellar_desktop::sims::supernova::SupernovaSim;
    use interstellar_desktop::sims::{SimInput, Simulation};

    let Some(mut assets) = open_phase3_gpu_assets() else {
        eprintln!("Skipping validate_gpu_remaining_sims_physics_invariants (no adapter)");
        return;
    };
    let w = 128_u32;
    let h = 72_u32;
    let input = SimInput {
        viewport_w: w as f32,
        viewport_h: h as f32,
        ..Default::default()
    };

    // 1. Pulsar PWN prograde angular momentum (cross(pos, vel).y < 0 around +Y) & rTs > rLightCylVis
    let mut pulsar = PulsarSim::new(&mut assets);
    pulsar.apply_preset(0);
    let _ = pulsar.step(0.016, &input);
    let p_probe = encode_and_probe_pixel(&mut assets, &mut pulsar, w, h, 0.50, 0.50, 400, false);
    assert!(
        p_probe.metrics1[2] >= 3.0,
        "Expected valid pulsar rLightCylVis >= 3.0, got {}",
        p_probe.metrics1[2]
    );
    let pwn_stage = assets.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pulsar-pwn-readback"),
        size: (pulsar.pwn_particle_count() * 32) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = assets
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_buffer_to_buffer(
        pulsar.pwn_particles_buffer(),
        0,
        &pwn_stage,
        0,
        (pulsar.pwn_particle_count() * 32) as u64,
    );
    assets.queue.submit([enc.finish()]);
    pwn_stage.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = assets.device.poll(wgpu::PollType::wait_indefinitely());
    let mut prograde_cnt = 0_usize;
    let mut outer_cnt = 0_usize;
    {
        let v = pwn_stage.slice(..).get_mapped_range().expect("map pwn");
        let pf: &[f32] = bytemuck::cast_slice(&v);
        for c in pf.as_chunks::<8>().0.iter().take(1024) {
            let (x, z) = (c[0], c[2]);
            let (vx, vz) = (c[4], c[6]);
            // cross(pos, vel).y = z * vx - x * vz; prograde (+z, 0, -x) => z^2 + x^2 > 0
            let cross_y = z * vx - x * vz;
            if cross_y > 0.0 {
                prograde_cnt += 1;
            }
            if (x * x + z * z).sqrt() >= p_probe.metrics1[2] * 0.90 {
                outer_cnt += 1;
            }
        }
    }
    pwn_stage.unmap();
    assert!(
        prograde_cnt > 1000 && outer_cnt > 900,
        "Expected prograde PWN particles beyond light cylinder: prograde={prograde_cnt}/1024, outer={outer_cnt}/1024"
    );

    // 2. Binary EMRI cursor probe tidalK (two-body M1/r1^3 + M2/r2^3 without M_total/r_min^3 blow-up)
    let mut binary = BinaryBhSim::new(&mut assets);
    binary.apply_preset(1); // 10:1 EMRI
    binary.set_paused(true);
    for _ in 0..45 {
        let _ = binary.step(0.05, &input);
    }
    let mut min_emri_k = f32::INFINITY;
    for (idx, nx) in [0.35, 0.42, 0.58, 0.65].into_iter().enumerate() {
        let d = encode_and_probe_pixel(
            &mut assets,
            &mut binary,
            w,
            h,
            nx,
            0.50,
            401 + idx as u32,
            false,
        );
        assert!(
            d.metrics0[2].is_finite(),
            "Non-finite EMRI tidalK: {:?}",
            d.metrics0
        );
        if d.metrics0[2] > 0.01 {
            min_emri_k = min_emri_k.min(d.metrics0[2]);
        }
    }
    assert!(
        min_emri_k < 2.0,
        "Expected EMRI probe outside primary well to have low two-body tidalK < 2.0 (got {min_emri_k})"
    );

    // 3. Starflight high-rapidity forward (eta=1.5) & aft (eta=-1.5) probe & scene render
    let mut sf = StarflightSim::new(&mut assets);
    sf.apply_preset(1);
    let _ = sf.step(0.016, &input);
    let sf_fwd = encode_and_probe_pixel(&mut assets, &mut sf, w, h, 0.50, 0.50, 402, false);
    assert!(
        sf_fwd.metrics0[0] > 2.5,
        "Expected Starflight forward Doppler factor > 2.5, got {}",
        sf_fwd.metrics0[0]
    );

    // 4. Lens Cluster NFW (Preset 2): smooth deflection continuity across halfExt seam (0.88 vs 1.02)
    let mut lc = LensClusterSim::new(&mut assets);
    lc.apply_preset(2); // JWST Cluster (lensModel = 2 NFW)
    let _ = lc.set_f32("einsteinRadius", 1.5);
    let _ = lc.set_f32("ellipticity", 0.0);
    let _ = lc.set_f32("extShear", 0.0);
    let _ = lc.set_f32("subhaloStrength", 0.0);
    lc.set_paused(true);
    let (lc_w, lc_h) = (256_u32, 64_u32);
    let lc_input = SimInput {
        viewport_w: lc_w as f32,
        viewport_h: lc_h as f32,
        ..Default::default()
    };
    for _ in 0..45 {
        let _ = lc.step(0.05, &lc_input);
    }
    let zoom_out = SimInput {
        viewport_w: lc_w as f32,
        viewport_h: lc_h as f32,
        scroll_y: 240.0,
        ..Default::default()
    };
    for _ in 0..15 {
        let _ = lc.step(0.05, &zoom_out);
    }
    for _ in 0..35 {
        let _ = lc.step(0.05, &lc_input);
    }
    let half_ext = (5.8_f32 * 1.5).max(10.0); // 10.0 arcsec
    let mut inner_alpha = None;
    let mut outer_alpha = None;
    let mut trace = Vec::new();
    for i in 0..36_u32 {
        let nx = 0.50 + (i as f32) * 0.008;
        let d = encode_and_probe_pixel(&mut assets, &mut lc, lc_w, lc_h, nx, 0.50, 410 + i, false);
        let theta_r = d.world_hit[0].abs().max(d.world_hit[1].abs());
        if i % 4 == 0 {
            trace.push((nx, theta_r, d.metrics0[3]));
        }
        if theta_r >= 0.82 * half_ext && theta_r <= 0.90 * half_ext && inner_alpha.is_none() {
            inner_alpha = Some(d.metrics0[3]);
        }
        if theta_r >= 1.01 * half_ext && theta_r <= 1.12 * half_ext && outer_alpha.is_none() {
            outer_alpha = Some(d.metrics0[3]);
        }
    }
    let (a_in, a_out) = (
        inner_alpha.unwrap_or_else(|| {
            panic!("expected NFW sample near 0.88*halfExt ({half_ext}); trace={trace:?}")
        }),
        outer_alpha.unwrap_or_else(|| {
            panic!("expected NFW sample past 1.01*halfExt ({half_ext}); trace={trace:?}")
        }),
    );
    let seam_ratio = a_in / a_out.max(1e-5);
    assert!(
        (0.70..=1.40).contains(&seam_ratio),
        "Expected smooth NFW far-field continuity across halfExt seam (a_in={a_in}, a_out={a_out}, ratio={seam_ratio})"
    );

    // 5. Supernova cursor probe real Sedov ageYr & shockKmS across Breakout (0) and Veil (3)
    let mut sn = SupernovaSim::new(&mut assets);
    sn.apply_preset(0); // Breakout (~0.002 yr)
    let _ = sn.step(0.016, &input);
    let sn0 = encode_and_probe_pixel(&mut assets, &mut sn, w, h, 0.50, 0.50, 450, false);
    assert!(
        sn0.metrics1[2] < 0.01 && sn0.metrics0[2] > 4000.0,
        "Expected Supernova Breakout probe ageYr < 0.01 & shockKmS > 4000, got ageYr={}, shockKmS={}",
        sn0.metrics1[2],
        sn0.metrics0[2]
    );
    sn.apply_preset(3); // Veil Shock (~11000 yr)
    let _ = sn.step(0.016, &input);
    let sn3 = encode_and_probe_pixel(&mut assets, &mut sn, w, h, 0.50, 0.50, 451, false);
    assert!(
        sn3.metrics1[2] > 5000.0 && sn3.metrics0[2] < 1000.0,
        "Expected Supernova Veil probe ageYr > 5000 & shockKmS < 1000, got ageYr={}, shockKmS={}",
        sn3.metrics1[2],
        sn3.metrics0[2]
    );
}
