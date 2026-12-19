use crate::common::{f16_to_f32, gpu_test_lock};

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
    const SLICE_DEPTH: u32 = 3;
    let row_bytes = GX * 8;
    let padded = row_bytes.div_ceil(256) * 256;
    let slice_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tde-vox-stage"),
        size: (padded * GY * SLICE_DEPTH) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_buffer_to_buffer(&p_buf, 0, &p_stage, 0, 128 * 48);
    // Copy 3-slice midplane band around Z = GZ / 2 (1-tap voxel deposit has no 2x2x2 scatter bleed)
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &dt_tex,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: GZ / 2 - 1,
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
            depth_or_array_layers: SLICE_DEPTH,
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
        for z in 0..SLICE_DEPTH as usize {
            for y in 0..GY as usize {
                let start = (z * GY as usize + y) * padded as usize;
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
