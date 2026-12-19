use super::BLOOM_MIP_COUNT;

pub struct RenderTarget {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
}

impl RenderTarget {
    pub fn new(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        extra_usage: wgpu::TextureUsages,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | extra_usage,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            width: w,
            height: h,
        }
    }
}

pub struct FramePlan {
    pub run_raytrace: bool,
    pub run_post: bool,
    pub jitter: [f32; 2],
    pub blend_factor: f32,
    pub is_progressive: bool,
}

pub(super) fn compute_render_dims(
    window_width: u32,
    window_height: u32,
    scale_factor: f32,
    max_render_dpr: f32,
    scale: f32,
) -> (u32, u32) {
    let dpr = scale_factor.max(1.0);
    let cap = max_render_dpr.max(1.0);
    let dpr_scale = if dpr > cap { cap / dpr } else { 1.0 };
    let eff = (scale.clamp(0.25, 1.0) * dpr_scale).clamp(0.2, 1.0);
    let rw = ((window_width as f32) * eff).round().max(64.0) as u32;
    let rh = ((window_height as f32) * eff).round().max(64.0) as u32;
    (rw, rh)
}

pub(super) struct ScaledTargets {
    pub(super) scene_rt: RenderTarget,
    pub(super) taa_rts: [RenderTarget; 2],
    pub(super) bloom_down_rts: Vec<RenderTarget>,
    pub(super) bloom_up_rts: Vec<RenderTarget>,
    pub(super) ana_rt_a: RenderTarget,
    pub(super) ana_rt_b: RenderTarget,
    pub(super) composite_rt: RenderTarget,
}

pub(super) struct Targets {
    pub(super) scaled: ScaledTargets,
    pub(super) glass_temp_rt: RenderTarget,
    pub(super) glass_backdrop_rt: RenderTarget,
}

pub(super) struct ScaledBindGroups {
    pub(super) taa_bgs: [wgpu::BindGroup; 2],
    pub(super) bloom_pre_bgs: [wgpu::BindGroup; 2],
    pub(super) bloom_down_bgs: Vec<Option<wgpu::BindGroup>>,
    pub(super) bloom_up_bgs: Vec<wgpu::BindGroup>,
    pub(super) ana_bg_0: wgpu::BindGroup,
    pub(super) ana_bg_1: wgpu::BindGroup,
    pub(super) comp_bgs: [wgpu::BindGroup; 2],
    pub(super) glass_bg_0: wgpu::BindGroup,
    pub(super) blit_bg: wgpu::BindGroup,
    pub(super) histogram_bgs: [wgpu::BindGroup; 2],
}

pub(super) struct ScaledTargetBank {
    pub(super) render_width: u32,
    pub(super) render_height: u32,
    pub(super) scene_rt: RenderTarget,
    pub(super) taa_rts: [RenderTarget; 2],
    pub(super) bloom_down_rts: Vec<RenderTarget>,
    pub(super) bloom_up_rts: Vec<RenderTarget>,
    pub(super) ana_rt_a: RenderTarget,
    pub(super) ana_rt_b: RenderTarget,
    pub(super) composite_rt: RenderTarget,
    pub(super) taa_bgs: [wgpu::BindGroup; 2],
    pub(super) bloom_pre_bgs: [wgpu::BindGroup; 2],
    pub(super) bloom_down_bgs: Vec<Option<wgpu::BindGroup>>,
    pub(super) bloom_up_bgs: Vec<wgpu::BindGroup>,
    pub(super) ana_bg_0: wgpu::BindGroup,
    pub(super) ana_bg_1: wgpu::BindGroup,
    pub(super) comp_bgs: [wgpu::BindGroup; 2],
    pub(super) glass_bg_0: wgpu::BindGroup,
    pub(super) blit_bg: wgpu::BindGroup,
    pub(super) histogram_bgs: [wgpu::BindGroup; 2],
}

fn encode_clear_views(encoder: &mut wgpu::CommandEncoder, views: &[&wgpu::TextureView]) {
    for view in views {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("clear-rt"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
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
}

#[allow(clippy::too_many_arguments)]
fn create_scaled_targets_unsubmitted(
    device: &wgpu::Device,
    scene_hdr_format: wgpu::TextureFormat,
    scene_storage_required: bool,
    taa_hdr_format: wgpu::TextureFormat,
    composite_format: wgpu::TextureFormat,
    render_w: u32,
    render_h: u32,
    debug_readback: bool,
) -> ScaledTargets {
    let effective_scene_fmt = if scene_storage_required {
        wgpu::TextureFormat::Rgba16Float
    } else {
        scene_hdr_format
    };
    let scene_extra_usage = wgpu::TextureUsages::COPY_DST
        | if scene_storage_required {
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC
        } else {
            wgpu::TextureUsages::empty()
        };
    let scene_rt = RenderTarget::new(
        device,
        "scene-rt",
        render_w,
        render_h,
        effective_scene_fmt,
        scene_extra_usage,
    );
    let taa_rts = [
        RenderTarget::new(
            device,
            "taa-rt-0",
            render_w,
            render_h,
            taa_hdr_format,
            wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        ),
        RenderTarget::new(
            device,
            "taa-rt-1",
            render_w,
            render_h,
            taa_hdr_format,
            wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        ),
    ];

    let mut bloom_down_rts = Vec::with_capacity(BLOOM_MIP_COUNT);
    let mut bloom_up_rts = Vec::with_capacity(BLOOM_MIP_COUNT - 1);
    let mut mip_w = (render_w >> 1).max(1);
    let mut mip_h = (render_h >> 1).max(1);
    for i in 0..BLOOM_MIP_COUNT {
        bloom_down_rts.push(RenderTarget::new(
            device,
            &format!("bloom-down-{i}"),
            mip_w,
            mip_h,
            taa_hdr_format,
            wgpu::TextureUsages::STORAGE_BINDING,
        ));
        if i < BLOOM_MIP_COUNT - 1 {
            let up_extra = if i == 0 && debug_readback {
                wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC
            } else {
                wgpu::TextureUsages::STORAGE_BINDING
            };
            bloom_up_rts.push(RenderTarget::new(
                device,
                &format!("bloom-up-{i}"),
                mip_w,
                mip_h,
                taa_hdr_format,
                up_extra,
            ));
        }
        mip_w = (mip_w >> 1).max(1);
        mip_h = (mip_h >> 1).max(1);
    }

    let ana_w = (render_w >> 2).max(1);
    let ana_h = (render_h >> 2).max(1);
    let ana_rt_a = RenderTarget::new(
        device,
        "ana-rt-a",
        ana_w,
        ana_h,
        taa_hdr_format,
        wgpu::TextureUsages::STORAGE_BINDING,
    );
    let ana_b_extra = if debug_readback {
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC
    } else {
        wgpu::TextureUsages::STORAGE_BINDING
    };
    let ana_rt_b = RenderTarget::new(
        device,
        "ana-rt-b",
        ana_w,
        ana_h,
        taa_hdr_format,
        ana_b_extra,
    );

    let composite_rt = RenderTarget::new(
        device,
        "composite-rt",
        render_w,
        render_h,
        composite_format,
        wgpu::TextureUsages::COPY_SRC,
    );

    ScaledTargets {
        scene_rt,
        taa_rts,
        bloom_down_rts,
        bloom_up_rts,
        ana_rt_a,
        ana_rt_b,
        composite_rt,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn create_scaled_targets(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene_hdr_format: wgpu::TextureFormat,
    scene_storage_required: bool,
    taa_hdr_format: wgpu::TextureFormat,
    composite_format: wgpu::TextureFormat,
    render_w: u32,
    render_h: u32,
    debug_readback: bool,
) -> ScaledTargets {
    let scaled = create_scaled_targets_unsubmitted(
        device,
        scene_hdr_format,
        scene_storage_required,
        taa_hdr_format,
        composite_format,
        render_w,
        render_h,
        debug_readback,
    );
    // Clear taa_rts, bloom_up_rts[0], ana_rt_b, composite_rt once on resize
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("clear-scaled-rts"),
    });
    encode_clear_views(
        &mut encoder,
        &[
            &scaled.taa_rts[0].view,
            &scaled.taa_rts[1].view,
            &scaled.bloom_up_rts[0].view,
            &scaled.ana_rt_b.view,
            &scaled.composite_rt.view,
        ],
    );
    queue.submit([encoder.finish()]);
    scaled
}

#[allow(clippy::too_many_arguments)]
pub(super) fn create_targets(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene_hdr_format: wgpu::TextureFormat,
    scene_storage_required: bool,
    taa_hdr_format: wgpu::TextureFormat,
    composite_format: wgpu::TextureFormat,
    render_w: u32,
    render_h: u32,
    win_w: u32,
    win_h: u32,
    debug_readback: bool,
) -> Targets {
    let scaled = create_scaled_targets_unsubmitted(
        device,
        scene_hdr_format,
        scene_storage_required,
        taa_hdr_format,
        composite_format,
        render_w,
        render_h,
        debug_readback,
    );
    let glass_w = (win_w / 4).max(64);
    let glass_h = (win_h / 4).max(64);
    let glass_temp_rt = RenderTarget::new(
        device,
        "glass-temp-rt",
        glass_w,
        glass_h,
        composite_format,
        wgpu::TextureUsages::empty(),
    );
    let glass_backdrop_rt = RenderTarget::new(
        device,
        "glass-backdrop-rt",
        glass_w,
        glass_h,
        composite_format,
        wgpu::TextureUsages::empty(),
    );
    // Coalesce all initial target clears into a single command encoder + submit
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("clear-post-targets"),
    });
    encode_clear_views(
        &mut encoder,
        &[
            &scaled.taa_rts[0].view,
            &scaled.taa_rts[1].view,
            &scaled.bloom_up_rts[0].view,
            &scaled.ana_rt_b.view,
            &scaled.composite_rt.view,
            &glass_backdrop_rt.view,
        ],
    );
    queue.submit([encoder.finish()]);

    Targets {
        scaled,
        glass_temp_rt,
        glass_backdrop_rt,
    }
}

pub(super) struct BindGroups {
    pub(super) scaled: ScaledBindGroups,
    pub(super) glass_bg_1: wgpu::BindGroup,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn create_scaled_bind_groups(
    device: &wgpu::Device,
    taa_bgl: &wgpu::BindGroupLayout,
    single_src_bgl: &wgpu::BindGroupLayout,
    bloom_sampled_compute_bgl: &wgpu::BindGroupLayout,
    bloom_up_compute_bgl: &wgpu::BindGroupLayout,
    ana_compute_bgl: &wgpu::BindGroupLayout,
    comp_bgl: &wgpu::BindGroupLayout,
    blit_bgl: &wgpu::BindGroupLayout,
    histogram_bgl: &wgpu::BindGroupLayout,
    s_linear: &wgpu::Sampler,
    taa_ubo: &wgpu::Buffer,
    bloom_pre_ubo: &wgpu::Buffer,
    bloom_down_ubos: &[wgpu::Buffer],
    bloom_up_ubos: &[wgpu::Buffer],
    ana_ubo_0: &wgpu::Buffer,
    ana_ubo_1: &wgpu::Buffer,
    comp_ubo: &wgpu::Buffer,
    glass_ubo_0: &wgpu::Buffer,
    histogram_ubo: &wgpu::Buffer,
    histogram_buf: &wgpu::Buffer,
    exposure_state_buf: &wgpu::Buffer,
    t: &ScaledTargets,
) -> ScaledBindGroups {
    let make_taa_bg = |read_idx: usize| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("taa-bg-{read_idx}")),
            layout: taa_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: taa_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&t.scene_rt.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&t.taa_rts[read_idx].view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(s_linear),
                },
            ],
        })
    };

    let make_bloom_pre_bg = |read_idx: usize| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("bloom-pre-bg-{read_idx}")),
            layout: bloom_sampled_compute_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bloom_pre_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&t.taa_rts[read_idx].view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(s_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&t.bloom_down_rts[0].view),
                },
            ],
        })
    };

    let make_comp_bg = |read_idx: usize| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("comp-bg-{read_idx}")),
            layout: comp_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: comp_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&t.taa_rts[read_idx].view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&t.bloom_up_rts[0].view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&t.ana_rt_b.view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(s_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: exposure_state_buf.as_entire_binding(),
                },
            ],
        })
    };

    let make_histogram_bg = |read_idx: usize| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("histogram-bg-{read_idx}")),
            layout: histogram_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: histogram_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&t.taa_rts[read_idx].view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: histogram_buf.as_entire_binding(),
                },
            ],
        })
    };

    let taa_bgs = [make_taa_bg(0), make_taa_bg(1)];
    let bloom_pre_bgs = [make_bloom_pre_bg(0), make_bloom_pre_bg(1)];
    let comp_bgs = [make_comp_bg(0), make_comp_bg(1)];
    let histogram_bgs = [make_histogram_bg(0), make_histogram_bg(1)];

    let mut bloom_down_bgs = vec![None];
    for (i, ubo) in bloom_down_ubos.iter().enumerate().skip(1) {
        bloom_down_bgs.push(Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("bloom-down-bg-{i}")),
            layout: bloom_sampled_compute_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&t.bloom_down_rts[i - 1].view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(s_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&t.bloom_down_rts[i].view),
                },
            ],
        })));
    }

    let mut bloom_up_bgs = Vec::with_capacity(BLOOM_MIP_COUNT - 1);
    for (i, ubo) in bloom_up_ubos.iter().enumerate().take(BLOOM_MIP_COUNT - 1) {
        let low_src = if i == BLOOM_MIP_COUNT - 2 {
            &t.bloom_down_rts[i + 1].view
        } else {
            &t.bloom_up_rts[i + 1].view
        };
        let high_src = &t.bloom_down_rts[i].view;
        bloom_up_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("bloom-up-bg-{i}")),
            layout: bloom_up_compute_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(low_src),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(high_src),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(s_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&t.bloom_up_rts[i].view),
                },
            ],
        }));
    }

    let ana_bg_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ana-bg-0"),
        layout: ana_compute_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ana_ubo_0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&t.bloom_down_rts[1].view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&t.ana_rt_a.view),
            },
        ],
    });
    let ana_bg_1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ana-bg-1"),
        layout: ana_compute_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ana_ubo_1.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&t.ana_rt_a.view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&t.ana_rt_b.view),
            },
        ],
    });

    let glass_bg_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glass-bg-0"),
        layout: single_src_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: glass_ubo_0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&t.composite_rt.view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(s_linear),
            },
        ],
    });
    let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("blit-bg"),
        layout: blit_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&t.composite_rt.view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(s_linear),
            },
        ],
    });

    ScaledBindGroups {
        taa_bgs,
        bloom_pre_bgs,
        bloom_down_bgs,
        bloom_up_bgs,
        ana_bg_0,
        ana_bg_1,
        comp_bgs,
        glass_bg_0,
        blit_bg,
        histogram_bgs,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn create_bind_groups(
    device: &wgpu::Device,
    taa_bgl: &wgpu::BindGroupLayout,
    single_src_bgl: &wgpu::BindGroupLayout,
    bloom_sampled_compute_bgl: &wgpu::BindGroupLayout,
    bloom_up_compute_bgl: &wgpu::BindGroupLayout,
    ana_compute_bgl: &wgpu::BindGroupLayout,
    comp_bgl: &wgpu::BindGroupLayout,
    blit_bgl: &wgpu::BindGroupLayout,
    histogram_bgl: &wgpu::BindGroupLayout,
    s_linear: &wgpu::Sampler,
    taa_ubo: &wgpu::Buffer,
    bloom_pre_ubo: &wgpu::Buffer,
    bloom_down_ubos: &[wgpu::Buffer],
    bloom_up_ubos: &[wgpu::Buffer],
    ana_ubo_0: &wgpu::Buffer,
    ana_ubo_1: &wgpu::Buffer,
    comp_ubo: &wgpu::Buffer,
    glass_ubo_0: &wgpu::Buffer,
    glass_ubo_1: &wgpu::Buffer,
    histogram_ubo: &wgpu::Buffer,
    histogram_buf: &wgpu::Buffer,
    exposure_state_buf: &wgpu::Buffer,
    t: &Targets,
) -> BindGroups {
    let scaled = create_scaled_bind_groups(
        device,
        taa_bgl,
        single_src_bgl,
        bloom_sampled_compute_bgl,
        bloom_up_compute_bgl,
        ana_compute_bgl,
        comp_bgl,
        blit_bgl,
        histogram_bgl,
        s_linear,
        taa_ubo,
        bloom_pre_ubo,
        bloom_down_ubos,
        bloom_up_ubos,
        ana_ubo_0,
        ana_ubo_1,
        comp_ubo,
        glass_ubo_0,
        histogram_ubo,
        histogram_buf,
        exposure_state_buf,
        &t.scaled,
    );
    let glass_bg_1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glass-bg-1"),
        layout: single_src_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: glass_ubo_1.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&t.glass_temp_rt.view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(s_linear),
            },
        ],
    });

    BindGroups { scaled, glass_bg_1 }
}
