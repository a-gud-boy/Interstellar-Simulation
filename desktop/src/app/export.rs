use std::sync::Arc;

use interstellar_desktop::renderer::post::PostPipeline;
use interstellar_desktop::renderer::{
    SharedGpuAssets, encode_rgba8_readback_into, map_rgba8_readback_buffer,
    request_device_with_fallback,
};
use interstellar_desktop::sims::{SimId, SimInput, create_simulation};

use super::cli::{CliArgs, needs_procedural_sky};

pub fn run_export_parity(cli: &CliArgs, out_dir: &std::path::Path) {
    std::fs::create_dir_all(out_dir).expect("Failed to create parity export directory");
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
    })
    .expect("No GPU adapter available for --export-parity");

    let adapter_info = adapter.get_info();
    let (device, queue) = request_device_with_fallback(&adapter, "export-parity-device", false)
        .expect("Failed to create device for --export-parity");

    let device = Arc::new(device);
    let queue = Arc::new(queue);
    let mut assets = SharedGpuAssets::new(
        device.clone(),
        queue.clone(),
        adapter_info,
        true,
        None,
        None,
    );

    let targets: Vec<SimId> = if let Some(csv) = &cli.parity_sims {
        if csv.eq_ignore_ascii_case("all") {
            SimId::ALL.to_vec()
        } else {
            csv.split(',')
                .filter_map(|s| SimId::from_cli_name(s.trim()))
                .collect()
        }
    } else if let Some(one) = cli.start_sim {
        vec![one]
    } else {
        SimId::ALL.to_vec()
    };

    let mut post = PostPipeline::new_with_cache(
        &assets.device,
        &assets.queue,
        assets.s_linear_clamp.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        cli.width,
        cli.height,
        1.0,
        1.5,
        1.0,
        assets.wgpu_pipeline_cache(),
    );

    let mut manifest_entries = Vec::new();
    for sim_id in targets {
        let mut sim = create_simulation(sim_id, &mut assets);
        post.set_scene_storage_required(&assets.device, sim.requires_scene_storage());
        sim.apply_preset(0);
        sim.set_paused(true);
        let input = SimInput {
            viewport_w: cli.width as f32,
            viewport_h: cli.height as f32,
            ..Default::default()
        };
        let _ = sim.step(0.0, &input);
        for _ in 0..40 {
            let _ = sim.step(0.05, &input);
        }
        if needs_procedural_sky(sim_id, sim.get_i32("skyMode")) && assets.ensure_procedural_sky_a()
        {
            sim.rebuild_bind_groups(&mut assets);
        }
        post.reset_accumulation(true);
        let mut post_params = sim.post_params(false, 0.0);
        post_params.paused = true;

        let plan = interstellar_desktop::renderer::post::FramePlan {
            run_raytrace: true,
            run_post: true,
            jitter: [0.0, 0.0],
            blend_factor: 1.0,
            is_progressive: true,
        };
        let mut encoder = assets
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("parity-export-enc"),
            });
        sim.encode_frame(
            &assets,
            &mut encoder,
            &post.scene_rt.view,
            post.render_width,
            post.render_height,
            1,
            [0.0, 0.0],
            0.0,
            true,
        );
        post.set_camera_frame(sim.taa_camera_frame());
        post.encode_taa(&assets.device, &assets.queue, &mut encoder, &plan);
        post.encode_post_and_composite(&assets.queue, &mut encoder, &post_params, false);
        let (staging, padded_bpr) = encode_rgba8_readback_into(
            &assets.device,
            &mut encoder,
            &post.composite_rt.texture,
            post.render_width,
            post.render_height,
        );
        assets.queue.submit([encoder.finish()]);

        let rgba = map_rgba8_readback_buffer(
            &assets.device,
            &staging,
            post.render_width,
            post.render_height,
            padded_bpr,
        );
        let filename = format!("{}.png", sim_id.cli_name());
        image::save_buffer(
            out_dir.join(&filename),
            &rgba,
            post.render_width,
            post.render_height,
            image::ColorType::Rgba8,
        )
        .expect("Failed to write parity PNG");
        println!(
            "[export-parity] {} -> {} ({}x{})",
            sim_id.cli_name(),
            filename,
            post.render_width,
            post.render_height
        );
        manifest_entries.push(format!(
            "  {{\"id\":\"{}\",\"file\":\"{}\",\"width\":{},\"height\":{}}}",
            sim_id.cli_name(),
            filename,
            post.render_width,
            post.render_height
        ));
    }

    assets.save_pipeline_cache();
    let manifest = format!("[\n{}\n]\n", manifest_entries.join(",\n"));
    std::fs::write(out_dir.join("manifest.json"), manifest)
        .expect("Failed to write parity manifest.json");
}
