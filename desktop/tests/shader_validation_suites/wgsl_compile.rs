use crate::common::gpu_test_lock;
use interstellar_desktop::shaders;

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
