use bytemuck::{Pod, Zeroable};

use crate::shaders;

pub const ADAPTIVE_TILE_SIZE: u32 = 8;
pub const DEFAULT_CONTRAST_THRESHOLD: f32 = 0.14;
pub const DEFAULT_CURVATURE_THRESHOLD: f32 = 0.30;
pub const DEFAULT_GRAD_THRESHOLD: f32 = 0.075;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TileClassifyUniforms {
    dims_max_tiles: [u32; 4],
    thresholds: [f32; 4],
}

pub struct AdaptiveTilePass {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    reset_src_buf: wgpu::Buffer,
    dispatch_args_buf: wgpu::Buffer,
    tile_worklist_buf: wgpu::Buffer,
    width: u32,
    height: u32,
    tiles_x: u32,
    tiles_y: u32,
    total_tiles: u32,
    worklist_capacity: u32,
    contrast_threshold: f32,
    curvature_threshold: f32,
    grad_threshold: f32,
    cached_classify_bg: Option<(wgpu::TextureView, u32, wgpu::BindGroup)>,
}

impl AdaptiveTilePass {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self::new_with_cache(device, queue, None)
    }

    pub fn new_with_cache(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline_cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        Self::with_thresholds_cached(
            device,
            queue,
            DEFAULT_CONTRAST_THRESHOLD,
            DEFAULT_CURVATURE_THRESHOLD,
            DEFAULT_GRAD_THRESHOLD,
            pipeline_cache,
        )
    }

    pub fn with_thresholds(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        contrast_threshold: f32,
        curvature_threshold: f32,
        grad_threshold: f32,
    ) -> Self {
        Self::with_thresholds_cached(
            device,
            queue,
            contrast_threshold,
            curvature_threshold,
            grad_threshold,
            None,
        )
    }

    pub fn with_thresholds_cached(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        contrast_threshold: f32,
        curvature_threshold: f32,
        grad_threshold: f32,
        pipeline_cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tile-classify-wgsl"),
            source: wgpu::ShaderSource::Wgsl(shaders::TILE_CLASSIFY.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("adaptive-tile-classify-bgl"),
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("adaptive-tile-classify-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("adaptive-tile-classify-pipe"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: pipeline_cache,
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("adaptive-tile-ubo"),
            size: std::mem::size_of::<TileClassifyUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let init_args: [u32; 4] = [0, 1, 1, 0];
        let reset_src_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("adaptive-tile-reset-src"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&reset_src_buf, 0, bytemuck::cast_slice(&init_args));

        let dispatch_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("adaptive-tile-dispatch-args"),
            size: 16,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&dispatch_args_buf, 0, bytemuck::cast_slice(&init_args));

        let tile_worklist_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("adaptive-tile-worklist-init"),
            size: 64 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        Self {
            bgl,
            pipeline,
            uniform_buf,
            reset_src_buf,
            dispatch_args_buf,
            tile_worklist_buf,
            width: 0,
            height: 0,
            tiles_x: 0,
            tiles_y: 0,
            total_tiles: 0,
            worklist_capacity: 64,
            contrast_threshold,
            curvature_threshold,
            grad_threshold,
            cached_classify_bg: None,
        }
    }

    pub fn ensure_size(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
    ) -> bool {
        let w = width.max(1);
        let h = height.max(1);
        let tiles_x = w.div_ceil(ADAPTIVE_TILE_SIZE).max(1);
        let tiles_y = h.div_ceil(ADAPTIVE_TILE_SIZE).max(1);
        let total_tiles = tiles_x.saturating_mul(tiles_y).max(1);

        let reallocated = total_tiles > self.worklist_capacity;
        if reallocated {
            self.worklist_capacity = total_tiles;
            self.tile_worklist_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("adaptive-tile-worklist-{total_tiles}")),
                size: (total_tiles as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
        }

        if w != self.width || h != self.height || reallocated {
            self.width = w;
            self.height = h;
            self.tiles_x = tiles_x;
            self.tiles_y = tiles_y;
            self.total_tiles = total_tiles;

            let ubo = TileClassifyUniforms {
                dims_max_tiles: [w, h, tiles_x, total_tiles],
                thresholds: [
                    self.contrast_threshold,
                    self.curvature_threshold,
                    self.grad_threshold,
                    0.0,
                ],
            };
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&ubo));
            return true;
        }

        false
    }

    pub fn set_thresholds(
        &mut self,
        queue: &wgpu::Queue,
        contrast_threshold: f32,
        curvature_threshold: f32,
        grad_threshold: f32,
    ) {
        if (self.contrast_threshold - contrast_threshold).abs() < 1e-5
            && (self.curvature_threshold - curvature_threshold).abs() < 1e-5
            && (self.grad_threshold - grad_threshold).abs() < 1e-5
        {
            return;
        }
        self.contrast_threshold = contrast_threshold;
        self.curvature_threshold = curvature_threshold;
        self.grad_threshold = grad_threshold;
        if self.total_tiles > 0 {
            let thresholds: [f32; 4] =
                [contrast_threshold, curvature_threshold, grad_threshold, 0.0];
            queue.write_buffer(&self.uniform_buf, 16, bytemuck::cast_slice(&thresholds));
        }
    }

    pub fn encode_classify(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        scene_view: &wgpu::TextureView,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        if self.total_tiles == 0 {
            return;
        }

        let needs_rebuild = match &self.cached_classify_bg {
            Some((cached_view, cached_cap, _)) => {
                *cached_view != *scene_view || *cached_cap != self.worklist_capacity
            }
            None => true,
        };
        if needs_rebuild {
            let classify_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("adaptive-tile-classify-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(scene_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.dispatch_args_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.tile_worklist_buf.as_entire_binding(),
                    },
                ],
            });
            self.cached_classify_bg =
                Some((scene_view.clone(), self.worklist_capacity, classify_bg));
        }

        let (_, _, classify_bg) = self.cached_classify_bg.as_ref().unwrap();

        encoder.copy_buffer_to_buffer(&self.reset_src_buf, 0, &self.dispatch_args_buf, 0, 16);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("adaptive-tile-classify"),
            timestamp_writes,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, classify_bg, &[]);
        pass.dispatch_workgroups(self.tiles_x, self.tiles_y, 1);
    }

    pub fn dispatch_args_buffer(&self) -> &wgpu::Buffer {
        &self.dispatch_args_buf
    }

    pub fn tile_worklist_buffer(&self) -> &wgpu::Buffer {
        &self.tile_worklist_buf
    }

    pub fn tiles_x(&self) -> u32 {
        self.tiles_x
    }

    pub fn tiles_y(&self) -> u32 {
        self.tiles_y
    }

    pub fn total_tiles(&self) -> u32 {
        self.total_tiles
    }
}
