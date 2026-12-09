use std::sync::{Arc, Mutex, OnceLock};

use super::types::*;

pub const MAX_GPU_BATCH: usize = 1024;

const WGSL_SHADER: &str = r#"
struct GpuClaw {
    feat: u32,
    weight: f32,
};

struct GpuCell {
    claws: array<GpuClaw, 8>,
};

@group(0) @binding(0) var<storage, read> cells: array<GpuCell>;
@group(0) @binding(1) var<storage, read> white_bits: array<u32>;
@group(0) @binding(2) var<storage, read> black_bits: array<u32>;
@group(0) @binding(3) var<storage, read_write> potentials: array<f32>;

// Must match `GAMMA_DENDRITIC` in `snn/types.rs` exactly. The CPU kernels are
// the reference this shader is tested against; a mismatch here silently
// changed every Kenyon-cell potential on the GPU path.
const GAMMA: f32 = 0.75;

fn is_active(batch_idx: u32, cell_idx: u32, feat: u32) -> bool {
    let word = feat / 32u;
    let bit = feat % 32u;
    if (word >= 32u) {
        return false;
    }
    let offset = batch_idx * 32u + word;
    if (cell_idx < 32768u) {
        return ((white_bits[offset] >> bit) & 1u) != 0u;
    } else {
        return ((black_bits[offset] >> bit) & 1u) != 0u;
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell_idx = id.x;
    let batch_idx = id.y;
    if (cell_idx >= 65536u) {
        return;
    }

    var acc: f32 = 0.0;
    let cell = cells[cell_idx];

    for (var b = 0u; b < 4u; b = b + 1u) {
        let c0 = cell.claws[b * 2u];
        let c1 = cell.claws[b * 2u + 1u];

        let act0 = is_active(batch_idx, cell_idx, c0.feat);
        let act1 = is_active(batch_idx, cell_idx, c1.feat);

        let e0 = select(0.0, c0.weight, act0);
        let e1 = select(0.0, c1.weight, act1);

        let linear = e0 + e1;
        let prod = e0 * e1;

        var coin: f32 = 0.0;
        if (prod > 0.0) {
            coin = GAMMA * prod * sign(e0);
        }

        // Parenthesised to match `sum += linear + coincidence` in
        // `membrane_from_mask`: WGSL `+` is left-associative.
        acc = acc + (linear + coin);
    }

    let out_idx = batch_idx * 65536u + cell_idx;
    potentials[out_idx] = acc;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuClaw {
    pub feat: u32,
    pub weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuCell {
    pub claws: [GpuClaw; 8],
}

pub struct WgpuSnnEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    _bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    cells_buffer: wgpu::Buffer,
    white_bits_buffer: wgpu::Buffer,
    black_bits_buffer: wgpu::Buffer,
    potentials_buffer: wgpu::Buffer,
    staging_buffer: wgpu::Buffer,
    adapter_name: String,
    backend_name: String,
    /// `weights_version` of the cell buffer currently resident on the GPU.
    weights_loaded: u64,
}

impl WgpuSnnEngine {
    /// Attempt to initialize the WebGPU compute engine with Mega-Batch support.
    /// Returns `None` if no compatible GPU adapter is available.
    pub fn try_init() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter = pollster_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))?;

        let adapter_info = adapter.get_info();
        let adapter_name = adapter_info.name;
        let backend_name = format!("{:?}", adapter_info.backend);

        let (device, queue) = pollster_block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("ChessSNN WGPU Compute Device"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("snn_eval_batch.wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SHADER.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("snn_eval_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("snn_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("snn_compute_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let cells_size = (TOTAL_KENYON_CELLS * std::mem::size_of::<GpuCell>()) as wgpu::BufferAddress;
        let bits_size = (MAX_GPU_BATCH * 32 * std::mem::size_of::<u32>()) as wgpu::BufferAddress;
        let potentials_size = (MAX_GPU_BATCH * TOTAL_KENYON_CELLS * std::mem::size_of::<f32>()) as wgpu::BufferAddress;

        let cells_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cells_buffer"),
            size: cells_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let white_bits_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("white_bits_buffer"),
            size: bits_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let black_bits_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("black_bits_buffer"),
            size: bits_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let potentials_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("potentials_buffer"),
            size: potentials_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging_buffer"),
            size: potentials_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("snn_bind_group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cells_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: white_bits_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: black_bits_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: potentials_buffer.as_entire_binding(),
                },
            ],
        });

        Some(Self {
            device,
            queue,
            pipeline,
            _bind_group_layout: bind_group_layout,
            bind_group,
            cells_buffer,
            white_bits_buffer,
            black_bits_buffer,
            potentials_buffer,
            staging_buffer,
            adapter_name,
            backend_name,
            weights_loaded: u64::MAX,
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }

    /// Upload connectome cell claws if the weights changed.
    pub fn sync_weights(&mut self, connectome: &super::FlyConnectome) {
        if self.weights_loaded == connectome.weights_version {
            return;
        }

        let mut gpu_cells: Vec<GpuCell> = Vec::with_capacity(TOTAL_KENYON_CELLS);
        for kc in connectome.kenyon_cells.iter() {
            let mut cell = GpuCell::default();
            for (idx, claw) in kc.claws.iter().enumerate() {
                cell.claws[idx] = GpuClaw {
                    feat: claw.feature_idx as u32,
                    weight: claw.weight,
                };
            }
            gpu_cells.push(cell);
        }

        self.queue.write_buffer(&self.cells_buffer, 0, bytemuck::cast_slice(&gpu_cells));
        self.weights_loaded = connectome.weights_version;
    }

    /// Execute the WebGPU compute shader for a single position.
    pub fn compute_potentials(
        &self,
        white_words: &[u32; 32],
        black_words: &[u32; 32],
        out_potentials: &mut [f32],
    ) -> Result<(), String> {
        self.compute_potentials_batch(white_words, black_words, 1, out_potentials)
    }

    /// Execute the 2D WebGPU compute shader to evaluate membrane potentials for a Mega-Batch
    /// of up to 2048 board positions in parallel across all GPU cores.
    pub fn compute_potentials_batch(
        &self,
        white_words: &[u32],
        black_words: &[u32],
        batch_size: usize,
        out_potentials: &mut [f32],
    ) -> Result<(), String> {
        if batch_size == 0 || batch_size > MAX_GPU_BATCH {
            return Err(format!("Invalid batch size {batch_size}, must be 1..={MAX_GPU_BATCH}"));
        }
        if white_words.len() < batch_size * 32 || black_words.len() < batch_size * 32 {
            return Err("Input bit words slice too small for requested batch size".to_string());
        }
        if out_potentials.len() < batch_size * TOTAL_KENYON_CELLS {
            return Err("Output potentials slice too small for requested batch size".to_string());
        }

        let white_slice = &white_words[..batch_size * 32];
        let black_slice = &black_words[..batch_size * 32];

        self.queue.write_buffer(&self.white_bits_buffer, 0, bytemuck::cast_slice(white_slice));
        self.queue.write_buffer(&self.black_bits_buffer, 0, bytemuck::cast_slice(black_slice));

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("snn_encoder"),
        });

        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("snn_compute_pass"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&self.pipeline);
            compute_pass.set_bind_group(0, &self.bind_group, &[]);
            // 2D dispatch: X = 65536 / 256 workgroups, Y = batch_size
            compute_pass.dispatch_workgroups((TOTAL_KENYON_CELLS as u32) / 256, batch_size as u32, 1);
        }

        let copy_size = (batch_size * TOTAL_KENYON_CELLS * std::mem::size_of::<f32>()) as wgpu::BufferAddress;
        encoder.copy_buffer_to_buffer(&self.potentials_buffer, 0, &self.staging_buffer, 0, copy_size);

        self.queue.submit(Some(encoder.finish()));

        // Map buffer to read back potentials into host memory
        let buffer_slice = self.staging_buffer.slice(..copy_size);
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = sender.send(res);
        });

        self.device.poll(wgpu::Maintain::Wait);

        match receiver.recv() {
            Ok(Ok(())) => {
                {
                    let data = buffer_slice.get_mapped_range();
                    let result_slice: &[f32] = bytemuck::cast_slice(&data);
                    out_potentials[..batch_size * TOTAL_KENYON_CELLS].copy_from_slice(result_slice);
                }
                self.staging_buffer.unmap();
                Ok(())
            }
            Ok(Err(e)) => Err(format!("GPU Buffer map error: {:?}", e)),
            Err(_) => Err("GPU Buffer mapping channel closed unexpectedly".to_string()),
        }
    }
}

/// Helper to run async future synchronously in tests and init
fn pollster_block_on<F: std::future::Future>(future: F) -> F::Output {
    tokio::task::block_in_place(|| tokio::runtime::Handle::current().block_on(future))
}

static GPU_ENGINE: OnceLock<Option<Arc<Mutex<WgpuSnnEngine>>>> = OnceLock::new();

/// Global singleton access to the GPU compute engine.
pub fn get_gpu_engine() -> Option<Arc<Mutex<WgpuSnnEngine>>> {
    GPU_ENGINE
        .get_or_init(|| {
            // Attempt to create wgpu engine inside tokio runtime context
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let _enter = handle.enter();
                WgpuSnnEngine::try_init().map(|e| Arc::new(Mutex::new(e)))
            } else {
                let rt = tokio::runtime::Runtime::new().ok()?;
                let _enter = rt.enter();
                WgpuSnnEngine::try_init().map(|e| Arc::new(Mutex::new(e)))
            }
        })
        .clone()
}

#[cfg(test)]
mod tests {
    use crate::chess::Board;
    use crate::snn::{ConnectomeSoA, EvalKernel, FlyConnectome};

    #[test]
    fn test_wgpu_engine_or_simd_fallback() {
        let connectome = FlyConnectome::new_seeded(42);
        let soa = ConnectomeSoA::from_connectome(&connectome);
        let board = Board::default();
        let ctx = crate::snn::types::RootCtx::default();
        let mut sc = crate::snn::types::EvalScratch::new();

        let out_gpu = soa.evaluate_with(EvalKernel::WebGpu, &board, &ctx, &mut sc, &connectome, false);
        let out_scalar = soa.evaluate_with(EvalKernel::Scalar, &board, &ctx, &mut sc, &connectome, false);

        assert_eq!(out_gpu.cp, out_scalar.cp);
        assert_eq!(out_gpu.side_adjusted, out_scalar.side_adjusted);
    }

    /// The shader must reproduce the CPU reference *bit for bit*, not merely to
    /// within a tolerance. A 1-ulp difference is enough to reorder Top-K
    /// selection and change the move played, so the whole engine is built around
    /// exact parity (no FMA, identical associativity). Comparing only `cp` is too
    /// weak: distinct potential vectors can collapse to the same centipawn.
    #[test]
    fn test_wgpu_potentials_are_bit_exact() {
        let connectome = FlyConnectome::new_seeded(0xC0FFEE);
        let soa = ConnectomeSoA::from_connectome(&connectome);
        let ctx = crate::snn::types::RootCtx::default();
        let mut sc_gpu = crate::snn::types::EvalScratch::new();
        let mut sc_cpu = crate::snn::types::EvalScratch::new();

        // A non-trivial position with active coincident claw pairs, otherwise
        // the GAMMA term is never exercised and a wrong constant passes.
        let board = Board::from_fen(
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        )
        .expect("valid fen");

        soa.evaluate_with(EvalKernel::WebGpu, &board, &ctx, &mut sc_gpu, &connectome, false);
        soa.evaluate_with(EvalKernel::Scalar, &board, &ctx, &mut sc_cpu, &connectome, false);

        assert_eq!(sc_gpu.potential.len(), sc_cpu.potential.len());
        let mut differing = 0usize;
        let mut max_ulps: u32 = 0;
        for (a, b) in sc_gpu.potential.iter().zip(sc_cpu.potential.iter()) {
            if a != b {
                differing += 1;
                let ulps = a.to_bits().abs_diff(b.to_bits());
                max_ulps = max_ulps.max(ulps);
            }
        }
        assert_eq!(
            differing, 0,
            "GPU shader diverged from the CPU reference in {differing} of {} Kenyon-cell \
             potentials (max {max_ulps} ulps); the shader is not bit-exact",
            sc_cpu.potential.len()
        );
    }

    #[test]
    fn test_wgpu_batch_potentials_are_bit_exact() {
        use crate::snn::TOTAL_KENYON_CELLS;
        use crate::snn::wgpu_engine::get_gpu_engine;

        let connectome = FlyConnectome::new_seeded(0x1337);
        let soa = ConnectomeSoA::from_connectome(&connectome);
        let ctx = crate::snn::types::RootCtx::default();

        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];

        let batch_size = fens.len();
        let mut white_words = Vec::with_capacity(batch_size * 32);
        let mut black_words = Vec::with_capacity(batch_size * 32);
        let mut cpu_potentials = Vec::with_capacity(batch_size * TOTAL_KENYON_CELLS);

        for fen in &fens {
            let board = Board::from_fen(fen).expect("valid fen");
            let mut ww = [0u32; 32];
            let mut bw = [0u32; 32];
            ConnectomeSoA::extract_feature_words(&board, &ctx, &mut ww, &mut bw);
            white_words.extend_from_slice(&ww);
            black_words.extend_from_slice(&bw);

            let mut sc = crate::snn::types::EvalScratch::new();
            soa.evaluate_with(crate::snn::EvalKernel::Scalar, &board, &ctx, &mut sc, &connectome, false);
            cpu_potentials.extend_from_slice(&sc.potential);
        }

        let gpu_engine_arc = match get_gpu_engine() {
            Some(arc) => arc,
            None => return, // Skip test on headless environments with no GPU
        };
        let mut gpu_engine = gpu_engine_arc.lock().unwrap();
        gpu_engine.sync_weights(&connectome);

        let mut gpu_potentials = vec![0.0f32; batch_size * TOTAL_KENYON_CELLS];
        let res = gpu_engine.compute_potentials_batch(&white_words, &black_words, batch_size, &mut gpu_potentials);
        assert!(res.is_ok(), "GPU batch compute failed: {:?}", res);

        let mut differing = 0usize;
        for (i, (&gpu_val, &cpu_val)) in gpu_potentials.iter().zip(cpu_potentials.iter()).enumerate() {
            if gpu_val != cpu_val {
                differing += 1;
                if differing <= 5 {
                    let board_idx = i / TOTAL_KENYON_CELLS;
                    let cell_idx = i % TOTAL_KENYON_CELLS;
                    eprintln!("Mismatch board {board_idx} cell {cell_idx}: GPU={gpu_val} CPU={cpu_val}");
                }
            }
        }
        assert_eq!(differing, 0, "GPU batch shader diverged from CPU scalar in {differing} cells");
    }
}
