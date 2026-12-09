pub mod accumulator;
pub mod central_complex;
pub mod credit;
pub mod connectome;
pub mod graph_engine;
pub mod io;
pub mod nte_bridge;
pub mod opening_memory;
pub mod plasticity;
pub mod soa;
pub mod types;
pub mod wgpu_engine;

pub use accumulator::SpikeAccumulator;
pub use central_complex::{CentralComplex, PawnSkeletonType, RingNeurons};
pub use credit::{EligibilityTraces, TOTAL_CLAWS};
pub use connectome::{material_balance, FlyConnectome};
pub use graph_engine::{
    ClusterSummary, ConnectomeGraphSnapshot, ConnectomeGraphTopology, GodNeuron, GraphEdgeDto,
    GraphNodeDto, GraphPruneReport, NodeKind, ReceptorBand,
};
pub use io::BrainIO;
pub use nte_bridge::{NteConnectomeBridge, NteTransferReport};
pub use opening_memory::{
    OpeningEvent, OpeningRingMemory, OpeningTrace, OPENING_PLY_LIMIT, RING_MEMORY_CAPACITY,
};
pub use plasticity::StdpPlasticityEngine;
pub use soa::{ConnectomeSoA, EvalKernel, KcBlock, SOA_WEIGHT_DRIFT_REBUILD};
pub use wgpu_engine::{get_gpu_engine, WgpuSnnEngine};
pub use types::*;
