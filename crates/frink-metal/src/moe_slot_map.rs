//! Routed-expert ids rewritten to the slab slots that hold them, on
//! the device.
//!
//! The packed MoE kernels read expert `id` at `plane + id * stride`.
//! For a resident layer the plane is the checkpoint's expert tensor and
//! the id is the router's. For a streamed layer
//! (`frink_core::expert_store`) the plane is the store's slot slab and
//! the stride its slot size, so the kernels need the SLOT each routed
//! expert sits in, not the expert's index. When the router runs on the
//! host the decoder rewrites the ids itself before upload; when it runs
//! inside a command buffer (the fused prefill stack), this kernel does
//! it between the top-k and the id GEMMs, from a map the decoder built
//! while pinning the layer. Nothing else about the launch changes: the
//! same kernels, over a different plane.

use crate::dispatch::dispatch_counted;
use crate::gpu::{ensure_pipeline, MetalError};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLDevice, MTLSize};
use std::ptr::NonNull;

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `slots[i] = slot_of[ids[i]]`: each routed (token, k) entry's expert,
// as the slot of the plane that holds it.
kernel void moe_ids_to_slots(
    device const int* ids [[buffer(0)]],
    device const uint* slot_of [[buffer(1)]],
    device int* slots [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    slots[i] = int(slot_of[ids[i]]);
}

// The same for a map with experts missing (`NO_SLOT`): such an entry reads
// `some`, a slot that is held, and weighs nothing.
kernel void moe_ids_to_held_slots(
    device const int* ids [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const uint* slot_of [[buffer(2)]],
    device int* slots [[buffer(3)]],
    device float* used [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    constant uint& n_experts [[buffer(6)]],
    constant uint& some [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    const uint e = uint(ids[i]);
    const uint s = e < n_experts ? slot_of[e] : 0xFFFFFFFFu;
    const bool held = s != 0xFFFFFFFFu;
    slots[i] = int(held ? s : some);
    used[i] = held ? w[i] : 0.0f;
}
"#;

/// The slot of an expert that no slot holds.
pub const NO_SLOT: u32 = u32::MAX;

const TG: usize = 256;

/// The host twin of the kernel: `slot_of[id]` for every id. What the
/// host-routed launches apply before upload, and what the kernel's test
/// holds it to.
pub fn ids_to_slots(ids: &[i32], slot_of: &[u32]) -> Vec<i32> {
    ids.iter().map(|&id| slot_of[id as usize] as i32).collect()
}

/// `slots[i] = slot_of[ids[i]]` for `n` entries. `slot_of` must cover
/// every id the router can emit (`n_experts` entries), each a slot the
/// caller has pinned for as long as the command buffer runs.
pub(crate) fn encode_ids_to_slots(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    ids: &ProtocolObject<dyn MTLBuffer>,
    slot_of: &ProtocolObject<dyn MTLBuffer>,
    slots: &ProtocolObject<dyn MTLBuffer>,
    n: usize,
) -> Result<(), MetalError> {
    let pipe = ensure_pipeline(device, SRC, "moe_ids_to_slots")?;
    encoder.setComputePipelineState(&pipe.0);
    // SAFETY: the bound buffers outlive the command buffer (the caller
    // holds them to the wait, and a command buffer retains what it
    // binds); `setBytes` copies the local.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(ids), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(slot_of), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(slots), 0, 2);
        let mut nn = n as u32;
        encoder.setBytes_length_atIndex(NonNull::new(&mut nn as *mut u32 as *mut _).unwrap(), 4, 3);
    }
    dispatch_counted(
        encoder,
        MTLSize {
            width: n.div_ceil(TG),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: TG,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// The slots of `n` routed entries under `map`, which may miss some
/// ([`NO_SLOT`]) but not all, and their weights with the missing ones' 0.
/// A result with a missing entry is wrong and finite: the caller learns of it
/// from the ids, and discards it.
pub(crate) fn encode_ids_to_held_slots(
    encoder: &crate::bind::Enc,
    device: &crate::bind::Dev,
    routes: crate::gpu::Routes<'_>,
    map: &[u32],
    slots: &ProtocolObject<dyn MTLBuffer>,
    used: &ProtocolObject<dyn MTLBuffer>,
    n: usize,
) -> Result<(), MetalError> {
    use crate::bind::{bind, elementwise, u, At};
    let some = map.iter().find(|&&s| s != NO_SLOT);
    let some = *some.ok_or(MetalError::Unsupported("a layer with no expert held"))?;
    let slot_of = upload_u32(device, map)?;
    let pipe = ensure_pipeline(device, SRC, "moe_ids_to_held_slots")?;
    encoder.setComputePipelineState(&pipe.0);
    let ids = At {
        buf: routes.ids.buf,
        off: routes.ids.offset,
    };
    bind(
        encoder,
        &[
            ids,
            routes.weights,
            At::of(&slot_of),
            At::of(slots),
            At::of(used),
        ],
        &[u(n), u(map.len()), some.to_ne_bytes()],
    );
    elementwise(encoder, n);
    Ok(())
}

/// A Shared buffer holding `data`, for the map and the test inputs.
pub(crate) fn upload_u32(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    data: &[u32],
) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, MetalError> {
    let mut owned = data.to_vec();
    if owned.is_empty() {
        owned.push(0);
    }
    // SAFETY: `owned` is `len * 4` initialised bytes, which Metal copies
    // before the call returns.
    unsafe {
        device.newBufferWithBytes_length_options(
            NonNull::new(owned.as_mut_ptr() as *mut _).unwrap(),
            owned.len() * 4,
            objc2_metal::MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(MetalError::BufferAllocFailed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::shared_metal;
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

    /// The kernel against its host twin, over a map that is not the
    /// identity and an expert routed twice: a kernel that wrote the id
    /// through, or indexed the map by position, disagrees on most
    /// entries.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn the_device_rewrite_matches_the_host_one() {
        let shared = shared_metal().expect("metal");
        let device = &shared.device;
        let slot_of: Vec<u32> = vec![9, 3, 14, 0, 7, 11, 2, 5];
        let ids: Vec<i32> = vec![4, 0, 7, 7, 1, 6, 3, 2, 5, 0, 2];
        let want = ids_to_slots(&ids, &slot_of);
        assert_ne!(want, ids, "the map must move ids for the test to see it");
        let as_u32: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        let ids_buf = upload_u32(device, &as_u32).unwrap();
        let map_buf = upload_u32(device, &slot_of).unwrap();
        let out_buf = upload_u32(device, &vec![u32::MAX; ids.len()]).unwrap();
        let cmd = shared.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        encode_ids_to_slots(&enc, device, &ids_buf, &map_buf, &out_buf, ids.len()).unwrap();
        enc.endEncoding();
        cmd.commit();
        crate::dispatch::wait_counted(&cmd);
        // SAFETY: a Shared buffer of `ids.len()` i32s the completed
        // command buffer wrote.
        let got = unsafe {
            std::slice::from_raw_parts(out_buf.contents().as_ptr() as *const i32, ids.len())
        }
        .to_vec();
        assert_eq!(got, want);
    }

    /// Runs the fused prefill stack's routed FFN over `moe` for `x` and
    /// returns `[n_tokens, hidden]`.
    fn prefill_ffn(moe: &crate::gpu::PrefillMoeMetal<'_>, x: &[f32], n_tokens: usize) -> Vec<f32> {
        use crate::gpu::{
            compute_encoder_concurrent, encode_moe_prefill_ffn, moe_packed_resident,
            resident_weight_buffer,
        };
        let shared = shared_metal().expect("metal");
        let device = &shared.device;
        let hidden = moe.packed.hidden_rows;
        let x_buf = crate::elem::tests::upload(device, x).unwrap();
        let xh_buf = crate::elem::tests::alloc(device, n_tokens * hidden).unwrap();
        let out_buf = crate::elem::tests::alloc(device, n_tokens * hidden).unwrap();
        let bound = moe_packed_resident(device, &moe.packed).unwrap();
        let router = resident_weight_buffer(device, moe.router.weights).unwrap();
        let cmd = shared.queue.commandBuffer().unwrap();
        let mut enc = compute_encoder_concurrent(&cmd).unwrap();
        encode_moe_prefill_ffn(
            &mut enc,
            &mut crate::kernel_timing::SpanClock::begin(device, 0),
            &cmd,
            &mut crate::mem_ranges::MemRanges::new(),
            device,
            moe,
            &bound,
            &router,
            None,
            &x_buf,
            &x_buf,
            &xh_buf,
            &out_buf,
            n_tokens,
        )
        .unwrap();
        enc.endEncoding();
        cmd.commit();
        crate::dispatch::wait_counted(&cmd);
        crate::elem::tests::read_f32(&out_buf, n_tokens * hidden)
    }

    /// The streamed form of the fused prefill FFN: the same experts laid
    /// out in a larger plane, in shuffled slots with junk between them,
    /// and a map from expert to slot. It must answer bit for bit what the
    /// expert-indexed plane answers, since the kernels and the bytes they
    /// read are the same; only the address of each expert moved.
    ///
    /// Sabotage: bucket `map0` by `route_ids` instead of `plane_ids` in
    /// `encode_moe_prefill_ffn` and the comparison goes red (the GEMMs
    /// read junk slots).
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn a_slot_mapped_plane_answers_what_the_expert_plane_does() {
        // Both sides of `few_row::id_path`'s 32 tokens.
        for n_tokens in [7, 40] {
            slot_mapped_matches(n_tokens);
        }
    }

    fn slot_mapped_matches(n_tokens: usize) {
        use crate::routed_log::RoutedLog;
        let (hidden, ffn, n_experts, top_k) = (64usize, 96usize, 6usize, 2usize);
        let row = |cols: usize| cols / 32 * 18;
        let (gate_stride, down_stride) = (ffn * row(hidden), hidden * row(ffn));
        let q4 = |n: usize, seed: usize| -> Vec<u8> {
            (0..n)
                .map(|i| {
                    // A small positive f16 scale at each block's head,
                    // pseudo-random nibbles after it.
                    match i % 18 {
                        0 => 0x00,
                        1 => 0x20 + ((i / 18 + seed) % 4) as u8,
                        _ => ((i * 2654435761 + seed * 97) >> 7) as u8,
                    }
                })
                .collect()
        };
        let gate: Vec<u8> = q4(n_experts * gate_stride, 1);
        let up: Vec<u8> = q4(n_experts * gate_stride, 2);
        let down: Vec<u8> = q4(n_experts * down_stride, 3);
        let router_w: Vec<f32> = (0..n_experts * hidden)
            .map(|i| (((i % hidden) as f32 * 0.031).cos() + (i / hidden) as f32 * 0.17) * 0.5)
            .collect();
        let x: Vec<f32> = (0..n_tokens * hidden)
            .map(|i| ((i as f32) * 0.0137).sin())
            .collect();
        let packed = |g: &'static [u8], u: &'static [u8], d: &'static [u8], n: usize| {
            crate::gpu::MoePackedQ4 {
                gate: g[..].into(),
                up: u[..].into(),
                down: d[..].into(),
                gate_stride,
                up_stride: gate_stride,
                down_stride,
                n_experts: n,
                ffn_rows: ffn,
                hidden_rows: hidden,
                gate_row_bytes: row(hidden),
                up_row_bytes: row(hidden),
                down_row_bytes: row(ffn),
                gate_kind: "Q4_0",
                up_kind: "Q4_0",
                down_kind: "Q4_0",
                scales: Default::default(),
            }
        };
        // Leaked so both planes outlive every cache that keys on them.
        let leak = |v: Vec<u8>| -> &'static [u8] { Box::leak(v.into_boxed_slice()) };
        let (still, moved) = (RoutedLog::new(), RoutedLog::new());
        let want = prefill_ffn(
            &crate::gpu::PrefillMoeMetal {
                router: crate::gpu::f32_mul_mm_sg_launch(&router_w, n_experts, hidden, false)
                    .unwrap(),
                top_k,
                renormalize: false,
                gate: Default::default(),
                act: crate::glu::GluMetal::Swiglu,
                packed: packed(
                    leak(gate.clone()),
                    leak(up.clone()),
                    leak(down.clone()),
                    n_experts,
                ),
                oai: None,
                experts_at: crate::gpu::ExpertsAt::Index,
                report: Some(still.slot(0)),
            },
            &x,
            n_tokens,
        );

        // Ten slots; expert e in slot slot_of[e]; the rest junk.
        let n_slots = 10usize;
        let slot_of: Vec<u32> = vec![7, 2, 9, 0, 5, 3];
        let scatter = |src: &[u8], stride: usize, seed: usize| -> Vec<u8> {
            let mut out = q4(n_slots * stride, seed);
            for (e, &s) in slot_of.iter().enumerate() {
                let s = s as usize;
                out[s * stride..(s + 1) * stride]
                    .copy_from_slice(&src[e * stride..(e + 1) * stride]);
            }
            out
        };
        let got = prefill_ffn(
            &crate::gpu::PrefillMoeMetal {
                router: crate::gpu::f32_mul_mm_sg_launch(&router_w, n_experts, hidden, false)
                    .unwrap(),
                top_k,
                renormalize: false,
                gate: Default::default(),
                act: crate::glu::GluMetal::Swiglu,
                packed: packed(
                    leak(scatter(&gate, gate_stride, 11)),
                    leak(scatter(&up, gate_stride, 12)),
                    leak(scatter(&down, down_stride, 13)),
                    n_slots,
                ),
                oai: None,
                experts_at: crate::gpu::ExpertsAt::Slots(&slot_of),
                report: Some(moved.slot(0)),
            },
            &x,
            n_tokens,
        );
        // An onlooker is told experts, wherever they sit.
        assert_eq!(moved.read(), still.read());
        assert!(
            want.iter().any(|v| *v != 0.0),
            "a zero FFN compares nothing"
        );
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "elem {i}: slot-mapped {g} vs resident {w}"
            );
        }
    }
}
