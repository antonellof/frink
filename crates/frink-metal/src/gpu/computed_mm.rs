//! The GEMM over two computed tensors, a matrix a slice: a product inside
//! an attention, where neither operand is a weight.

use super::*;

/// `slices` products side by side: `x[s] · w[s]ᵀ` of `w[s]`, `[rows][cols]`,
/// and `x[s]`, `[batch][cols]`.
#[derive(Clone, Copy)]
pub struct ComputedProduct<'a> {
    pub w: &'a [f32],
    pub x: &'a [f32],
    pub slices: usize,
    pub rows: usize,
    pub cols: usize,
    pub batch: usize,
}

/// Whether ggml-metal multiplies `batch` rows by an F32 matrix `cols` wide
/// in the GEMM ([`crate::few_row::mat_path`]'s rule, by the rows of one
/// slice). Every other kernel it has for F32 rounds nothing.
pub fn f32_takes_gemm(cols: usize, batch: usize) -> bool {
    crate::few_row::plane_takes_gemm("F32", cols, batch)
}

/// `[slices][batch][rows]` through the GEMM, in one command buffer, or
/// `None` where [`f32_takes_gemm`] says no. Both operands are copied:
/// [`launch_plain_gemm`] keeps its weights by address, and a computed
/// tensor's address holds another one a moment later.
pub fn launch_computed_gemm(p: &ComputedProduct<'_>) -> Result<Option<Vec<f32>>, MetalError> {
    if p.slices == 0 || p.rows == 0 || !f32_takes_gemm(p.cols, p.batch) {
        return Ok(None);
    }
    let (matrix, input, output) = (p.rows * p.cols, p.batch * p.cols, p.batch * p.rows);
    assert_eq!(p.w.len(), p.slices * matrix);
    assert_eq!(p.x.len(), p.slices * input);

    let shared = shared_metal()?;
    let device = &shared.device;
    let weights = crate::host_copy::upload(device, p.w)?;
    let clock = crate::timing::SubmitClock::start();
    let cmd_buf = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let mut encoded = Vec::with_capacity(p.slices);
    for s in 0..p.slices {
        let x = crate::host_copy::upload(device, &p.x[s * input..(s + 1) * input])?;
        let out = borrow_scratch(device, output * 4, MTLResourceOptions::StorageModeShared)?;
        let w = ResidentWeightBuffer::computed(weights.clone(), s * matrix * 4);
        let l = f32_mul_mm_sg_launch(&p.w[s * matrix..(s + 1) * matrix], p.rows, p.cols, false)
            .ok_or(MetalError::CommandFailed)?;
        encoded.push((x, out, w, l));
    }
    let enc = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    let all = encoded.iter().try_for_each(|(x, out, w, l)| {
        encode_gemm_tiles(&enc, device, l, w, x, out.get(), p.batch)
    });
    // Before the error goes up: an encoder dropped open aborts.
    enc.endEncoding();
    all?;
    crate::timing::commit_wait_note(&cmd_buf, "gemm-computed", 32, clock);
    let mut product = Vec::with_capacity(p.slices * output);
    for (_, out, _, _) in &encoded {
        product.extend(crate::host_copy::read::<f32>(out.get(), output));
    }
    Ok(Some(product))
}
