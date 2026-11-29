"""Fused CUDA kernels for the small-model connectome demo (``browser_small.SmallSimulator``).

One thread advances one (cell, circuit) row by one ms with the folded small-model update, the same
equations and summation order as the browser's WGSL kernel: weights in constant memory, state in a
structure-of-arrays layout (``h[k * rows + r]``, ``tr[j * rows + r]``) so that every load and store is
coalesced. A second kernel gathers each row's signed input from the CSR graph.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

CUDA_HOME = Path.home() / ".local/nvidia/Linux_x86_64/26.3/cuda/13.1"

SOURCE = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__constant__ float c_keep[64];
__constant__ float c_fe[64];
__constant__ float c_fi[64];
__constant__ float c_de[32];
__constant__ float c_di[32];
__constant__ float c_shift[32];
__constant__ float c_wf[32 * 64];
__constant__ float c_wih[96 * 32];
__constant__ float c_bih[96];
__constant__ float c_whh[96 * 32];
__constant__ float c_bhh[96];
__constant__ float c_wv[64];
__constant__ float c_misc[2];  // bv, sum(wv)

__device__ __forceinline__ float sigmoid_(float v) { return 1.0f / (1.0f + expf(-v)); }

// One ms of every free row. s: signed input (rows); h: (32, rows); tr: (64, rows); a: (rows) out.
__global__ void neuron_kernel(const float* __restrict__ s, float* __restrict__ h, float* __restrict__ tr,
                              float* __restrict__ a, int rows) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const float sv = s[r];
  const float e = fmaxf(sv, 0.0f), i = fmaxf(-sv, 0.0f);
  float x[32];
#pragma unroll
  for (int k = 0; k < 32; k++) x[k] = 0.0f;
#pragma unroll
  for (int j = 0; j < 64; j++) {
    const float t = c_keep[j] * tr[j * rows + r] + e * c_fe[j] - i * c_fi[j];
    tr[j * rows + r] = t;
#pragma unroll
    for (int k = 0; k < 32; k++) x[k] = fmaf(c_wf[k * 64 + j], t, x[k]);
  }
  float mean = 0.0f;
#pragma unroll
  for (int k = 0; k < 32; k++) {
    x[k] = x[k] + e * c_de[k] - i * c_di[k] + c_shift[k];
    mean += x[k];
  }
  mean *= (1.0f / 32.0f);
  float var = 0.0f;
#pragma unroll
  for (int k = 0; k < 32; k++) { const float d = x[k] - mean; var += d * d; }
  var *= (1.0f / 32.0f);
  const float inv = 1.0f / sqrtf(var + 1e-5f);
  float nx[32], hv[32];
#pragma unroll
  for (int k = 0; k < 32; k++) { nx[k] = (x[k] - mean) * inv; hv[k] = h[k * rows + r]; }
  // Readout layer norm over [x + h', x], with sums shifted by the mean of x.
  float sy = 0.0f, syy = 0.0f, swy = 0.0f;
#pragma unroll 4
  for (int k = 0; k < 32; k++) {
    float gr = c_bih[k] + c_bhh[k];
    float gz = c_bih[32 + k] + c_bhh[32 + k];
    float gin = c_bih[64 + k];
    float ghn = c_bhh[64 + k];
#pragma unroll
    for (int q = 0; q < 32; q++) {
      gr = fmaf(c_wih[k * 32 + q], nx[q], gr);
      gr = fmaf(c_whh[k * 32 + q], hv[q], gr);
      gz = fmaf(c_wih[(32 + k) * 32 + q], nx[q], gz);
      gz = fmaf(c_whh[(32 + k) * 32 + q], hv[q], gz);
      gin = fmaf(c_wih[(64 + k) * 32 + q], nx[q], gin);
      ghn = fmaf(c_whh[(64 + k) * 32 + q], hv[q], ghn);
    }
    const float rg = sigmoid_(gr);
    const float zg = sigmoid_(gz);
    const float cand = tanhf(gin + rg * ghn);
    const float hn = (1.0f - zg) * cand + zg * hv[k];
    h[k * rows + r] = hn;
    const float yc = x[k] + hn - mean;
    sy += yc;
    syy += yc * yc;
    swy = fmaf(c_wv[k], yc, swy);
  }
  float sx = 0.0f, sxx = 0.0f, swx = 0.0f;
#pragma unroll
  for (int k = 0; k < 32; k++) {
    const float xc = x[k] - mean;
    sx += xc;
    sxx += xc * xc;
    swx = fmaf(c_wv[32 + k], xc, swx);
  }
  const float m2 = (sy + sx) * (1.0f / 64.0f);
  const float var2 = (syy + sxx) * (1.0f / 64.0f) - m2 * m2;
  const float dot = swy + swx - m2 * c_misc[1];
  a[r] = dot / sqrtf(var2 + 1e-5f) + c_misc[0];
}

// Signed input of every free row from the CSR graph: out[(cell - inputs) * B + b] = sum_e w_e act[col_e * B + b].
__global__ void gather_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col, const float* __restrict__ w,
                              const float* __restrict__ act, float* __restrict__ out, int inputs, int free_cells, int batch) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= free_cells * batch) return;
  const int cell = inputs + r / batch;
  const int b = r - (r / batch) * batch;
  float total = 0.0f;
  const int end = row_ptr[cell + 1];
  for (int e = row_ptr[cell]; e < end; e++) total = fmaf(w[e], act[col[e] * batch + b], total);
  out[r] = total;
}

void set_constants(torch::Tensor keep, torch::Tensor fe, torch::Tensor fi, torch::Tensor de, torch::Tensor di,
                   torch::Tensor shift, torch::Tensor wf, torch::Tensor wih, torch::Tensor bih, torch::Tensor whh,
                   torch::Tensor bhh, torch::Tensor wv, torch::Tensor misc) {
  cudaMemcpyToSymbol(c_keep, keep.data_ptr<float>(), 64 * 4);
  cudaMemcpyToSymbol(c_fe, fe.data_ptr<float>(), 64 * 4);
  cudaMemcpyToSymbol(c_fi, fi.data_ptr<float>(), 64 * 4);
  cudaMemcpyToSymbol(c_de, de.data_ptr<float>(), 32 * 4);
  cudaMemcpyToSymbol(c_di, di.data_ptr<float>(), 32 * 4);
  cudaMemcpyToSymbol(c_shift, shift.data_ptr<float>(), 32 * 4);
  cudaMemcpyToSymbol(c_wf, wf.data_ptr<float>(), 32 * 64 * 4);
  cudaMemcpyToSymbol(c_wih, wih.data_ptr<float>(), 96 * 32 * 4);
  cudaMemcpyToSymbol(c_bih, bih.data_ptr<float>(), 96 * 4);
  cudaMemcpyToSymbol(c_whh, whh.data_ptr<float>(), 96 * 32 * 4);
  cudaMemcpyToSymbol(c_bhh, bhh.data_ptr<float>(), 96 * 4);
  cudaMemcpyToSymbol(c_wv, wv.data_ptr<float>(), 64 * 4);
  cudaMemcpyToSymbol(c_misc, misc.data_ptr<float>(), 2 * 4);
}

void neuron(torch::Tensor s, torch::Tensor h, torch::Tensor tr, torch::Tensor a, int64_t threads) {
  const int rows = s.numel();
  const int blocks = (rows + threads - 1) / threads;
  neuron_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      s.data_ptr<float>(), h.data_ptr<float>(), tr.data_ptr<float>(), a.data_ptr<float>(), rows);
}

void gather(torch::Tensor row_ptr, torch::Tensor col, torch::Tensor w, torch::Tensor act, torch::Tensor out,
            int64_t inputs, int64_t free_cells, int64_t batch) {
  const int rows = free_cells * batch;
  const int threads = 256;
  gather_kernel<<<(rows + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      row_ptr.data_ptr<int>(), col.data_ptr<int>(), w.data_ptr<float>(), act.data_ptr<float>(), out.data_ptr<float>(),
      inputs, free_cells, batch);
}
"""

CPP = """
void set_constants(torch::Tensor keep, torch::Tensor fe, torch::Tensor fi, torch::Tensor de, torch::Tensor di,
                   torch::Tensor shift, torch::Tensor wf, torch::Tensor wih, torch::Tensor bih, torch::Tensor whh,
                   torch::Tensor bhh, torch::Tensor wv, torch::Tensor misc);
void neuron(torch::Tensor s, torch::Tensor h, torch::Tensor tr, torch::Tensor a, int64_t threads);
void gather(torch::Tensor row_ptr, torch::Tensor col, torch::Tensor w, torch::Tensor act, torch::Tensor out,
            int64_t inputs, int64_t free_cells, int64_t batch);
"""

_MODULE = None


def module():
    global _MODULE
    if _MODULE is None:
        if "CUDA_HOME" not in os.environ and CUDA_HOME.exists():
            os.environ["CUDA_HOME"] = str(CUDA_HOME)
        import torch.utils.cpp_extension as extension

        extension.CUDA_HOME = os.environ.get("CUDA_HOME", extension.CUDA_HOME)
        load_inline = extension.load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
        _MODULE = load_inline(
            name="axosim_small_demo_kernel",
            cpp_sources=CPP,
            cuda_sources=SOURCE.replace("#include <torch/extension.h>", "#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>"),
            functions=["set_constants", "neuron", "gather"],
            extra_cuda_cflags=["-O3", "--fmad=true"],
            verbose=False,
        )
    return _MODULE
