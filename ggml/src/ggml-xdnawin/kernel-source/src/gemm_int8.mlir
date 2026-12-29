//===- gemm_int8.mlir --------------------------- AIE2 / XDNA1 (npu1) MLIR -*-===//
//
// Single-core int8 GEMM design for XDNA1 NPUs.
//
//   Y(M,N) = X(M,K) @ W(N,K),  M=64 K=64 N=32, int8 in / int32 out.
//
// The runtime sequence order is the argument order the host binds: W, X, Y.
// An AIE2 core has two input DMA channels, so only W and X stream into it; the
// zero points never travel to the core, the host folds their correction into
// the int32 result while draining (see xdna_drain).
//
// W and X arrive already tiled for the MMUL 4x8x8 blocks the core consumes
// (R=4, S=8, T=8).  The DDR side is plain row-major ggml layout, so the host
// only quantizes, it never repacks.  Sizes and strides are in 32-bit words:
//
//   W: DDR [N=32][K=64] int8, row pitch 64 B (16 words); SRAM order (kt, ni)
//      sizes [8,4,8,2]  strides [2,128,16,1]
//   X: DDR [M=64][K=64] int8, row pitch 64 B (16 words); SRAM order (mi, kt)
//      sizes [16,8,4,2] strides [64,2,16,1]
//   Y: DDR [M=64][N=32] int32, row pitch 32 words; SRAM order (mi, ni)
//      sizes [16,4,4,8] strides [128,8,32,1]
//
//===----------------------------------------------------------------------===//

module @xdna_gemm_i8 {
  aie.device(npu1_1col) {
    func.func private @gemm_int8(
        %w: memref<2048xi8>, %x: memref<4096xi8>, %y: memref<2048xi32>)
      attributes {link_with = "gemm_int8.o"}

    %shim_dma = aie.tile(0, 0)
    %core_tile = aie.tile(0, 2)

    aie.objectfifo @inW(%shim_dma, {%core_tile}, 1 : i32)
      : !aie.objectfifo<memref<2048xi8>>
    aie.objectfifo @inX(%shim_dma, {%core_tile}, 1 : i32)
      : !aie.objectfifo<memref<4096xi8>>
    aie.objectfifo @outY(%core_tile, {%shim_dma}, 1 : i32)
      : !aie.objectfifo<memref<2048xi32>>

    %core = aie.core(%core_tile) {
      %sw = aie.objectfifo.acquire @inW(Consume, 1)
        : !aie.objectfifosubview<memref<2048xi8>>
      %w = aie.objectfifo.subview.access %sw[0]
        : !aie.objectfifosubview<memref<2048xi8>> -> memref<2048xi8>
      %sx = aie.objectfifo.acquire @inX(Consume, 1)
        : !aie.objectfifosubview<memref<4096xi8>>
      %x = aie.objectfifo.subview.access %sx[0]
        : !aie.objectfifosubview<memref<4096xi8>> -> memref<4096xi8>
      %sy = aie.objectfifo.acquire @outY(Produce, 1)
        : !aie.objectfifosubview<memref<2048xi32>>
      %y = aie.objectfifo.subview.access %sy[0]
        : !aie.objectfifosubview<memref<2048xi32>> -> memref<2048xi32>
      func.call @gemm_int8(%w, %x, %y)
        : (memref<2048xi8>, memref<4096xi8>, memref<2048xi32>) -> ()
      aie.objectfifo.release @inW(Consume, 1)
      aie.objectfifo.release @inX(Consume, 1)
      aie.objectfifo.release @outY(Produce, 1)
      aie.end
    }

    aie.runtime_sequence(%w_ddr : memref<512xi32>,
                         %x_ddr : memref<1024xi32>,
                         %y_ddr : memref<2048xi32>) {
      aiex.npu.dma_memcpy_nd(
        %w_ddr[0, 0, 0, 0][8, 4, 8, 2][2, 128, 16, 1])
        {id = 0 : i64, metadata = @inW} : memref<512xi32>
      aiex.npu.dma_memcpy_nd(
        %x_ddr[0, 0, 0, 0][16, 8, 4, 2][64, 2, 16, 1])
        {id = 0 : i64, metadata = @inX} : memref<1024xi32>
      aiex.npu.dma_memcpy_nd(
        %y_ddr[0, 0, 0, 0][16, 4, 4, 8][128, 8, 32, 1])
        {id = 0 : i64, metadata = @outY} : memref<2048xi32>
    }
  }
}

//===----------------------------------------------------------------------===//
