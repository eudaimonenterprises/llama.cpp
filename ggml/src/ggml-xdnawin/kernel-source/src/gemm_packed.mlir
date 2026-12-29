//===- gemm_packed.mlir -------- AIE2 / XDNA1 (npu1) single-feed GEMM design ==//
//
//   Y(M,N) = X(M,K) @ W(N,K),  M=64 K=64 N=32, int8 in / int32 out.
//
// One feed in, one feed out: an XDNA1 kernel may issue at most two shim DMA
// transfers, so W and X travel as one packed buffer the host has already tiled
// for the MMUL blocks.  Every step is a whole number of 32-bit words.
//
//   inWX: [W tiles (kt,ni) 2048 B][X tiles (mi,kt) 4096 B] = 1536 words
//   outY: (mi,ni) 32-word blocks -> DDR row-major [64][32] int32
//
//===----------------------------------------------------------------------===//

module @xdna_gemm_packed {
  aie.device(npu1_1col) {
    func.func private @gemm_int8_packed(
        %wx: memref<6144xi8>, %y: memref<2048xi32>)
      attributes {link_with = "gemm_int8.o"}

    %shim_dma = aie.tile(0, 0)
    %core_tile = aie.tile(0, 2)

    aie.objectfifo @inWX(%shim_dma, {%core_tile}, 1 : i32)
      : !aie.objectfifo<memref<6144xi8>>
    aie.objectfifo @outY(%core_tile, {%shim_dma}, 1 : i32)
      : !aie.objectfifo<memref<2048xi32>>

    %core = aie.core(%core_tile) {
      %sw = aie.objectfifo.acquire @inWX(Consume, 1)
        : !aie.objectfifosubview<memref<6144xi8>>
      %wx = aie.objectfifo.subview.access %sw[0]
        : !aie.objectfifosubview<memref<6144xi8>> -> memref<6144xi8>
      %sy = aie.objectfifo.acquire @outY(Produce, 1)
        : !aie.objectfifosubview<memref<2048xi32>>
      %y = aie.objectfifo.subview.access %sy[0]
        : !aie.objectfifosubview<memref<2048xi32>> -> memref<2048xi32>
      func.call @gemm_int8_packed(%wx, %y)
        : (memref<6144xi8>, memref<2048xi32>) -> ()
      aie.objectfifo.release @inWX(Consume, 1)
      aie.objectfifo.release @outY(Produce, 1)
      aie.end
    }

    aie.runtime_sequence(%wx_ddr : memref<1536xi32>,
                         %y_ddr : memref<2048xi32>) {
      aiex.npu.dma_memcpy_nd(
        %wx_ddr[0, 0, 0, 0][1, 1, 1, 1536][0, 0, 0, 1])
        {id = 0 : i64, metadata = @inWX} : memref<1536xi32>
      aiex.npu.dma_memcpy_nd(
        %y_ddr[0, 0, 0, 0][1, 1, 1, 2048][0, 0, 0, 1])
        {id = 1 : i64, metadata = @outY} : memref<2048xi32>
    }
  }
}

//===----------------------------------------------------------------------===//
