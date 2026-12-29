//===- test_fill.mlir ------------------------- AIE2 / XDNA1 (npu1) MLIR -*-===//
//
// Same packed feed and same Y DMA config as gemm_packed, but the core writes
// its own index instead of computing anything: tests the transfer and the
// visibility of the stores, not the math.
//
//===----------------------------------------------------------------------===//

module @xdna_test_fill {
  aie.device(npu1_1col) {
    func.func private @fill_idx(%wx: memref<6144xi8>, %y: memref<2048xi32>)
      attributes {link_with = "test_fill.o"}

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
      func.call @fill_idx(%wx, %y)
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
        %y_ddr[0, 0, 0, 0][16, 4, 4, 8][128, 8, 32, 1])
        {id = 1 : i64, metadata = @outY} : memref<2048xi32>
    }
  }
}

//===----------------------------------------------------------------------===//
