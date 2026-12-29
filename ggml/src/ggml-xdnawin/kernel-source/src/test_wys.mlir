//===- test_wys.mlir -------------------------- AIE2 / XDNA1 (npu1) MLIR -*-===//
//
// Three shim DMAs with ids 0,1,2 and a core that acquires and releases all
// three fifos, so no shim DMA waits forever.  The core still only copies W
// into Y, so any remaining failure is not about the arithmetic.
//
//===----------------------------------------------------------------------===//

module @xdna_test_wys {
  aie.device(npu1_1col) {
    func.func private @copyw3(%w: memref<2048xi8>, %x: memref<4096xi8>,
                              %y: memref<2048xi32>)
      attributes {link_with = "test_wys.o"}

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
      func.call @copyw3(%w, %x, %y)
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
        {id = 1 : i64, metadata = @inX} : memref<1024xi32>
      aiex.npu.dma_memcpy_nd(
        %y_ddr[0, 0, 0, 0][16, 4, 4, 8][128, 8, 32, 1])
        {id = 2 : i64, metadata = @outY} : memref<2048xi32>
    }
  }
}
