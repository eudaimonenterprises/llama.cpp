//===- ingest_multi.mlir ---- AIE2 / XDNA1 (npu1) unified ingestion, looping ==//
//
//   One artifact, six container families, one continuous queue.
//
// The design is the verified single-feed / single-output shape of gemm_packed,
// widened to the whole NPU1 array (aie.device(npu1) is the 4 column model) and
// with the core written as a perpetual loop.
//
// Two things make the loop the whole point of this artifact:
//
//   * the XDNA1 runtime retires at most two shim DMAs per kernel, so the head
//     word, the container, the activation grid and the per token scales all
//     travel in ONE feed and the result comes back in ONE output;
//   * a single-shot core falls out of its program counter when a submission
//     retires, which forces the host to tear the command down and re-arm it.
//     That teardown is a context cycle, and the driver hard-locks after
//     roughly five of them.  A looping core keeps the queue armed, so the
//     family can change between packets without touching the context.
//
//===----------------------------------------------------------------------===//

module @xdna_ingest_multi {
  aie.device(npu1) {
    func.func private @ingest_multi(
        %feed: memref<@FEED_BYTES@xi8>, %y: memref<@OUT_WORDS@xi32>)
      attributes {link_with = "ingest_multi.o"}

    %shim_dma = aie.tile(0, 0)
    %core_tile = aie.tile(0, 2)

    aie.objectfifo @inFeed(%shim_dma, {%core_tile}, 1 : i32)
      : !aie.objectfifo<memref<@FEED_BYTES@xi8>>
    aie.objectfifo @outY(%core_tile, {%shim_dma}, 1 : i32)
      : !aie.objectfifo<memref<@OUT_WORDS@xi32>>

    %core = aie.core(%core_tile) {
      %true = arith.constant true
      scf.while(%again = %true) : (i1) -> (i1) {
        scf.condition(%again) %again : i1
      } do {
      ^bb0(%again: i1):
        %sw = aie.objectfifo.acquire @inFeed(Consume, 1)
          : !aie.objectfifosubview<memref<@FEED_BYTES@xi8>>
        %feed = aie.objectfifo.subview.access %sw[0]
          : !aie.objectfifosubview<memref<@FEED_BYTES@xi8>> -> memref<@FEED_BYTES@xi8>
        %sy = aie.objectfifo.acquire @outY(Produce, 1)
          : !aie.objectfifosubview<memref<@OUT_WORDS@xi32>>
        %y = aie.objectfifo.subview.access %sy[0]
          : !aie.objectfifosubview<memref<@OUT_WORDS@xi32>> -> memref<@OUT_WORDS@xi32>
        func.call @ingest_multi(%feed, %y)
          : (memref<@FEED_BYTES@xi8>, memref<@OUT_WORDS@xi32>) -> ()
        aie.objectfifo.release @inFeed(Consume, 1)
        aie.objectfifo.release @outY(Produce, 1)
        scf.yield %again : i1
      }
      aie.end
    }

    aie.runtime_sequence(%feed_ddr : memref<@FEED_WORDS@xi32>,
                         %y_ddr : memref<@OUT_WORDS@xi32>) {
      aiex.npu.dma_memcpy_nd(
        %feed_ddr[0, 0, 0, 0][1, 1, 1, @FEED_WORDS@][0, 0, 0, 1])
        {id = 0 : i64, metadata = @inFeed} : memref<@FEED_WORDS@xi32>
      aiex.npu.dma_memcpy_nd(
        %y_ddr[0, 0, 0, 0][1, 1, 1, @OUT_WORDS@][0, 0, 0, 1])
        {id = 1 : i64, metadata = @outY} : memref<@OUT_WORDS@xi32>
    }
  }
}
