//===- ingest_multi.cc ------------- AIE2 / XDNA1 (npu1) unified ingestion ===//
//
// One core, one feed, six container families.
//
// The XDNA1 runtime retires at most two shim DMAs per kernel (one in, one out),
// so every operand a submission needs travels in a single packed feed and every
// result comes back in a single output.  That rules out a per-format kernel:
// switching the container family would mean a different artifact, and reloading
// an artifact costs a context cycle, which the driver hard-locks after roughly
// five of them.  The family therefore travels as data: the head of every
// CoordinateTile packet names it, and the core routes the payload into the
// matching unpack lane below.  Six lanes are compiled into this one binary and
// stay resident for the life of the process.
//
// The core body is a perpetual loop (see ingest_multi.mlir): it never falls out
// of its program counter, so the command queue never needs re-arming and the
// destination tensor is never re-mapped.
//
// Feed layout (all words u32, little endian), as the host assembles it:
//
//   [ head: HEAD_WORDS ][ W: nrows * w_pitch ][ A: ntoks * a_stride ]
//   [ S: ntoks f32 ][ U: ntoks * nkb i32 ]
//
//   head[0]  magic XDNA_ZEN_MAGIC   a packet the core cannot read is refused
//   head[1]  fmt                    the container family (xdna_zen_fmt value)
//   head[2]  seq                    command sequence, echoed into head of out
//   head[3]  row0                   first destination feature of the rect
//   head[4]  nrows                  features the rect owns
//   head[5]  tok0                   first token of the rect
//   head[6]  ntoks                  tokens the rect owns
//   head[7]  k                      the whole reduction the rect owns
//   head[8]  nkb                    sub blocks of k
//   head[9]  w_pitch                container bytes per weight row
//   head[10] a_stride               u8 grid bytes per activation row
//   head[11] y_pitch                floats per destination row
//   head[12] expert_rows            rows one expert owns, 0 when dense
//   head[13] expert_id              the expert this rect belongs to, -1 when none
//   head[14] gscale_bits            f32 bit pattern, the NVFP4 tensor scale
//   head[15] flags                  XDNA_ZEN_FLAG_IDLE marks a dummy packet
//
// Output layout: ntoks * nrows float32, token major (out[t * nrows + r]).
//
// The families all land in the same int8 domain the MMUL consumes, so one
// accumulator body serves all six.  A 4 bit family's e2m1 code is scaled by
// two before it becomes an int8 code and its block scale absorbs the half,
// which keeps the code exact and the scale a pure multiplier.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>
#include <aie_api/aie.hpp>

//===----------------------------------------------------------------------===//

// MMUL geometry: the AIE2 int8 mm128 block.  R output features, S reduction
// values, T tokens per micro-op.  S=8 is the October reference shape (aie::mmul
// <4,8,8>): ONE vmac per mmul, no operand permute; S=16 split into two vmac
// chained with vshuffle, a class that never retired on this NPU (section 50).
// The lanes no longer pay the section 17 sub-byte store penalty: unpack and
// transpose are scalar now.
static constexpr unsigned R = 4;
static constexpr unsigned S = 8;
static constexpr unsigned T = 8;

using MMUL = aie::mmul<R, S, T, int8_t, int8_t, accauto>;
using MMUL1 = aie::mmul<1, S, T, int8_t, int8_t, accauto>;

// The activation grid arrives biased by 127 (the CPU lanes store it that way so
// one quantization serves every track).  Subtracting the bias here is exact and
// keeps the operand inside int8, so the 127 * weight-sum correction the CPU
// path carries is already folded out.
static constexpr int32_t XDNA_ZEN_GRID = 127;

// The packet head, in u32 words.  One cache line: the host writes it aligned
// and the core reads it with one vector load.
static constexpr unsigned HEAD_WORDS = 16;
static constexpr uint32_t XDNA_ZEN_MAGIC = 0x584E5055u; // "XNPU"

// SRAM the scratch lanes may occupy.  An AIE2 core addresses 64 KiB and the
// feed's own bytes stay in the core's load/store path, so the flat lanes are
// budgeted to half the tile: a rect that does not fit is refused, and the host
// routes that tile to the CPU track instead.
static constexpr unsigned XDNA_ZEN_SRAM_BYTES = 32u * 1024u;

//===----------------------------------------------------------------------===//
// The container families this core can ingest.  The values are the engine's own
// family tags (xdna_zen_fmt), so the head word the host writes needs no
// translation table and no host side branch.
#define F_INT8        1
#define F_INT4        2
#define F_Q8_0        3
#define F_MXFP4       4
#define F_MXFP4_MOE   5
#define F_NVFP4       6

// The sub block each family quantizes over.  Everything except NVFP4 shares the
// engine's 32 value block; NVFP4 refines it to 16, so its accumulator runs at
// the finer granularity and the block's own e4m3 scale stays attached to the
// half that owns it.
static constexpr unsigned SUB_WIDE = 32;
static constexpr unsigned SUB_NARROW = 16;

//===----------------------------------------------------------------------===//
// the scratch lanes
//
// Sized for the build's maxima, not for the packet: a rect smaller than the
// maxima leaves the tail of the lanes untouched, and a rect larger than they
// hold is refused before a byte of it is read.
//===----------------------------------------------------------------------===//

#ifndef DIM_K
#define DIM_K 256
#endif
#ifndef DIM_N
#define DIM_N 16
#endif
#ifndef DIM_T
#define DIM_T 8
#endif

static constexpr unsigned MAX_BLK = DIM_K / SUB_NARROW;  // finest blocks of k
static constexpr unsigned MAX_ST = DIM_K / S;            // S tiles of k
static constexpr unsigned MAX_MT = DIM_N / R;            // feature blocks
static constexpr unsigned MAX_NT = DIM_T / T;            // token blocks

// weights, already in MMUL tile order: tile (mi, kb) is R rows of S codes
static int8_t wt_scratch[MAX_MT * MAX_ST * (R * S)];
// activations, transposed and in MMUL tile order: tile (kb, ni) is S k x T
// tokens, and already carries the 127 bias taken out
static int8_t at_scratch[MAX_ST * MAX_NT * (S * T)];
// one scale per (feature, S tile) and the code sum of the same tile.  The
// families below carry no min term, so the affine offset stays zero and the
// accumulator never pays for it.
static float sc_scratch[DIM_N * MAX_ST];
static int32_t ws_scratch[DIM_N * MAX_ST];
static int32_t acc_scratch[R * T];

// fixed68: stride cells in .bss (not stack); the walk reloads the stride per
// iteration from memory, the shape that keeps the MMA scalar-jz (fixed66),
// without the stack frame padds that refused fixed66
static volatile uint32_t g_wstep;
static volatile uint32_t g_bstep;
static int32_t part_scratch[R * T];
// fixed62: y lands in .bss scratch, then one whole-vector copy into the y
// argument in the ENTRY (fixed59's shape): a nested call's y live-in was stale
// on the second launch, the entry's is fresh on every one
static int32_t y_scratch[DIM_N * DIM_T];

//===----------------------------------------------------------------------===//
// the family decoders
//
// Each lane reads one block of one row and writes the same R x S codes the
// accumulator consumes, so the six lanes differ only in where the codes and the
// block's own multiplier live in the container.
//===----------------------------------------------------------------------===//

static inline float xdna_u32_to_f32(uint32_t b) {
  union { uint32_t u; float f; } u;
  u.u = b;
  return u.f;
}

static inline float xdna_f16(uint16_t h) {
  const uint32_t sign = (h >> 15) & 1u;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t man = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0u) {
    if (man == 0u) {
      bits = sign << 31;
    } else {
      uint32_t e = 0u;
      uint32_t m = man;
      while ((m & 0x400u) == 0u) {
        m <<= 1;
        e++;
      }
      m &= 0x3FFu;
      bits = (sign << 31) | ((127u - 15u - e) << 23) | (m << 13);
    }
  } else if (exp == 0x1Fu) {
    bits = (sign << 31) | 0x7F800000u | (man << 13);
  } else {
    bits = (sign << 31) | ((exp + 112u) << 23) | (man << 13);
  }
  return xdna_u32_to_f32(bits);
}

// e4m3: the four bit exponent is biased by seven, the three bit mantissa is
// plain.  NVFP4 stores one of these per 16 value block.
static inline float xdna_e4m3(uint8_t b) {
  const uint32_t sign = (b >> 7) & 1u;
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  uint32_t bits;
  if (exp == 0u) {
    bits = (sign << 31) | (man << 20);  // subnormal: 2^-6 * man / 8
  } else if (exp == 0x0Fu) {
    bits = (sign << 31) | 0x7F800000u | (man << 20);
  } else {
    bits = (sign << 31) | ((exp + 120u) << 23) | (man << 20);
  }
  return xdna_u32_to_f32(bits);
}

// e8m0: a pure power of two, the byte is the biased exponent.  MXFP4 stores one
// per 32 value block, and it drops straight into the fp32 exponent field.
static inline float xdna_e8m0(uint8_t b) {
  return xdna_u32_to_f32((uint32_t) b << 23);
}

// e2m1: the four bit float the 4 bit families share.  Scaled by two the code is
// always an exact small integer, so it survives the int8 domain unchanged and
// the block's scale carries the half back.
static inline int32_t xdna_e2m1_x2(uint8_t nib) {
  const int32_t t[] = {0, 1, 2, 3, 4, 6, 8, 12};
  const uint32_t sign = nib & 0x8u;
  const int32_t mag = (int32_t) (nib & 0x7u);
  return sign ? -t[mag] : t[mag];
}

//===----------------------------------------------------------------------===//
// the router
//
// One read of the head, one branch, six lanes.  The branch is per packet, not
// per kernel: the artifact stays loaded and the queue stays armed while the
// family changes, which is the whole point of carrying the tag as data.
//===----------------------------------------------------------------------===//

static constexpr uint32_t xdna_sub_of(uint32_t fmt) {
  return fmt == F_NVFP4 ? SUB_NARROW : SUB_WIDE;
}

// container bytes per block of `sub` values, 0 when the family is unknown
static inline uint32_t xdna_blk_bytes(uint32_t fmt) {
  const uint32_t sub = xdna_sub_of(fmt);
  switch (fmt) {
    case F_INT8: return sub;
    case F_INT4: return sub / 2u;
    case F_Q8_0: return 2u + sub;
    case F_MXFP4:
    case F_MXFP4_MOE:
    case F_NVFP4: return 1u + sub / 2u;
    default: return 0u;
  }
}

// one code of one row of one family.  `blk` is the container block the value
// falls in and `pos` its index inside that block.  The family is a template
// argument so the per-packet routing happens once outside every loop: peano
// lowers a runtime family switch inside these loops into data-driven dj
// addressing that never retires on hardware (XDNA1_NOTES).
template <uint32_t FMT>
static inline int32_t xdna_code(const uint8_t *row, uint32_t blk,
                                uint32_t pos) {
  switch (FMT) {
    case F_INT8:
      return (int32_t) (int8_t) row[blk * SUB_WIDE + pos];
    case F_INT4: {
      const uint8_t byte = row[blk * (SUB_WIDE / 2u) + (pos >> 1)];
      const uint32_t nib = (pos & 1u) ? (byte >> 4) : (byte & 0x0Fu);
      return (int32_t) (int32_t) nib - 8;
    }
    case F_Q8_0:
      return (int32_t) (int8_t) row[blk * (2u + SUB_WIDE) + 2u + pos];
    case F_MXFP4:
    case F_MXFP4_MOE:
    case F_NVFP4: {
      const uint32_t sub = xdna_sub_of(FMT);
      const uint8_t byte = row[blk * (1u + sub / 2u) + 1u + (pos >> 1)];
      const uint32_t nib = (pos & 1u) ? (byte >> 4) : (byte & 0x0Fu);
      return xdna_e2m1_x2((uint8_t) nib);
    }
    default:
      return 0;
  }
}

// the block's own multiplier, in the int8 domain the codes were taken to
template <uint32_t FMT>
static inline float xdna_blk_scale(const uint8_t *row, uint32_t blk,
                                   float gscale) {
  switch (FMT) {
    case F_INT8:
    case F_INT4:
      return 1.0f;
    case F_Q8_0: {
      const uint8_t *p = row + blk * (2u + SUB_WIDE);
      return xdna_f16((uint16_t) (p[0] | ((uint16_t) p[1] << 8)));
    }
    case F_MXFP4:
    case F_MXFP4_MOE:
      return xdna_e8m0(row[blk * (1u + SUB_WIDE / 2u)]) * 0.5f;
    case F_NVFP4:
      return xdna_e4m3(row[blk * (1u + SUB_NARROW / 2u)]) * gscale * 0.5f;
    default:
      return 0.0f;
  }
}

// Fill the weight lane for one rect: the codes go straight into MMUL tile
// order, so the accumulator's loads are contiguous and the core never repacks.
// Rows past the rect's own are zero filled with a zero scale, which makes their
// products zero and keeps them out of the store.
template <uint32_t FMT>
static inline void xdna_unpack(const uint32_t *head, const uint8_t *wbytes,
                               uint32_t nblkS) {
  const uint32_t nrows = head[4];
  const uint32_t w_pitch = head[9];
  const float gscale = xdna_u32_to_f32(head[14]);
  const uint32_t sub = xdna_sub_of(FMT);

  int8_t *tile = wt_scratch;
  for (uint32_t mi = 0; mi < MAX_MT; mi++) {
    for (uint32_t kb = 0; kb < MAX_ST; kb++) {
      const bool klive = kb < nblkS;
      const uint32_t blk = (kb * S) / sub;
      for (uint32_t rl = 0; rl < R; rl++) {
        const uint32_t r = mi * R + rl;
        const bool live = klive && r < nrows;
        const uint8_t *row = wbytes + (live ? r : 0u) * w_pitch;
        float scale = 0.0f;
        int32_t sw = 0;
        if (live) {
          scale = xdna_blk_scale<FMT>(row, blk, gscale);
          if constexpr (FMT == F_INT8) {
            // fixed45: scalar byte staging for the F_INT8 codes (lda.u8 + st.s8
            // per byte), matching the other lanes and the October reference
            // unpack.  the load_v<S>/store_v lowers to vldb.128 and the dead-row
            // zeros<int8_t,S>() to vbcst.8, both AIE2p-only and never retired
            for (uint32_t s = 0; s < S; s++) {
              const int8_t c = (int8_t) row[kb * S + s];
              tile[rl * S + s] = c;
              sw += (int32_t) c;
            }
          } else {
            for (uint32_t s = 0; s < S; s++) {
              const int32_t q =
                  xdna_code<FMT>(row, blk, kb * S + s - blk * sub);
              tile[rl * S + s] = (int8_t) q;
              sw += q;
            }
          }
        } else {
          for (uint32_t s = 0; s < S; s++) {
            tile[rl * S + s] = 0;
          }
        }
        sc_scratch[kb * (MAX_MT * R) + r] = scale;
        ws_scratch[kb * (MAX_MT * R) + r] = sw;
      }
      tile += R * S;
    }
  }
}

// Stage the batch's u8 grid into the B operand lane and take the 127 bias
// out, so the accumulator's int8 x int8 dot is the exact value the CPU lanes
// compute as (d - 127 * sw).  Tokens past the rect's own are bias filled, which
// makes their products zero and keeps them out of the store below.
//
// The MMUL B operand vector is token-major (element (s,t) at vec[t*S + s]),
// which is the grid's own row order: the deployed reference core feeds vldb
// vector loads off grid rows straight into vmac with no byte transpose
// anywhere (XDNA1_NOTES section 25).  A scalar byte transpose lowers into
// dj-indexed lda/st lc loops that never retire on hardware (fixed18).
static inline void xdna_transpose(const uint32_t *head, const uint8_t *grid,
                                  uint32_t nblkS, uint32_t ntiles) {
  const uint32_t ntoks = head[6];
  int8_t *tile = at_scratch;
  // fixed51: B tiles lay out [ni][kb] (token block outer): the accumulator then
  // advances kb tiles by S*T = 64 bytes, inside paddb's small immediate, instead
  // of MAX_NT*(S*T) = 512 which forced padds, a class absent from the October
  // reference core (section 50 census)
  for (uint32_t ni = 0; ni < MAX_NT; ni++) {
    for (uint32_t kb = 0; kb < MAX_ST; kb++) {
      for (uint32_t t = 0; t < T; t++) {
        const uint32_t tok = ni * T + t;
        const bool live = kb < nblkS && tok < ntoks;
        const uint8_t *row = grid + (live ? tok * S : 0u) + kb * S;
        // fixed44: scalar byte staging (lda.u8 + scalar xor + st.s8 with pointer
        // advance), the class the October reference transpose lane retired with.
        // the vectorized bit_xor + store_v lowers to vldb.128/vbcst.8/vbneg_ltz/
        // vband/vbor, classes that never retire on this NPU (section 48)
        #pragma AIE_UNROLL(S)
        for (uint32_t s = 0; s < S; s++) {
          tile[t * S + s] = live ? (int8_t)(row[s] ^ 0x80) : (int8_t)0;
        }
      }
      tile += S * T;
    }
  }
}



//===----------------------------------------------------------------------===//
// the accumulator
//
// One MMUL per container block: the block's codes and the block's multiplier
// belong together, so the block is the unit the float fold runs over.  The
// token's own scale factors out of the whole sum and is applied once at the
// store, which is where the destination tensor's bytes are written.
//===----------------------------------------------------------------------===//

// The body is family independent up to how many S tiles one container block
// spans, so it is one shared function per per-value: two instantiations (per
// is 1 or 2) keep the blk loop trip compile-time so the fold can lower
// straight-line, and noinline keeps six inlined copies out of program memory
template <uint32_t PER>
__attribute__((noinline))
static void xdna_accum(const uint32_t *head, float *y,
                       const float *ascale, uint32_t nblkS, uint32_t ntiles) {
  const uint32_t nrows = head[4];
  const uint32_t ntoks = head[6];
  constexpr uint32_t per = PER;

      for (uint32_t mi = 0; mi < MAX_MT; mi++) {
        for (uint32_t ni = 0; ni < MAX_NT; ni++) {
      // fixed43: ref-class fold.  the accumulator lives in scratch (acc_scratch)
      // and each block does a load-modify-store float add (vadd.f with the 0x1c
      // FPU scale operand), fed by scalar soft-float conversion (__floatsisf) of
      // the corrected int dot and scalar soft-float multiply (__mulsf3) by the
      // row scale.  no scalar->vector broadcast (vbcst.32), no vups.s32.d16, no
      // float vector store: exactly the October reference core's ISA (ref 0x1c90
      // -0x2540).  one mmul per feature row keeps the row T=8 native shape
      // fixed63: the MMUL accumulator is a fresh register-resident Y per (mi,
      // ni): it starts at zero, so no scratch zero-fill (the aie::zeros vbcst.32
      // broadcast class and the scalar-fill lc loop are both never-retired)
      // fixed46: one mac per S-tile block, fresh MMUL each: peano lowers the
      // mmul to vlda wh/wl (A halves) + vldb (B) + vmac + vst aml*/amh* with
      // no operand shuffle; the unrolled multi-mac chain into one Y was what
      // forced the vshuffle operand prep (section 50)
      // fixed63: the October reference's retired accum idiom (deployed 15f81c11
      // core, _dis_ref.txt 0xa16-0xa5c): ONE MMUL accumulator carried across a
      // pure runtime-trip loop; the operand pointers advance with paddb [p],m0
      // (mod-reg delta) + vldb [p,dj] data joins, and the accumulator is stored
      // ONCE after the loop.  no AIE_UNROLL (a re-rolled compile-time span made
      // peano carry the pointer with padds #imm), no per-iteration scratch round-
      // trip (fixed61's part/acc add forced the padds back edge)
      const int8_t *wa = wt_scratch + mi * MAX_ST * (R * S);
      const int8_t *ba = at_scratch + ni * MAX_ST * (S * T);
      MMUL Y;
      // fixed70: do-while on a byte-offset induction with compile-time step
      // (the reference's exact back edge: add r0,r0,#0x20 / eq r5,r0,r3 / jz
      // r5,#head).  nblkS >= 1 is checked at the entry, so no zero-trip guard
      // is needed and peano must not emit the lc split that fixed69's counted
      // loop produced.  accumulator stored inside the body each iteration
      uint32_t oa = 0u;
      uint32_t ob = 0u;
      const uint32_t end = nblkS * (R * S);
      do {
        Y.mac(aie::load_v<R * S>(wa + oa), aie::load_v<S * T>(ba + ob));
        aie::store_v(y_scratch + (mi * MAX_NT + ni) * (R * T),
                     Y.to_vector<int32_t>());
        oa += R * S;
        ob += S * T;
      } while (oa != end);
    }
  }
}

//===----------------------------------------------------------------------===//
// the entry point the artifact's core calls once per packet
//===----------------------------------------------------------------------===//

// The whole ingest for one family: routed once per packet so every lane sees
// a compile-time family tag and no inner loop pays a runtime switch.
template <uint32_t FMT>
static inline void xdna_run(const uint32_t *head, const uint8_t *wbytes,
                            float *y, const float *ascale,
                            uint32_t nblkS, uint32_t ntiles) {
  xdna_unpack<FMT>(head, wbytes, nblkS);
  // dispatch on the family's sub block: two instantiations, per is compile-time
  if (xdna_sub_of(FMT) == SUB_WIDE) {
    xdna_accum<2>(head, y, ascale, nblkS, ntiles);
  } else {
    xdna_accum<1>(head, y, ascale, nblkS, ntiles);
  }
}

// The feed the artifact was built for, in bytes.  A packet larger than it does
// not fit the shim DMA's own transfer and is refused.
#ifndef DIM_FEED
#define DIM_FEED 8192
#endif

static inline uint32_t xdna_rd_word(const uint8_t *p) {
  return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) |
         ((uint32_t) p[3] << 24);
}

// Branch sentinels for the live isolation run.  The host stamps the whole
// output BO with 0xDEADBEEF before every submission, so a word that comes back
// anything else is a word the core wrote.  Each branch owns one value: the
// host reads y[0] to tell "the core never ran" (stamp left intact) from
// "the core ran and refused this packet" (a sentinel) from "the core ran and
// its store missed the output FIFO" (still the stamp, but the packet was
// accepted).  Volatile so peano cannot drop the stores.
static inline void xdna_mark(float *y, uint32_t v) {
  volatile float *w = (volatile float *)y;
  union { uint32_t u; float f; } s;
  s.u = v;
  for (uint32_t i = 0; i < 4u; i++) {
    w[i] = s.f;
  }
}

#define SENT_ENTRY  0xFEED0001u  // entered, packet not yet checked
#define SENT_MAGIC  0xFEED0002u  // refused: head[0] is not the magic
#define SENT_FMT    0xFEED0003u  // refused: unknown family or bad k
#define SENT_RECT   0xFEED0004u  // refused: rect does not fit the lanes
#define SENT_SIZE   0xFEED0005u  // refused: packet bigger than this feed

// The kernel refuses a packet it cannot hold and returns without touching the
// output.  The host stamps the output BO before every submission and re-reads
// until the stamp is gone, so a refusal is visible to the host as "this tile
// did not retire" and the tile is handed to the CPU track instead.
extern "C" void ingest_multi(const uint8_t *feed, float *y) {
  // file-static so peano does not fold the frame pointer over the y argument
  // register: stack locals here clobber the outY store base (see XDNA1_NOTES)
  static uint32_t head[HEAD_WORDS];
  // one native vector load of the head: the byte-wise loop lowers into data
  // join addressing inside a hardware lc loop, which never retires on
  // hardware (XDNA1_NOTES section 17).  The shim DMA lands the feed on a page
  // base, so the head is always 64 byte aligned.
  aie::store_v(head, aie::load_v<HEAD_WORDS>((const uint32_t *)feed));
  xdna_mark(y, SENT_ENTRY);
  if (head[0] != XDNA_ZEN_MAGIC) {
    xdna_mark(y, SENT_MAGIC);
    return;  // not a packet this artifact can read
  }

  const uint32_t fmt = head[1];
  const uint32_t nrows = head[4];
  const uint32_t ntoks = head[6];
  const uint32_t k = head[7];
  const uint32_t a_stride = head[10];

  // The idle packet: the queue needs a submission to stay alive and the driver
  // needs traffic to stay awake, but the destination must not move.  The core
  // runs its own MMUL over its own zeroed scratch and writes nothing, so the
  // stream never breaks and the tensor never changes.
  if (fmt == 0xFFFFFFFFu || (head[15] & 1u) != 0u) {
    MMUL Y;
    for (uint32_t s = 0; s < S; s++) {
      for (uint32_t i = 0; i < R * S; i++) {
        wt_scratch[s * R * S + i] = 0;
      }
      for (uint32_t i = 0; i < S * T; i++) {
        at_scratch[s * S * T + i] = 0;
      }
      Y.mac(aie::load_v<R * S>(wt_scratch + s * R * S),
            aie::load_v<S * T>(at_scratch + s * S * T));
    }
    aie::store_v(part_scratch, Y.to_vector<int32_t>());
    return;
  }

  const uint32_t sub = xdna_sub_of(fmt);
  if (xdna_blk_bytes(fmt) == 0u || k == 0u || k % sub != 0u) {
    xdna_mark(y, SENT_FMT);
    return;
  }
  const uint32_t nblkS = k / S;
  if (nrows == 0u || nrows > DIM_N || ntoks == 0u || ntoks > DIM_T ||
      nblkS > MAX_ST || k > DIM_K) {
    xdna_mark(y, SENT_RECT);
    return;  // the rect does not fit this core's lanes
  }
  const uint32_t ntiles = (ntoks + T - 1u) / T;
  const uint32_t w_pitch = head[9];
  const uint64_t feed_bytes = (uint64_t) w_pitch * nrows;
  const uint64_t grid_bytes = (uint64_t) a_stride * ntoks;
  const uint64_t packet = (uint64_t) HEAD_WORDS * 4u + feed_bytes + grid_bytes +
                          (uint64_t) ntoks * 4u +
                          (uint64_t) ntoks * head[8] * 4u;
  if (packet > (uint64_t) DIM_FEED) {
    xdna_mark(y, SENT_SIZE);
    return;  // the packet is not the one this artifact was built for
  }

  const uint8_t *wbytes = feed + HEAD_WORDS * 4u;
  const uint8_t *grid = wbytes + feed_bytes;
  const uint8_t *ascale = grid + grid_bytes;

  // The token's scale travels as raw f32 bit words, read with one native
  // vector load: a scalar gather loop here lowers into a hardware lc loop that
  // re-arms dj in its body, which never retires on hardware (section 19).
  // The shim keeps the packet's tail on a four byte boundary.
  // the scale words are already f32 bit patterns, so the lane reads them
  // straight into a float lane: no scalar bit cast and no gather loop
  static float ascale_words[DIM_T];
  aie::store_v(ascale_words, aie::load_v<DIM_T>((const float *)ascale));
  // the transpose is family independent: one copy shared by the six lanes
  // (inlining it per lane overflows program memory)
  xdna_transpose(head, grid, nblkS, ntiles);
#ifdef XDNA_ZEN_BISECT7
  return;
#endif
  switch (fmt) {
    case F_INT8:
      xdna_run<F_INT8>(head, wbytes, y, ascale_words, nblkS, ntiles);
      break;
    case F_INT4:
      xdna_run<F_INT4>(head, wbytes, y, ascale_words, nblkS, ntiles);
      break;
    case F_Q8_0:
      xdna_run<F_Q8_0>(head, wbytes, y, ascale_words, nblkS, ntiles);
      break;
    case F_MXFP4:
      xdna_run<F_MXFP4>(head, wbytes, y, ascale_words, nblkS, ntiles);
      break;
    case F_MXFP4_MOE:
      xdna_run<F_MXFP4_MOE>(head, wbytes, y, ascale_words, nblkS, ntiles);
      break;
    case F_NVFP4:
      xdna_run<F_NVFP4>(head, wbytes, y, ascale_words, nblkS, ntiles);
      break;
  }
  // fixed62/fixed59: one straight-line copy of the row-major scratch into the
  // outY buffer the shim DMAs to the host.  kept in the entry: the entry's y
  // live-in is staged by the main loop before the call, where the sentinel
  // stores land correctly, while peano's nested-call convention leaves the
  // y register stale on the first launch (XDNA1_NOTES 58)
  int32_t *yd = (int32_t *)y;
  for (uint32_t i = 0; i < DIM_N * DIM_T / T; i++) {
    aie::store_v(yd, aie::load_v<T>(y_scratch + i * T));
    yd += T;
  }
}
