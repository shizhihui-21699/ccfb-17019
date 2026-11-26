#include "jit/compiler.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>

namespace jit {

namespace {

// ---------------------------------------------------------------------------
// Fixed physical allocation for the demo backend.
//
//   x19 = K64              (blinding key, 64-bit)
//   x20 = K16              (blinding key, W view, zero-extended)
//   x21..x26 = v0..v5      (virtual registers)
//   x27 = pool base        (constant pool, callee-saved so calls cannot clobber)
//   x9, x10 = scratch      (call target / tag)
//
// Everything from x19 up is callee-saved in the AAPCS64, so a call into the
// interpreter helper cannot destroy key material, the pool base, or any live
// virtual register.  That is what lets the emitter ignore call clobbering.
// ---------------------------------------------------------------------------
constexpr uint32_t kBaseVreg = 21;
constexpr uint32_t kMaxVregs = 6;
constexpr uint32_t kPoolBaseReg = 27;
constexpr uint32_t kScratch = 9;
constexpr uint32_t kTagReg = 10;

constexpr int32_t kFrameBytes = 96;
constexpr int32_t kSaveOff[6] = {0, 16, 32, 48, 64, 80};

inline uint32_t Phys(uint8_t vreg) {
  assert(vreg < kMaxVregs);
  return kBaseVreg + vreg;
}

struct BranchFixup {
  size_t insn_off;
  uint8_t target;
  bool is_cbz;
  uint32_t cbz_reg;
};

}  // namespace

Compiler::Compiler(CodeArena* arena, DataArena* data, HelperFn helper,
                   CompilerOptions opts)
    : arena_(arena), data_(data), helper_(helper), opts_(opts) {}

uint64_t Compiler::CallHelper(uint16_t index, uint64_t a, uint64_t b) const {
  (void)index;
  if (!helper_) return 0;
  return helper_(a, b);
}

std::unique_ptr<CompiledFunction> Compiler::Compile(const FunctionIR& ir) {
  Region* region = arena_->AcquireRegion();
  if (!region) return nullptr;

  auto fn = std::make_unique<CompiledFunction>();
  fn->region_ = region;
  HardeningReport rep;
  rep.wx_backend = arena_->backend();
  rep.wx_enforced = (JIT_HARDEN_WX_MODE != 0);

  // -------------------------------------------------------------------------
  // Per-function constant pool in non-executable memory.
  // -------------------------------------------------------------------------
  constexpr size_t kPoolEntries = 256;
  uint8_t* pool_base =
      (opts_.enable_pool && data_) ? static_cast<uint8_t*>(data_->Alloc(kPoolEntries * 8))
                                   : nullptr;
  uint32_t pool_used = 0;
  auto pool_put = [&](uint64_t v) -> int32_t {
    if (!pool_base || pool_used >= kPoolEntries) return -1;
    const size_t off = pool_used * 8;
    std::memcpy(pool_base + off, &v, 8);
    return static_cast<int32_t>(off);
  };

  // -------------------------------------------------------------------------
  // Keys and blinder for this compilation.
  // -------------------------------------------------------------------------
  BlindingRegs regs = opts_.blinding_regs;
  if (!opts_.enable_blinding) regs = BlindingRegs{-1, -1};
  ConstantBlinder blinder(
      opts_.enable_blinding ? ConstantBlinder::Keys::Generate()
                            : ConstantBlinder::Keys{},
      regs);
  if (opts_.enable_blinding) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%06llx",
                  static_cast<unsigned long long>(blinder.keys().k64 & 0xFFFFFF));
    rep.key_fingerprint = buf;
  }

  RandomSource& rng = RandomSource::ThreadLocal();
  if (opts_.enable_layout_randomisation) rng.reseed();
  LayoutPlan layout =
      opts_.enable_layout_randomisation ? LayoutPlan::Generate(rng) : LayoutPlan{};

  CodeBuffer buf;
  std::vector<BranchFixup> branches;
  std::vector<IcSiteLayout> ic_layouts;
  std::vector<std::pair<size_t, int32_t>> pool_loads;  // insn off, pool byte off

  uint8_t* wr = region->BeginWrite();

  // -------------------------------------------------------------------------
  // Randomised entry gap, filled with BRK.  Any control transfer that lands at
  // the region base instead of the true entry traps rather than sliding into
  // the function body.  This is the "random offset" requirement, and because
  // the gap is trap-filled the offset gap is not itself a useful gadget space.
  // -------------------------------------------------------------------------
  size_t gap_bytes = 0;
#if JIT_HARDEN_ASLR_MAX > 0
  if (opts_.enable_layout_randomisation) {
    gap_bytes = 4 * rng.below(JIT_HARDEN_ASLR_MAX / 4 + 1);
  }
#endif
  for (size_t i = 0; i < gap_bytes; i += 4)
    buf.emit32(A64_Brk(static_cast<uint16_t>(rng.next() & 0xFFFF)));
  const size_t entry_off = buf.size();
  rep.entry_offset = entry_off;

  // -------------------------------------------------------------------------
  // Prologue.  Key setup and pool base happen once, outside every loop.
  // -------------------------------------------------------------------------
  const size_t prologue_start = buf.size();
  buf.emit32(A64_AddSubImm(true, false, sp, sp, kFrameBytes, false));
  buf.emit32(A64_StpOff(x19, x20, sp, kSaveOff[0]));
  buf.emit32(A64_StpOff(x21, x22, sp, kSaveOff[1]));
  buf.emit32(A64_StpOff(x23, x24, sp, kSaveOff[2]));
  buf.emit32(A64_StpOff(x25, x26, sp, kSaveOff[3]));
  buf.emit32(A64_StpOff(kPoolBaseReg, x28, sp, kSaveOff[4]));
  buf.emit32(A64_StpOff(x29, x30, sp, kSaveOff[5]));

  if (opts_.enable_blinding) {
    // Key registers.  These bytes are compile-time secrets the attacker did not
    // choose; see docs/DESIGN.md §3 for the argument that this is sufficient
    // given a write-only primitive.
    blinder.emitKeySetupImmediate(buf);
  }
  if (pool_base) {
    // Compiler-chosen address, not attacker data.  Materialised with a plain
    // chain (4 instructions) because it is an absolute address the linker is not
    // involved in.
    ConstantBlinder::emitPlain(
        buf, kPoolBaseReg, reinterpret_cast<uint64_t>(pool_base));
  }
  for (uint8_t p = 0; p < ir.num_params && p < kMaxVregs; ++p)
    buf.emit32(A64_MovReg(Phys(p), p, true));

  for (uint32_t i = 0; i < layout.entry_pad_insns; ++i) {
    buf.emit32(RandomNopHint(rng));
    rep.layout_pad_insns++;
  }
  rep.prologue_insns = static_cast<uint32_t>((buf.size() - prologue_start) / 4);

  // -------------------------------------------------------------------------
  // Body.
  // -------------------------------------------------------------------------
  const size_t body_start = buf.size();
  std::vector<size_t> block_off(ir.blocks.size(), SIZE_MAX);
  // Constant-CSE state: which vreg currently holds which known constant.  Any
  // write to a vreg invalidates it.  This is a deliberately simple form of the
  // hoisting a real LICM pass would do, sufficient to keep a loop body that
  // re-states a literal from re-materialising (and re-blinding) it.
  struct KnownConst {
    bool valid = false;
    uint64_t value = 0;
  } known[kMaxVregs];
  // Record that `vreg` was overwritten (invalidates its constant knowledge) and
  // optionally that it now holds `value`.
  auto clobber = [&](uint8_t v) { known[v] = KnownConst{}; };
  auto define_const = [&](uint8_t v, uint64_t value) {
    known[v] = KnownConst{true, value};
  };

  for (size_t bi = 0; bi < ir.blocks.size(); ++bi) {
    if (bi != 0 && opts_.enable_layout_randomisation)
      rep.layout_pad_insns += EmitRandomFiller(buf, rng, layout.bb_pad_max_insns);
    if (bi != 0) {
      // A block boundary (label) means any predecessor could have run; forget
      // all constant knowledge.  A real LICM pass at the loop level is stronger,
      // but this is the sound subset.
      for (auto& k : known) k = KnownConst{};
    }
    block_off[bi] = buf.size();

    for (const Instr& in : ir.blocks[bi].body) {
      switch (in.op) {
        case OpCode::kConst: {
          const uint32_t rd = Phys(in.dst);
          // Constant CSE: if the destination already holds this exact value,
          // the materialisation (and any blinding) is redundant.
          if (opts_.enable_const_cse && known[in.dst].valid &&
              known[in.dst].value == in.imm) {
            rep.constants_cse_elided++;
            break;
          }
          // Pool-first path: a constant in a non-executable read-only page is
          // not spray material (its bytes are never decoded), so a plain LDR is
          // both safe and cheaper than a 64-bit MOVZ/MOVK chain.  No blinding
          // is needed; the pool word is the value itself.
          const auto pol = opts_.pool_policy;
          const bool want_pool =
              pol == CompilerOptions::PoolPolicy::kAlways ||
              (pol == CompilerOptions::PoolPolicy::kAuto &&
               ConstantBlinder::band(in.imm) >= 3);
          if (want_pool && pool_base) {
            const int32_t poff = pool_put(in.imm);
            if (poff >= 0) {
              pool_loads.emplace_back(buf.pc(), poff);
              buf.emit32(A64_LdrUoff(rd, kPoolBaseReg, 0, true));  // imm patched
              rep.constants_pooled++;
              if (opts_.enable_const_cse) define_const(in.dst, in.imm);
              break;
            }
            // Pool exhausted: fall through to the blinded immediate path.
          }
          ConstantBlinder::Plan p = blinder.plan(in.imm);
          switch (p.form) {
            case ConstantBlinder::Form::kKeyedXor:
              blinder.emit(buf, rd, in.imm, p);
              rep.constants_blinded++;
              rep.blinding_delta_insns += static_cast<uint32_t>(std::max(0, p.delta));
              break;
            case ConstantBlinder::Form::kPlain:
              ConstantBlinder::emitPlain(buf, rd, in.imm);
              rep.constants_plain++;
              break;
            case ConstantBlinder::Form::kPool: {
              // Remove the immediate from code: load the keyed pre-image from
              // the read-only pool and fold the key back in.  Pool word is v^K.
              const int32_t poff = pool_put(in.imm ^ blinder.keys().k64);
              if (poff < 0) {
                ConstantBlinder::emitPlain(buf, rd, in.imm);
                rep.constants_plain++;
                break;
              }
              pool_loads.emplace_back(buf.pc(), poff);
              buf.emit32(A64_LdrUoff(rd, kPoolBaseReg, 0, true));  // imm patched
              if (opts_.enable_blinding && regs.k64 >= 0)
                buf.emit32(A64_LogicalReg(2, rd, rd, static_cast<uint32_t>(regs.k64),
                                          0, 0, true));
              rep.constants_pooled++;
              break;
            }
          }
          if (opts_.enable_const_cse) define_const(in.dst, in.imm);
          break;
        }
        case OpCode::kAdd:
        case OpCode::kSub:
        case OpCode::kXor: {
          const uint32_t rd = Phys(in.dst), ra = Phys(in.a), rb = Phys(in.b);
          if (in.op == OpCode::kAdd)
            buf.emit32(A64_AddSubReg(false, rd, ra, rb, 0, 0, true));
          else if (in.op == OpCode::kSub)
            buf.emit32(A64_AddSubReg(true, rd, ra, rb, 0, 0, true));
          else
            buf.emit32(A64_LogicalReg(2, rd, ra, rb, 0, 0, true));
          clobber(in.dst);
          break;
        }
        case OpCode::kMul:
          buf.emit32(A64_Mul(Phys(in.dst), Phys(in.a), Phys(in.b), true));
          clobber(in.dst);
          break;

        case OpCode::kLoadField: {
          // dst = *(u64*)(a + imm).  `imm` is a structural field offset the
          // engine assigned, never attacker-chosen script data.
          const uint32_t rd = Phys(in.dst), ra = Phys(in.a);
          if (in.imm % 8 == 0 && in.imm / 8 < 4096) {
            buf.emit32(A64_LdrUoff(rd, ra, static_cast<uint32_t>(in.imm), true));
          } else {
            ConstantBlinder::emitPlain(buf, kScratch, in.imm);
            buf.emit32(A64_AddSubReg(false, kScratch, ra, kScratch, 0, 0, true));
            buf.emit32(A64_LdrUoff(rd, kScratch, 0, true));
          }
          clobber(in.dst);
          break;
        }

        case OpCode::kIcCheck: {
          const uint32_t obj = Phys(in.a);
          IcSiteLayout sl;
          sl.tag_reg = static_cast<uint8_t>(kTagReg);
          buf.emit32(A64_LdrUoff(kTagReg, obj, 0, /*is64=*/false));
          sl.cmp_off = buf.pc();
          buf.emit32(A64_CmpImm(kTagReg, 0, false, /*is64=*/false));
          sl.branch_off = buf.pc();
          // Unarmed state: always branch to the generic block.  The target block
          // may not be emitted yet, so record a fixup.
          branches.push_back({buf.pc(), in.target_block, false, 0});
          buf.emit32(A64_B(0));
          // Fall-through is the specialised path; the tag matched on entry.
          buf.emit32(A64_MovReg(Phys(in.dst), kTagReg, false));
          clobber(in.dst);
          rep.ic_sites++;
          ic_layouts.push_back(sl);
          break;
        }

        case OpCode::kBranchZero:
          branches.push_back({buf.pc(), in.target_block, true, Phys(in.a)});
          buf.emit32(A64_Cbz(Phys(in.a), 0, false));
          break;

        case OpCode::kJump:
          branches.push_back({buf.pc(), in.target_block, false, 0});
          buf.emit32(A64_B(0));
          break;

        case OpCode::kReturn:
          buf.emit32(A64_MovReg(x0, Phys(in.a), true));
          buf.emit32(A64_LdpOff(x29, x30, sp, kSaveOff[5]));
          buf.emit32(A64_LdpOff(kPoolBaseReg, x28, sp, kSaveOff[4]));
          buf.emit32(A64_LdpOff(x25, x26, sp, kSaveOff[3]));
          buf.emit32(A64_LdpOff(x23, x24, sp, kSaveOff[2]));
          buf.emit32(A64_LdpOff(x21, x22, sp, kSaveOff[1]));
          buf.emit32(A64_LdpOff(x19, x20, sp, kSaveOff[0]));
          buf.emit32(A64_AddSubImm(false, false, sp, sp, kFrameBytes, false));
          buf.emit32(A64_Ret(x30));
          break;

        case OpCode::kCallHelper: {
          // x0 = arg, x1 = helper index, then blr the pooled entry point.
          const int32_t poff = pool_put(reinterpret_cast<uint64_t>(helper_));
          buf.emit32(A64_MovReg(x0, Phys(in.a), true));
          buf.emit32(A64_Movz(x1, in.helper, 0));
          if (poff >= 0) {
            pool_loads.emplace_back(buf.pc(), poff);
            buf.emit32(A64_LdrUoff(kScratch, kPoolBaseReg, 0, true));
          } else {
            ConstantBlinder::emitPlain(buf, kScratch,
                                       reinterpret_cast<uint64_t>(helper_));
          }
          buf.emit32(A64_Blr(kScratch));
          buf.emit32(A64_MovReg(Phys(in.dst), x0, true));
          clobber(in.dst);
          break;
        }
      }
    }
  }
  buf.emit32(A64_Brk(0));  // unreachable: every path ends in Return/Jump
  rep.body_insns = static_cast<uint32_t>((buf.size() - body_start) / 4);
  rep.pool_entries = pool_used > 0 ? 0 : 0;
  rep.pool_entries = static_cast<uint32_t>(
      std::count_if(pool_loads.begin(), pool_loads.end(), [](auto&) { return true; }));

  // -------------------------------------------------------------------------
  // Resolve fixups.
  // -------------------------------------------------------------------------
  for (const BranchFixup& f : branches) {
    assert(f.target < block_off.size() && block_off[f.target] != SIZE_MAX);
    const int32_t delta =
        static_cast<int32_t>(block_off[f.target]) - static_cast<int32_t>(f.insn_off);
    buf.patch32(f.insn_off,
                f.is_cbz ? A64_Cbz(f.cbz_reg, delta, false) : A64_B(delta));
  }
  for (auto& [insn_off, poff] : pool_loads) {
    assert(poff % 8 == 0 && poff / 8 < 4096);
    const uint32_t rt = buf.word_at(insn_off) & 0x1F;
    buf.patch32(insn_off, A64_LdrUoff(rt, kPoolBaseReg,
                                      static_cast<uint32_t>(poff), true));
  }

  // -------------------------------------------------------------------------
  // Publish.
  // -------------------------------------------------------------------------
  const size_t total = buf.size();
  if (total > region->capacity()) {
    region->Publish(0);
    arena_->ReleaseRegion(region);
    return nullptr;
  }
  std::memcpy(wr, buf.bytes(), total);
  region->Publish(total);

  // ICs: generic offset = the target block's resolved offset.
  {
    size_t ic_index = 0;
    for (const BasicBlock& bb : ir.blocks) {
      for (const Instr& in : bb.body) {
        if (in.op != OpCode::kIcCheck) continue;
        IcSiteLayout sl = ic_layouts[ic_index++];
        sl.generic_off = block_off[in.target_block];
        fn->ics_.push_back(std::make_unique<InlineCache>(region, sl));
      }
    }
  }

  fn->code_base_ = region->rx();
  fn->entry_ptr_ = region->rx() + entry_off;
  fn->code_size_ = total;
  rep.ic_sites = static_cast<uint32_t>(fn->ics_.size());
  fn->report_ = rep;
  return fn;
}

std::unique_ptr<CompiledFunction> Compiler::Recompile(const FunctionIR& ir,
                                                      CompiledFunction* old) {
  if (old && old->region()) {
    Region* r = old->region();
    old->region_ = nullptr;
    arena_->ReleaseRegion(r);
  }
  return Compile(ir);
}

bool CompiledFunction::ArmIc(size_t site, uint32_t tag) {
  if (site >= ics_.size()) return false;
  return ics_[site]->Arm(tag);
}

void CompiledFunction::DeoptAll() {
  for (auto& ic : ics_)
    if (ic->state() == IcState::kMonomorphic) ic->Deopt();
  invalid_.store(true, std::memory_order_release);
}

uint64_t CompiledFunction::invoke(uint64_t a0, uint64_t a1, uint64_t a2,
                                  uint64_t a3) const {
  return entry()(a0, a1, a2, a3);
}

}  // namespace jit
