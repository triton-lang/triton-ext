// expand_dims, broadcast and convert_layout when no data moves: the result
// binds to the source's registers.
#include "AgpuEmitter.h"

namespace mlir::triton::applegpu::bridge {

agpu::Decision AgpuEmitter::emitRebindOp(const agpu::OpView &o) {
  const agpu::ValueId src = o.operands[0], res = o.results[0];
  const auto srcTy = cast<RankedTensorType>(mlirValueOf(src).getType());
  const auto resTy = cast<RankedTensorType>(mlirValueOf(res).getType());

  const std::optional<SmallVector<int>> fromReg =
      registersThroughRebind(srcTy, resTy, (int)o.intAt(0, -1));
  if (!fromReg)
    return declined(o.name, "layout change is more than a register rename");

  const Ready ready = readyForCounted(o, 0, 1, registersHeldBy(src),
                                      "a source register was never bound");
  if (!ready.ok())
    return ready.why;

  agpu::ValueNames names;
  for (auto [r, from] : llvm::enumerate(*fromReg)) {
    names.push_back(ready[0].at(from));
    inheritOffset(src, from, res, (int64_t)r);
  }
  body_.sym.bindRegs(res, std::move(names));
  inheritBasePointer(src, res);
  return agpu::Decision::emitted();
}

void AgpuEmitter::registerRebindHandler() {
  table_.add(
      "rebind",
      agpu::forOps({"tt.expand_dims", "tt.broadcast", "ttg.convert_layout"},
                   [this](const agpu::OpView &o) { return emitRebindOp(o); }));
}

} // namespace mlir::triton::applegpu::bridge
