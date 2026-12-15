#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Location.h"
#include "passes/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace {
constexpr llvm::StringLiteral kRegisterClass = "amdg.cd_regclass";
constexpr llvm::StringLiteral kMarker = "utlx.scaled_dot_register_class";

// Stock AccelerateAMDMatmul replaces tt.dot_scaled with either a native
// tt.dot_scaled or a decomposed tt.dot, copying the location but not this
// attribute. Use temporary location metadata to identify each replacement
// without matching nearby dots or reimplementing the stock rewrites.
class ScaledDotRegisterClassPass
    : public mlir::PassWrapper<ScaledDotRegisterClassPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ScaledDotRegisterClassPass)

  explicit ScaledDotRegisterClassPass(bool record) : record(record) {}

  llvm::StringRef getArgument() const override {
    return record ? "utlx-record-scaled-dot-register-class"
                  : "utlx-restore-scaled-dot-register-class";
  }

  void runOnOperation() override {
    using namespace mlir;
    if (record) {
      getOperation().walk([&](triton::DotScaledOp dot) {
        if (auto hint = dot->getAttrOfType<StringAttr>(kRegisterClass)) {
          auto key = StringAttr::get(&getContext(), kMarker);
          auto metadata = DictionaryAttr::get(&getContext(), {{key, hint}});
          dot->setLoc(FusedLoc::get(&getContext(), {dot.getLoc()}, metadata));
        }
      });
      return;
    }
    getOperation().walk([&](Operation *op) {
      auto loc = dyn_cast<FusedLoc>(op->getLoc());
      if (!loc)
        return;
      auto metadata = dyn_cast_or_null<DictionaryAttr>(loc.getMetadata());
      auto hint = metadata ? metadata.getAs<StringAttr>(kMarker) : StringAttr{};
      if (!hint)
        return;
      if (isa<triton::DotOp, triton::DotScaledOp>(op))
        op->setAttr(kRegisterClass, hint);
      // The rewrite also reuses the location on non-dot ops. Clear the
      // temporary metadata on all of them, preserving the source locations.
      op->setLoc(FusedLoc::get(&getContext(), loc.getLocations()));
    });
  }

private:
  bool record;
};
} // namespace

std::unique_ptr<mlir::Pass>
utlx::createScaledDotRegisterClassPass(bool record) {
  return std::make_unique<ScaledDotRegisterClassPass>(record);
}
