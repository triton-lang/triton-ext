// Emitter.h - the entry point: assembles core/, plan/, emit/ and msl/.
#ifndef AGPU_EMITTER_H
#define AGPU_EMITTER_H

#include "agpu/core/Gates.h"
#include "agpu/emit/EmitDot.h"
#include "agpu/emit/PrintModule.h"

#include <ostream>
#include <string>
#include <vector>

namespace agpu {

// A whole translation unit under construction.
class Emitter {
public:
  explicit Emitter(Bytes budget = Bytes(kTGResidentBudgetBytes))
      : budget_(budget) {}

  HelperSet helpers;

  // Every print site, in walk order. A caller that re-walks a body must clear
  // this first or sites get double-numbered.
  PrintPlan prints;

  // Every assert site, on the same terms as `prints`.
  AssertPlan asserts;

  DeclineLog declines;

  // Where the next decline happened, if the caller knows.
  DeclineSite site;

  // Diagnostics only: no gate changes emitted code or the cache key.
  GateSet gates;

  // Target Apple GPU family occupancy profile (M1/M2 vs M3/M4+ Dynamic
  // Caching).
  cost::DeviceProfile deviceProfile = cost::DeviceProfile::apple7();

  msl::Context &context() { return ctx_; }

  // The part of the live bytes that dot operands kept across a loop take.
  Bytes residentLive;

  // Lets a caller ask what a shape will cost before emitting it. Residents are
  // left out of the live bytes: they were chosen to fit around these plans, so
  // a dot must plan the same before and after they are added.
  Plan planFor(const DotFacts &f) const {
    const Bytes live = pool.plan().live - residentLive;
    const Bytes avail = budget_ > live ? budget_ - live : Bytes(0);
    return planDot(f, avail, deviceProfile);
  }

  Decision dot(msl::Block &body, const Plan &p, const DotInputs &in) {
    const Decision d = emitDot(ctx_, body, p, in);
    declines.record(d, site);
    if (d.ok())
      pool.scratch("dot", p.pool.cNeed);
    return d;
  }

  Decision dot(msl::Block &body, const DotFacts &f, const DotInputs &in) {
    return dot(body, planFor(f), in);
  }

  // f64 becomes float: Metal has no double. The kernel still runs, so the
  // loss is recorded.
  void noteIfNarrowed(ElemType e) {
    if (narrowsSilently(e))
      declines.note(
          Decision::declined("type", "f64 has no Metal type; computing in f32"),
          site);
  }

  // What the walk has asked the threadgroup pool for.
  PoolRequests pool;

  // ── the units ──────────────────────────────────────────────────────────

  void addKernel(KernelFacts f, BodyFn build, KernelNames names = {}) {
    KernelUnit k;
    k.facts = std::move(f);
    k.buildBody = std::move(build);
    k.names = std::move(names);
    kernels_.push_back(std::move(k));
  }

  void addDeviceFn(DeviceFnFacts f, std::vector<msl::Str> paramNames,
                   msl::Block body) {
    DeviceFnUnit u;
    u.facts = std::move(f);
    u.paramNames = std::move(paramNames);
    u.body = std::move(body);
    deviceFns_.push_back(std::move(u));
  }

  // In the order MSL requires: includes, helpers, return structs, prototypes,
  // device bodies, kernels. Refuses the module if the pool is over budget.
  ModuleResult print(std::ostream &os,
                     std::optional<bool> fpContract = std::nullopt) {
    ModuleFacts m;
    m.deviceFns = std::move(deviceFns_);
    m.kernels = std::move(kernels_);
    m.functionPools = {pool.plan()};
    return emitModule(ctx_, m, helpers, prints, asserts, os, {}, fpContract);
  }

private:
  msl::Context ctx_;
  Bytes budget_;
  std::vector<DeviceFnUnit> deviceFns_;
  std::vector<KernelUnit> kernels_;
};

} // namespace agpu

#endif // AGPU_EMITTER_H
