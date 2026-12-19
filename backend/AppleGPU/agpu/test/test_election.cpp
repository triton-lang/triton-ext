// electionExpr picks the one thread that stores when several share an address.
#include "agpu/emit/EmitElection.h"
#include "harness.h"
#include "render.h"

using namespace agpu;

namespace {

std::string electionFor(const AddressSpread &s) {
  msl::Context c;
  msl::Expr *e = electionExpr(c, electFor(s), ThreadNames{});
  return e ? agpu_test::render(e) : "";
}

} // namespace

int main() {
  CASE("every thread stores when each has its own address");
  CHECK_EQ(electionFor({}), std::string());

  CASE("the thread whose free bits are zero stores");
  CHECK_EQ(electionFor({16, 0}), std::string("(lane & 16) == 0"));
  CHECK_EQ(electionFor({0, 3}), std::string("(warp & 3) == 0"));
  CHECK_EQ(electionFor({16, 3}),
           std::string("(lane & 16) == 0 && (warp & 3) == 0"));

  CASE("the first thread stores a scalar");
  CHECK_EQ(electionFor({0, 0, true}), std::string("tid.x == 0"));

  return agpu_test::report("election");
}
