// Declaring a memdesc's backing buffer.
#include "agpu/emit/EmitMemDesc.h"
#include "agpu/msl/Printer.h"
#include "harness.h"
#include "render.h"

using namespace agpu;
using agpu_test::render;

int main() {
  CASE("the buffer is sized from its own handle");
  {
    msl::Context c;
    const MemDesc m = allocMultiBuffered("pool", 3, {4, 6});
    const std::string s =
        render(memDescDecl(c, m, msl::Type::scalar(msl::Scalar::F32)));
    CHECK_HAS(s, "threadgroup");
    CHECK_HAS(s, "pool[72]");
    CHECK_EQ(m.cosizeElems(), 72);
  }

  CASE("the last addressable element is inside the declared buffer");
  {
    const MemDesc m = allocMultiBuffered("pool", 3, {4, 6});
    int64_t peak = 0;
    for (int64_t s = 0; s < 3; ++s)
      for (int64_t i = 0; i < 4; ++i)
        for (int64_t j = 0; j < 6; ++j) {
          const int64_t off = m.offsetOf({s, i, j});
          CHECK(off < m.cosizeElems());
          if (off > peak)
            peak = off;
        }
    CHECK_EQ(peak, m.cosizeElems() - 1);
  }

  return ::agpu_test::report("EmitMemDesc");
}
