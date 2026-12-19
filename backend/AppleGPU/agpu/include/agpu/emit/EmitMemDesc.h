// Declaring a memdesc's backing buffer.
#ifndef AGPU_EMIT_MEMDESC_H
#define AGPU_EMIT_MEMDESC_H

#include "agpu/core/MemDesc.h"
#include "agpu/msl/Context.h"

namespace agpu {

// The declaration a memdesc's buffer needs: `threadgroup T name[cosize]`.
inline msl::Stmt *memDescDecl(msl::Context &c, const MemDesc &m,
                              msl::Type elem) {
  return c.arrayDecl(elem.inAddrSpace(msl::AddrSpace::Threadgroup), m.buffer,
                     m.cosizeElems());
}

} // namespace agpu

#endif // AGPU_EMIT_MEMDESC_H
