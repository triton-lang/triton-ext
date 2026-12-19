// RUN: msl_driver.py %s | %filecheck %s

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "mps:apple_m", "ttg.threads-per-warp" = 32 : i32} {
  // 16 elements, 128 threads: only one thread in eight stores.
  //
  // CHECK-LABEL: kernel void triton_small_tile
  // CHECK:         bool [[MASK:c[0-9]+_0]] =
  // CHECK:         if ((lane & 16) == 0 && (warp & 3) == 0 && [[MASK]]) arg0[
  tt.func public @triton_small_tile(%o: !tt.ptr<i32>, %n: i32) {
    %a = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked>
    %s = tt.splat %n : i32 -> tensor<16xi32, #blocked>
    %m = arith.cmpi slt, %a, %s : tensor<16xi32, #blocked>
    %p = tt.splat %o : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>, #blocked>
    %q = tt.addptr %p, %a : tensor<16x!tt.ptr<i32>, #blocked>, tensor<16xi32, #blocked>
    tt.store %q, %a, %m : tensor<16x!tt.ptr<i32>, #blocked>
    tt.return
  }

  // CHECK-LABEL: kernel void triton_scalar
  // CHECK:         if (tid.x == 0) arg0[0] = arg1;
  tt.func public @triton_scalar(%o: !tt.ptr<i32>, %n: i32) {
    tt.store %o, %n : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: kernel void triton_wide_offset
  // CHECK:         long [[OFF:off[0-9_]+]] = arg2 + {{.*}};
  // CHECK:         = arg1[[[OFF]]];
  tt.func public @triton_wide_offset(%o: !tt.ptr<i32>, %x: !tt.ptr<i32>, %base: i64) {
    %a = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %b = tt.splat %base : i64 -> tensor<128xi64, #blocked>
    %p = tt.splat %x : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>, #blocked>
    %q = tt.addptr %p, %b : tensor<128x!tt.ptr<i32>, #blocked>, tensor<128xi64, #blocked>
    %r = tt.addptr %q, %a : tensor<128x!tt.ptr<i32>, #blocked>, tensor<128xi32, #blocked>
    %v = tt.load %r : tensor<128x!tt.ptr<i32>, #blocked>
    %s = tt.splat %o : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>, #blocked>
    %t = tt.addptr %s, %a : tensor<128x!tt.ptr<i32>, #blocked>, tensor<128xi32, #blocked>
    tt.store %t, %v : tensor<128x!tt.ptr<i32>, #blocked>
    tt.return
  }

  // The shift is unsigned but its result is declared int.
  //
  // CHECK-LABEL: kernel void triton_unsigned_result
  // CHECK:         {{ }}int [[S:e[0-9]+_0]] = {{.*}}(uint)arg1 >> (uint)arg2{{.*}};
  // CHECK:         bool {{c[0-9]+_0}} = [[S]] < arg2;
  tt.func public @triton_unsigned_result(%o: !tt.ptr<i1>, %x: i32, %y: i32) {
    %s = arith.shrui %x, %y : i32
    %c = arith.cmpi slt, %s, %y : i32
    tt.store %o, %c : !tt.ptr<i1>
    tt.return
  }
}
