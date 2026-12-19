// A constant that differs between threads is read from a table.
//
// RUN: msl_driver.py %s | %filecheck %s

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "mps:apple_m", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: kernel void triton_varying_constant
  // CHECK:         constant int [[T:ktbl[0-9]+]][2] = {3, 5};
  // CHECK:         int [[I:coord[0-9]+]] = lane & 1;
  // CHECK:         int [[K:k[0-9]+_0]] = [[T]][[[I]]];
  // CHECK:         if ((lane & 30) == 0) arg0[[[I]]] = [[K]];
  tt.func public @triton_varying_constant(%o: !tt.ptr<i32>) {
    %k = arith.constant dense<[3, 5]> : tensor<2xi32, #blocked>
    %a = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #blocked>
    %p = tt.splat %o : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>, #blocked>
    %q = tt.addptr %p, %a : tensor<2x!tt.ptr<i32>, #blocked>, tensor<2xi32, #blocked>
    tt.store %q, %k : tensor<2x!tt.ptr<i32>, #blocked>
    tt.return
  }
}
