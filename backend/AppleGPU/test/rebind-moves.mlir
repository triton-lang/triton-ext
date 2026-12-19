// This conversion moves data between threads.
//
// RUN: msl_driver.py %s | %filecheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#col = #ttg.slice<{dim = 0, parent = #blocked}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "mps:apple_m", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: kernel void triton_crosses_warps
  // CHECK:         int [[L:l[0-9]+_0]] = arg1[[[SRC:coord[0-9]+]]];
  // CHECK-NEXT:    threadgroup_barrier(mem_flags::mem_threadgroup);
  // CHECK-NEXT:    sc[[[SRC]]] = [[L]];
  // CHECK-NEXT:    threadgroup_barrier(mem_flags::mem_threadgroup);
  // CHECK:         [[R0:t[0-9]+_0]] = sc[
  // CHECK:         [[R3:t[0-9]+_3]] = sc[
  // CHECK:         threadgroup_barrier(mem_flags::mem_threadgroup);
  // CHECK:         if ((warp & 3) == 0) {
  // CHECK-NEXT:      [[P:ps[0-9]+_0]][0] = [[R0]];
  // CHECK:           [[P]][96] = [[R3]];
  tt.func public @triton_crosses_warps(%o: !tt.ptr<i32>, %x: !tt.ptr<i32>) {
    %a = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked1>
    %px = tt.splat %x : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>, #blocked1>
    %qx = tt.addptr %px, %a : tensor<128x!tt.ptr<i32>, #blocked1>, tensor<128xi32, #blocked1>
    %l = tt.load %qx : tensor<128x!tt.ptr<i32>, #blocked1>
    %v = ttg.convert_layout %l : tensor<128xi32, #blocked1> -> tensor<128xi32, #col>
    %i = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #col>
    %p = tt.splat %o : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>, #col>
    %q = tt.addptr %p, %i : tensor<128x!tt.ptr<i32>, #col>, tensor<128xi32, #col>
    tt.store %q, %v : tensor<128x!tt.ptr<i32>, #col>
    tt.return
  }
}
