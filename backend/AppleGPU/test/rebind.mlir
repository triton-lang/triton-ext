// RUN: msl_driver.py %s | %filecheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#row = #ttg.slice<{dim = 1, parent = #blocked}>
#col = #ttg.slice<{dim = 0, parent = #blocked}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "mps:apple_m", "ttg.threads-per-warp" = 32 : i32} {
  // Each thread holds one row and two columns.
  //
  // CHECK-LABEL: kernel void triton_tile
  // CHECK:         int [[M:coord[0-9]+]] = warp & 3;
  // CHECK:         int [[ROW:e[0-9]+_0]] = [[M]] * {{.*}};
  // CHECK:         int [[N:coord[0-9]+]] = (lane & 1) * 2 ^
  // CHECK:         int [[OFF0:e[0-9]+_0]] = [[ROW]] + [[N]];
  // CHECK-NEXT:    device int * [[P:ps[0-9]+_0]] = arg0 + [[OFF0]];
  // CHECK-NEXT:    int [[OFF1:e[0-9]+_1]] = [[OFF0]] + 1;
  // CHECK-NEXT:    *(device packed_int2 *)&[[P]][0] = int2([[OFF0]], [[OFF1]]);
  tt.func public @triton_tile(%o: !tt.ptr<i32>) {
    %stride = arith.constant dense<64> : tensor<4x1xi32, #blocked>
    %m = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32, #row>
    %n = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #col>
    %m1 = tt.expand_dims %m {axis = 1 : i32} : tensor<4xi32, #row> -> tensor<4x1xi32, #blocked>
    %n1 = tt.expand_dims %n {axis = 0 : i32} : tensor<64xi32, #col> -> tensor<1x64xi32, #blocked>
    %row = arith.muli %m1, %stride : tensor<4x1xi32, #blocked>
    %rowb = tt.broadcast %row : tensor<4x1xi32, #blocked> -> tensor<4x64xi32, #blocked>
    %colb = tt.broadcast %n1 : tensor<1x64xi32, #blocked> -> tensor<4x64xi32, #blocked>
    %off = arith.addi %rowb, %colb : tensor<4x64xi32, #blocked>
    %p = tt.splat %o : !tt.ptr<i32> -> tensor<4x64x!tt.ptr<i32>, #blocked>
    %q = tt.addptr %p, %off : tensor<4x64x!tt.ptr<i32>, #blocked>, tensor<4x64xi32, #blocked>
    tt.store %q, %off : tensor<4x64x!tt.ptr<i32>, #blocked>
    tt.return
  }

  // Every warp holds all 64 columns, so no data moves.
  //
  // CHECK-LABEL: kernel void triton_convert
  // CHECK-NOT:     threadgroup_barrier
  // CHECK:         if ((warp & 3) == 0) *(device packed_int2 *)&ps{{[0-9]+_0}}[0] = int2(
  tt.func public @triton_convert(%o: !tt.ptr<i32>) {
    %a = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked1>
    %v = ttg.convert_layout %a : tensor<64xi32, #blocked1> -> tensor<64xi32, #col>
    %p = tt.splat %o : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #col>
    %q = tt.addptr %p, %v : tensor<64x!tt.ptr<i32>, #col>, tensor<64xi32, #col>
    tt.store %q, %v : tensor<64x!tt.ptr<i32>, #col>
    tt.return
  }
}
