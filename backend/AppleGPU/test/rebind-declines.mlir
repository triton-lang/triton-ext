// This conversion moves data between threads.
//
// RUN: msl_driver.py %s 2>&1 | %filecheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "mps:apple_m", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: error: AgpuEmitter: ttg.convert_layout: layout change is more than a register rename
  tt.func public @triton_crosses_warps(%o: !tt.ptr<i32>) {
    %a = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked1>
    %v = ttg.convert_layout %a : tensor<128xi32, #blocked1> -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.return
  }
}
