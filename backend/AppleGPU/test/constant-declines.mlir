// RUN: msl_driver.py %s 2>&1 | %filecheck %s

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "mps:apple_m", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: error: AgpuEmitter: arith.constant: the constant differs between threads
  tt.func public @triton_varying_constant() {
    %k = arith.constant dense<[3, 5]> : tensor<2xi32, #blocked>
    tt.return
  }
}
