// RUN: not torch-mlir-opt -pass-pipeline='builtin.module(torch-raw-to-neuron-backend-pipeline)' %s 2>&1 | FileCheck %s

// Rank-3 int32 input with padding reaches the integer-padding check and fails
// with the same error as rank-4 input.
// CHECK: max_pool2d: int32 up to int64 integer input with padding > 0
func.func @max_pool2d_rank3_int32_padding_rejected(%arg0: !torch.vtensor<[1,6,6],si32>) -> (!torch.vtensor<[1,3,3],si32>, !torch.vtensor<[1,3,3],si64>) {
  %int3 = torch.constant.int 3
  %int2 = torch.constant.int 2
  %int1 = torch.constant.int 1
  %false = torch.constant.bool false
  %kernel = torch.prim.ListConstruct %int3, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %values, %indices = torch.aten.max_pool2d_with_indices %arg0, %kernel, %stride, %padding, %dilation, %false : !torch.vtensor<[1,6,6],si32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,3],si32>, !torch.vtensor<[1,3,3],si64>
  return %values, %indices : !torch.vtensor<[1,3,3],si32>, !torch.vtensor<[1,3,3],si64>
}
