// RUN: torch-mlir-opt -pass-pipeline='builtin.module(torch-raw-to-neuron-backend-pipeline)' -split-input-file %s | FileCheck %s

// Static rank-3 [C, H, W] is unsqueezed to [1, C, H, W], decomposed via
// im2col, and both results are squeezed back to rank-3.
// CHECK-LABEL: func.func @max_pool2d_with_indices$rank3_static(
// CHECK-SAME:      %[[ARG0:[a-zA-Z0-9_]+]]: !torch.vtensor<[3,8,8],f32>)
// CHECK-NOT:     torch.aten.max_pool2d_with_indices
// CHECK:         %[[UNSQ:.*]] = torch.aten.unsqueeze %[[ARG0]], %[[ZERO:[a-zA-Z0-9_]+]] : !torch.vtensor<[3,8,8],f32>, !torch.int -> !torch.vtensor<[1,3,8,8],f32>
// CHECK:         torch.aten.im2col %[[UNSQ]], {{.*}} : !torch.vtensor<[1,3,8,8],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int> -> !torch.vtensor<[1,12,16],f32>
// CHECK:         torch.aten.reshape %values, %{{.*}} : !torch.vtensor<[1,3,16],f32>, !torch.list<int> -> !torch.vtensor<[1,3,4,4],f32>
// CHECK-NEXT:    %[[VALS:.*]] = torch.aten.squeeze.dim %{{.*}}, %[[ZERO]] : !torch.vtensor<[1,3,4,4],f32>, !torch.int -> !torch.vtensor<[3,4,4],f32>
// CHECK-NEXT:    %[[IDX:.*]] = torch.aten.squeeze.dim %{{.*}}, %[[ZERO]] : !torch.vtensor<[1,3,4,4],si64>, !torch.int -> !torch.vtensor<[3,4,4],si64>
// CHECK-NOT:     torch.aten.max_pool2d_with_indices
// CHECK:         return %[[VALS]], %[[IDX]] : !torch.vtensor<[3,4,4],f32>, !torch.vtensor<[3,4,4],si64>
func.func @max_pool2d_with_indices$rank3_static(%arg0: !torch.vtensor<[3,8,8],f32>) -> (!torch.vtensor<[3,4,4],f32>, !torch.vtensor<[3,4,4],si64>) {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result0, %result1 = torch.aten.max_pool2d_with_indices %arg0, %0, %1, %2, %3, %false : !torch.vtensor<[3,8,8],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[3,4,4],f32>, !torch.vtensor<[3,4,4],si64>
  return %result0, %result1 : !torch.vtensor<[3,4,4],f32>, !torch.vtensor<[3,4,4],si64>
}

// -----

// C=1: only dim 0 is squeezed, so the C=1 dim is kept.
// CHECK-LABEL: func.func @max_pool2d_with_indices$rank3_c1(
// CHECK:         torch.aten.unsqueeze %{{.*}}, %[[ZERO:[a-zA-Z0-9_]+]] : !torch.vtensor<[1,8,8],f32>, !torch.int -> !torch.vtensor<[1,1,8,8],f32>
// CHECK:         torch.aten.reshape %values, %{{.*}} : !torch.vtensor<[1,1,16],f32>, !torch.list<int> -> !torch.vtensor<[1,1,4,4],f32>
// CHECK-NEXT:    %[[VALS:.*]] = torch.aten.squeeze.dim %{{.*}}, %[[ZERO]] : !torch.vtensor<[1,1,4,4],f32>, !torch.int -> !torch.vtensor<[1,4,4],f32>
// CHECK-NEXT:    %[[IDX:.*]] = torch.aten.squeeze.dim %{{.*}}, %[[ZERO]] : !torch.vtensor<[1,1,4,4],si64>, !torch.int -> !torch.vtensor<[1,4,4],si64>
// CHECK:         return %[[VALS]], %[[IDX]] : !torch.vtensor<[1,4,4],f32>, !torch.vtensor<[1,4,4],si64>
func.func @max_pool2d_with_indices$rank3_c1(%arg0: !torch.vtensor<[1,8,8],f32>) -> (!torch.vtensor<[1,4,4],f32>, !torch.vtensor<[1,4,4],si64>) {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result0, %result1 = torch.aten.max_pool2d_with_indices %arg0, %0, %1, %2, %3, %false : !torch.vtensor<[1,8,8],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,4,4],f32>, !torch.vtensor<[1,4,4],si64>
  return %result0, %result1 : !torch.vtensor<[1,4,4],f32>, !torch.vtensor<[1,4,4],si64>
}

// -----

// H != W: H and W are read from the right rank-3 dims.
// CHECK-LABEL: func.func @max_pool2d_with_indices$rank3_nonsquare(
// CHECK:         torch.aten.unsqueeze %{{.*}}, %[[ZERO:[a-zA-Z0-9_]+]] : !torch.vtensor<[3,8,10],f32>, !torch.int -> !torch.vtensor<[1,3,8,10],f32>
// CHECK:         torch.aten.im2col {{.*}} -> !torch.vtensor<[1,12,20],f32>
// CHECK:         %[[VALS:.*]] = torch.aten.squeeze.dim %{{.*}}, %[[ZERO]] : !torch.vtensor<[1,3,4,5],f32>, !torch.int -> !torch.vtensor<[3,4,5],f32>
// CHECK-NEXT:    %[[IDX:.*]] = torch.aten.squeeze.dim %{{.*}}, %[[ZERO]] : !torch.vtensor<[1,3,4,5],si64>, !torch.int -> !torch.vtensor<[3,4,5],si64>
// CHECK:         return %[[VALS]], %[[IDX]] : !torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],si64>
func.func @max_pool2d_with_indices$rank3_nonsquare(%arg0: !torch.vtensor<[3,8,10],f32>) -> (!torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],si64>) {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result0, %result1 = torch.aten.max_pool2d_with_indices %arg0, %0, %1, %2, %3, %false : !torch.vtensor<[3,8,10],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],si64>
  return %result0, %result1 : !torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],si64>
}

// -----

// int8 with padding: the input is promoted to si32 for the pad fill value,
// the values are cast back to si8, and only then squeezed to rank-3.
// CHECK-LABEL: func.func @max_pool2d_with_indices$rank3_int8_padded(
// CHECK:         torch.aten.unsqueeze %{{.*}}, %[[ZERO:[a-zA-Z0-9_]+]] : !torch.vtensor<[3,6,6],si8>, !torch.int -> !torch.vtensor<[1,3,6,6],si8>
// CHECK:         torch.aten.to.dtype {{.*}} -> !torch.vtensor<[1,3,6,6],si32>
// CHECK:         torch.aten.constant_pad_nd {{.*}} -> !torch.vtensor<[1,3,8,8],si32>
// CHECK:         torch.aten.to.dtype {{.*}} -> !torch.vtensor<[1,3,3,3],si8>
// CHECK-NEXT:    %[[VALS:.*]] = torch.aten.squeeze.dim %{{.*}}, %[[ZERO]] : !torch.vtensor<[1,3,3,3],si8>, !torch.int -> !torch.vtensor<[3,3,3],si8>
// CHECK-NEXT:    %[[IDX:.*]] = torch.aten.squeeze.dim %{{.*}}, %[[ZERO]] : !torch.vtensor<[1,3,3,3],si64>, !torch.int -> !torch.vtensor<[3,3,3],si64>
// CHECK:         return %[[VALS]], %[[IDX]] : !torch.vtensor<[3,3,3],si8>, !torch.vtensor<[3,3,3],si64>
func.func @max_pool2d_with_indices$rank3_int8_padded(%arg0: !torch.vtensor<[3,6,6],si8>) -> (!torch.vtensor<[3,3,3],si8>, !torch.vtensor<[3,3,3],si64>) {
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %false = torch.constant.bool false
  %0 = torch.prim.ListConstruct %int3, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result0, %result1 = torch.aten.max_pool2d_with_indices %arg0, %0, %1, %2, %3, %false : !torch.vtensor<[3,6,6],si8>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[3,3,3],si8>, !torch.vtensor<[3,3,3],si64>
  return %result0, %result1 : !torch.vtensor<[3,3,3],si8>, !torch.vtensor<[3,3,3],si64>
}

// -----

// The gate checks only H and W, so a rank-4 input with a dynamic batch dim
// is still decomposed.
// CHECK-LABEL: func.func @max_pool2d_with_indices$rank4_dynamic_n(
// CHECK-SAME:      %[[ARG0:[a-zA-Z0-9_]+]]: !torch.vtensor<[?,3,8,8],f32>)
// CHECK-NOT:     torch.aten.max_pool2d_with_indices
// CHECK-NOT:     torch.aten.unsqueeze
// CHECK:         torch.aten.im2col %[[ARG0]], {{.*}} : !torch.vtensor<[?,3,8,8],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int> -> !torch.vtensor<[?,12,16],f32>
// CHECK-NOT:     torch.aten.squeeze.dim
// CHECK:         return
func.func @max_pool2d_with_indices$rank4_dynamic_n(%arg0: !torch.vtensor<[?,3,8,8],f32>) -> (!torch.vtensor<[?,3,4,4],f32>, !torch.vtensor<[?,3,4,4],si64>) {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result0, %result1 = torch.aten.max_pool2d_with_indices %arg0, %0, %1, %2, %3, %false : !torch.vtensor<[?,3,8,8],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[?,3,4,4],f32>, !torch.vtensor<[?,3,4,4],si64>
  return %result0, %result1 : !torch.vtensor<[?,3,4,4],f32>, !torch.vtensor<[?,3,4,4],si64>
}

// -----

// Rank-3 with only H dynamic is left legal.
// CHECK-LABEL: func.func @max_pool2d_with_indices$rank3_dynamic_h(
// CHECK:         %[[R0:.*]], %[[R1:.*]] = torch.aten.max_pool2d_with_indices %arg0, {{.*}} -> !torch.vtensor<[3,?,4],f32>, !torch.vtensor<[3,?,4],si64>
// CHECK:         return %[[R0]], %[[R1]] : !torch.vtensor<[3,?,4],f32>, !torch.vtensor<[3,?,4],si64>
func.func @max_pool2d_with_indices$rank3_dynamic_h(%arg0: !torch.vtensor<[3,?,8],f32>) -> (!torch.vtensor<[3,?,4],f32>, !torch.vtensor<[3,?,4],si64>) {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result0, %result1 = torch.aten.max_pool2d_with_indices %arg0, %0, %1, %2, %3, %false : !torch.vtensor<[3,?,8],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[3,?,4],f32>, !torch.vtensor<[3,?,4],si64>
  return %result0, %result1 : !torch.vtensor<[3,?,4],f32>, !torch.vtensor<[3,?,4],si64>
}

// -----

// Rank-3 with only W dynamic is left legal.
// CHECK-LABEL: func.func @max_pool2d_with_indices$rank3_dynamic_w(
// CHECK:         %[[R0:.*]], %[[R1:.*]] = torch.aten.max_pool2d_with_indices %arg0, {{.*}} -> !torch.vtensor<[3,4,?],f32>, !torch.vtensor<[3,4,?],si64>
// CHECK:         return %[[R0]], %[[R1]] : !torch.vtensor<[3,4,?],f32>, !torch.vtensor<[3,4,?],si64>
func.func @max_pool2d_with_indices$rank3_dynamic_w(%arg0: !torch.vtensor<[3,8,?],f32>) -> (!torch.vtensor<[3,4,?],f32>, !torch.vtensor<[3,4,?],si64>) {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result0, %result1 = torch.aten.max_pool2d_with_indices %arg0, %0, %1, %2, %3, %false : !torch.vtensor<[3,8,?],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[3,4,?],f32>, !torch.vtensor<[3,4,?],si64>
  return %result0, %result1 : !torch.vtensor<[3,4,?],f32>, !torch.vtensor<[3,4,?],si64>
}

// -----

// Rank-4 with only H dynamic is left legal.
// CHECK-LABEL: func.func @max_pool2d_with_indices$rank4_dynamic_h(
// CHECK:         %[[R0:.*]], %[[R1:.*]] = torch.aten.max_pool2d_with_indices %arg0, {{.*}} -> !torch.vtensor<[1,1,?,4],f32>, !torch.vtensor<[1,1,?,4],si64>
// CHECK:         return %[[R0]], %[[R1]] : !torch.vtensor<[1,1,?,4],f32>, !torch.vtensor<[1,1,?,4],si64>
func.func @max_pool2d_with_indices$rank4_dynamic_h(%arg0: !torch.vtensor<[1,1,?,8],f32>) -> (!torch.vtensor<[1,1,?,4],f32>, !torch.vtensor<[1,1,?,4],si64>) {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result0, %result1 = torch.aten.max_pool2d_with_indices %arg0, %0, %1, %2, %3, %false : !torch.vtensor<[1,1,?,8],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,1,?,4],f32>, !torch.vtensor<[1,1,?,4],si64>
  return %result0, %result1 : !torch.vtensor<[1,1,?,4],f32>, !torch.vtensor<[1,1,?,4],si64>
}

// -----

// Rank-4 with only W dynamic is left legal.
// CHECK-LABEL: func.func @max_pool2d_with_indices$rank4_dynamic_w(
// CHECK:         %[[R0:.*]], %[[R1:.*]] = torch.aten.max_pool2d_with_indices %arg0, {{.*}} -> !torch.vtensor<[1,1,4,?],f32>, !torch.vtensor<[1,1,4,?],si64>
// CHECK:         return %[[R0]], %[[R1]] : !torch.vtensor<[1,1,4,?],f32>, !torch.vtensor<[1,1,4,?],si64>
func.func @max_pool2d_with_indices$rank4_dynamic_w(%arg0: !torch.vtensor<[1,1,8,?],f32>) -> (!torch.vtensor<[1,1,4,?],f32>, !torch.vtensor<[1,1,4,?],si64>) {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result0, %result1 = torch.aten.max_pool2d_with_indices %arg0, %0, %1, %2, %3, %false : !torch.vtensor<[1,1,8,?],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,1,4,?],f32>, !torch.vtensor<[1,1,4,?],si64>
  return %result0, %result1 : !torch.vtensor<[1,1,4,?],f32>, !torch.vtensor<[1,1,4,?],si64>
}

// -----

// Rank-2 is outside the claimed rank range and is left legal.
// CHECK-LABEL: func.func @max_pool2d_with_indices$rank2(
// CHECK:         %[[R0:.*]], %[[R1:.*]] = torch.aten.max_pool2d_with_indices %arg0, {{.*}} -> !torch.vtensor<[4,4],f32>, !torch.vtensor<[4,4],si64>
// CHECK:         return %[[R0]], %[[R1]] : !torch.vtensor<[4,4],f32>, !torch.vtensor<[4,4],si64>
func.func @max_pool2d_with_indices$rank2(%arg0: !torch.vtensor<[8,8],f32>) -> (!torch.vtensor<[4,4],f32>, !torch.vtensor<[4,4],si64>) {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result0, %result1 = torch.aten.max_pool2d_with_indices %arg0, %0, %1, %2, %3, %false : !torch.vtensor<[8,8],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[4,4],f32>, !torch.vtensor<[4,4],si64>
  return %result0, %result1 : !torch.vtensor<[4,4],f32>, !torch.vtensor<[4,4],si64>
}

// -----

// Rank-5 is outside the claimed rank range and is left legal.
// CHECK-LABEL: func.func @max_pool2d_with_indices$rank5(
// CHECK:         %[[R0:.*]], %[[R1:.*]] = torch.aten.max_pool2d_with_indices %arg0, {{.*}} -> !torch.vtensor<[1,1,1,4,4],f32>, !torch.vtensor<[1,1,1,4,4],si64>
// CHECK:         return %[[R0]], %[[R1]] : !torch.vtensor<[1,1,1,4,4],f32>, !torch.vtensor<[1,1,1,4,4],si64>
func.func @max_pool2d_with_indices$rank5(%arg0: !torch.vtensor<[1,1,1,8,8],f32>) -> (!torch.vtensor<[1,1,1,4,4],f32>, !torch.vtensor<[1,1,1,4,4],si64>) {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result0, %result1 = torch.aten.max_pool2d_with_indices %arg0, %0, %1, %2, %3, %false : !torch.vtensor<[1,1,1,8,8],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,1,1,4,4],f32>, !torch.vtensor<[1,1,1,4,4],si64>
  return %result0, %result1 : !torch.vtensor<[1,1,1,4,4],f32>, !torch.vtensor<[1,1,1,4,4],si64>
}
