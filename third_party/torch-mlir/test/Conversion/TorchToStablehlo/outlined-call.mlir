// RUN: torch-mlir-opt <%s -torch-backend-to-stablehlo-backend-pipeline -split-input-file | FileCheck %s

// An outlined function stays one func.func, and each call site stays a
// func.call. The FX importer emits this form for an invoke_subgraph HOP.

// CHECK-LABEL: func.func @main(
// CHECK-SAME:      %[[ARG:.*]]: tensor<4xf32>) -> tensor<4xf32>
// CHECK:         %[[CALL0:.*]] = call @body(%[[ARG]]) : (tensor<4xf32>) -> tensor<4xf32>
// CHECK:         %[[CALL1:.*]] = call @body(%[[CALL0]]) : (tensor<4xf32>) -> tensor<4xf32>
// CHECK:         return %[[CALL1]] : tensor<4xf32>
// CHECK-LABEL: func.func private @body(
// CHECK-SAME:      %{{.*}}: tensor<4xf32>) -> tensor<4xf32>
// CHECK:         stablehlo.add
func.func @main(%arg0: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %0 = call @body(%arg0) : (!torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32>
  %1 = call @body(%0) : (!torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32>
  return %1 : !torch.vtensor<[4],f32>
}

func.func private @body(%arg0: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %int1 = torch.constant.int 1
  %0 = torch.aten.add.Tensor %arg0, %arg0, %int1 : !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.int -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

// A scalar operand of an outlined function becomes a 0-d tensor, in the
// callee signature and at each call site.

// CHECK-LABEL: func.func @main(
// CHECK-SAME:      %[[ARG:.*]]: tensor<4xf32>, %[[INT:.*]]: tensor<i64>, %[[FLOAT:.*]]: tensor<f64>) -> tensor<4xf32>
// CHECK:         %[[CALL0:.*]] = call @body(%[[ARG]], %[[INT]], %[[FLOAT]]) : (tensor<4xf32>, tensor<i64>, tensor<f64>) -> tensor<4xf32>
// CHECK:         %[[CALL1:.*]] = call @body(%[[CALL0]], %[[INT]], %[[FLOAT]]) : (tensor<4xf32>, tensor<i64>, tensor<f64>) -> tensor<4xf32>
// CHECK:         return %[[CALL1]] : tensor<4xf32>
// CHECK-LABEL: func.func private @body(
// CHECK-SAME:      %{{.*}}: tensor<4xf32>, %{{.*}}: tensor<i64>, %{{.*}}: tensor<f64>) -> tensor<4xf32>
func.func @main(%arg0: !torch.vtensor<[4],f32>, %arg1: !torch.int, %arg2: !torch.float) -> !torch.vtensor<[4],f32> {
  %0 = call @body(%arg0, %arg1, %arg2) : (!torch.vtensor<[4],f32>, !torch.int, !torch.float) -> !torch.vtensor<[4],f32>
  %1 = call @body(%0, %arg1, %arg2) : (!torch.vtensor<[4],f32>, !torch.int, !torch.float) -> !torch.vtensor<[4],f32>
  return %1 : !torch.vtensor<[4],f32>
}

func.func private @body(%arg0: !torch.vtensor<[4],f32>, %arg1: !torch.int, %arg2: !torch.float) -> !torch.vtensor<[4],f32> {
  %0 = torch.aten.add.Scalar %arg0, %arg1, %arg1 : !torch.vtensor<[4],f32>, !torch.int, !torch.int -> !torch.vtensor<[4],f32>
  %1 = torch.aten.mul.Scalar %0, %arg2 : !torch.vtensor<[4],f32>, !torch.float -> !torch.vtensor<[4],f32>
  return %1 : !torch.vtensor<[4],f32>
}
