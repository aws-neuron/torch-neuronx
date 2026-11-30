// RUN: WORLD_SIZE=2 torch-mlir-opt -pass-pipeline='builtin.module(torch-raw-to-neuron-backend-pipeline,func.func(canonicalize))' %s | FileCheck %s --implicit-check-not=torch.operator --implicit-check-not=torch.prim.List

module {
  // CHECK-LABEL: func.func @wait_tensors_list_identity
  // CHECK: return %arg0 : !torch.list<vtensor>
  func.func @wait_tensors_list_identity(%arg0: !torch.list<vtensor>) -> !torch.list<vtensor> {
    %0 = torch.operator "torch._c10d_functional.wait_tensors"(%arg0) : (!torch.list<vtensor>) -> !torch.list<vtensor> loc("wait_tensors_identity")
    return %0 : !torch.list<vtensor>
  }

  // CHECK-LABEL: func.func @all_reduce_coalesced_wait_tensors
  // CHECK: %[[IN0:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[4,4],f32> -> tensor<4x4xf32>
  // CHECK: %[[IN1:.*]] = torch_c.to_builtin_tensor %arg1 : !torch.vtensor<[2,2],f32> -> tensor<2x2xf32>
  // CHECK: %[[AR:.*]]:2 = "stablehlo.all_reduce"(%[[IN0]], %[[IN1]])
  // CHECK: %[[TUPLE:.*]] = stablehlo.tuple %[[AR]]#0, %[[AR]]#1 : tuple<tensor<4x4xf32>, tensor<2x2xf32>>
  // CHECK: %[[E0:.*]] = stablehlo.get_tuple_element %[[TUPLE]][0] : (tuple<tensor<4x4xf32>, tensor<2x2xf32>>) -> tensor<4x4xf32>
  // CHECK: %[[O0:.*]] = torch_c.from_builtin_tensor %[[E0]] : tensor<4x4xf32> -> !torch.vtensor<[4,4],f32>
  // CHECK: %[[E1:.*]] = stablehlo.get_tuple_element %[[TUPLE]][1] : (tuple<tensor<4x4xf32>, tensor<2x2xf32>>) -> tensor<2x2xf32>
  // CHECK: %[[O1:.*]] = torch_c.from_builtin_tensor %[[E1]] : tensor<2x2xf32> -> !torch.vtensor<[2,2],f32>
  // CHECK: return %[[O0]], %[[O1]] : !torch.vtensor<[4,4],f32>, !torch.vtensor<[2,2],f32>
  func.func @all_reduce_coalesced_wait_tensors(%arg0: !torch.vtensor<[4,4],f32>, %arg1: !torch.vtensor<[2,2],f32>) -> (!torch.vtensor<[4,4],f32>, !torch.vtensor<[2,2],f32>) {
    %str = torch.constant.str "sum"
    %group = torch.constant.str "[[0, 1]]"
    %list = torch.prim.ListConstruct %arg0, %arg1 : (!torch.vtensor<[4,4],f32>, !torch.vtensor<[2,2],f32>) -> !torch.list<vtensor>
    %reduced = torch.operator "torch._c10d_functional.all_reduce_coalesced"(%list, %str, %group) : (!torch.list<vtensor>, !torch.str, !torch.str) -> !torch.list<vtensor>
    %r0, %r1 = torch.prim.ListUnpack %reduced : !torch.list<vtensor> -> !torch.vtensor<[4,4],f32>, !torch.vtensor<[2,2],f32>
    %wait_inputs = torch.prim.ListConstruct %r0, %r1 : (!torch.vtensor<[4,4],f32>, !torch.vtensor<[2,2],f32>) -> !torch.list<vtensor>
    %waited = torch.operator "torch._c10d_functional.wait_tensors"(%wait_inputs) : (!torch.list<vtensor>) -> !torch.list<vtensor> loc("wait_tensors_coalesced")
    %o0, %o1 = torch.prim.ListUnpack %waited : !torch.list<vtensor> -> !torch.vtensor<[4,4],f32>, !torch.vtensor<[2,2],f32>
    return %o0, %o1 : !torch.vtensor<[4,4],f32>, !torch.vtensor<[2,2],f32>
  }
}
