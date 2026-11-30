// RUN: torch-mlir-opt %s -convert-torch-to-neuron -split-input-file -verify-diagnostics

// The dispatcher checks the number of operands before it reads the group. A
// malformed collective must not report a missing replica group. The only error
// is the failed legalization.

func.func @all_reduce_without_group(%arg0: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %op = torch.constant.str "sum"
  // expected-error @+1 {{failed to legalize operation 'torch.operator'}}
  %0 = torch.operator "torch._c10d_functional.all_reduce"(%arg0, %op) : (!torch.vtensor<[4],f32>, !torch.str) -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

func.func @reduce_scatter_with_three_operands(%arg0: !torch.vtensor<[8],f32>) -> !torch.vtensor<[4],f32> {
  %op = torch.constant.str "sum"
  %group = torch.constant.str "0"
  // expected-error @+1 {{failed to legalize operation 'torch.operator'}}
  %0 = torch.operator "torch._c10d_functional.reduce_scatter_tensor"(%arg0, %op, %group) : (!torch.vtensor<[8],f32>, !torch.str, !torch.str) -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}
