// RUN: torch-mlir-opt %s -convert-torch-to-neuron -split-input-file -verify-diagnostics

// A group name without replica groups must fail for every grouped collective.
// The dispatcher checks the group once, before it calls the lowering.

func.func @all_reduce(%arg0: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %op = torch.constant.str "sum"
  %group = torch.constant.str "0"
  // expected-error @+2 {{Collective has no replica groups}}
  // expected-error @+1 {{failed to legalize operation 'torch.operator'}}
  %0 = torch.operator "torch._c10d_functional.all_reduce"(%arg0, %op, %group) : (!torch.vtensor<[4],f32>, !torch.str, !torch.str) -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

func.func @all_reduce_coalesced(%arg0: !torch.vtensor<[4],f32>) -> !torch.list<vtensor> {
  %op = torch.constant.str "sum"
  %group = torch.constant.str "0"
  %list = torch.prim.ListConstruct %arg0 : (!torch.vtensor<[4],f32>) -> !torch.list<vtensor>
  // expected-error @+2 {{Collective has no replica groups}}
  // expected-error @+1 {{failed to legalize operation 'torch.operator'}}
  %0 = torch.operator "torch._c10d_functional.all_reduce_coalesced"(%list, %op, %group) : (!torch.list<vtensor>, !torch.str, !torch.str) -> !torch.list<vtensor>
  return %0 : !torch.list<vtensor>
}

// -----

func.func @all_gather(%arg0: !torch.vtensor<[4],f32>) -> !torch.vtensor<[8],f32> {
  %size = torch.constant.int 2
  %group = torch.constant.str "0"
  // expected-error @+2 {{Collective has no replica groups}}
  // expected-error @+1 {{failed to legalize operation 'torch.operator'}}
  %0 = torch.operator "torch._c10d_functional.all_gather_into_tensor"(%arg0, %size, %group) : (!torch.vtensor<[4],f32>, !torch.int, !torch.str) -> !torch.vtensor<[8],f32>
  return %0 : !torch.vtensor<[8],f32>
}

// -----

func.func @all_gather_coalesced(%arg0: !torch.vtensor<[4],f32>) -> !torch.list<vtensor> {
  %size = torch.constant.int 2
  %group = torch.constant.str "0"
  %list = torch.prim.ListConstruct %arg0 : (!torch.vtensor<[4],f32>) -> !torch.list<vtensor>
  // expected-error @+2 {{Collective has no replica groups}}
  // expected-error @+1 {{failed to legalize operation 'torch.operator'}}
  %0 = torch.operator "torch._c10d_functional.all_gather_into_tensor_coalesced"(%list, %size, %group) : (!torch.list<vtensor>, !torch.int, !torch.str) -> !torch.list<vtensor>
  return %0 : !torch.list<vtensor>
}

// -----

func.func @reduce_scatter(%arg0: !torch.vtensor<[8],f32>) -> !torch.vtensor<[4],f32> {
  %op = torch.constant.str "sum"
  %size = torch.constant.int 2
  %group = torch.constant.str "0"
  // expected-error @+2 {{Collective has no replica groups}}
  // expected-error @+1 {{failed to legalize operation 'torch.operator'}}
  %0 = torch.operator "torch._c10d_functional.reduce_scatter_tensor"(%arg0, %op, %size, %group) : (!torch.vtensor<[8],f32>, !torch.str, !torch.int, !torch.str) -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

func.func @reduce_scatter_coalesced(%arg0: !torch.vtensor<[8],f32>) -> !torch.list<vtensor> {
  %op = torch.constant.str "sum"
  %size = torch.constant.int 2
  %group = torch.constant.str "0"
  %list = torch.prim.ListConstruct %arg0 : (!torch.vtensor<[8],f32>) -> !torch.list<vtensor>
  // expected-error @+2 {{Collective has no replica groups}}
  // expected-error @+1 {{failed to legalize operation 'torch.operator'}}
  %0 = torch.operator "torch._c10d_functional.reduce_scatter_tensor_coalesced"(%list, %op, %size, %group) : (!torch.list<vtensor>, !torch.str, !torch.int, !torch.str) -> !torch.list<vtensor>
  return %0 : !torch.list<vtensor>
}

// -----

func.func @all_to_all_single(%arg0: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %splits = torch.prim.ListConstruct : () -> !torch.list<int>
  %group = torch.constant.str "0"
  // expected-error @+2 {{Collective has no replica groups}}
  // expected-error @+1 {{failed to legalize operation 'torch.operator'}}
  %0 = torch.operator "torch._c10d_functional.all_to_all_single"(%arg0, %splits, %splits, %group) : (!torch.vtensor<[4],f32>, !torch.list<int>, !torch.list<int>, !torch.str) -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

func.func @broadcast(%arg0: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %src = torch.constant.int 0
  %group = torch.constant.str "0"
  // expected-error @+2 {{Collective has no replica groups}}
  // expected-error @+1 {{failed to legalize operation 'torch.operator'}}
  %0 = torch.operator "torch._c10d_functional.broadcast"(%arg0, %src, %group) : (!torch.vtensor<[4],f32>, !torch.int, !torch.str) -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

func.func @shard_dim_alltoall(%arg0: !torch.vtensor<[4,4],f32>) -> !torch.vtensor<[4,4],f32> {
  %gather_dim = torch.constant.int 0
  %shard_dim = torch.constant.int 1
  %group = torch.constant.str "0"
  // expected-error @+2 {{Collective has no replica groups}}
  // expected-error @+1 {{failed to legalize operation 'torch.operator'}}
  %0 = torch.operator "torch._dtensor.shard_dim_alltoall"(%arg0, %gather_dim, %shard_dim, %group) : (!torch.vtensor<[4,4],f32>, !torch.int, !torch.int, !torch.str) -> !torch.vtensor<[4,4],f32>
  return %0 : !torch.vtensor<[4,4],f32>
}

// -----

// Rows of different sizes would drop a rank, so they must fail too.
func.func @ragged_replica_groups(%arg0: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %op = torch.constant.str "sum"
  %group = torch.constant.str "[[0],[1,2]]"
  // expected-error @+2 {{Collective replica groups must all have the same size}}
  // expected-error @+1 {{failed to legalize operation 'torch.operator'}}
  %0 = torch.operator "torch._c10d_functional.all_reduce"(%arg0, %op, %group) : (!torch.vtensor<[4],f32>, !torch.str, !torch.str) -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}
