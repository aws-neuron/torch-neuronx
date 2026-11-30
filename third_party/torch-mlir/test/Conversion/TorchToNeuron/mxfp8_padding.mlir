// RUN: torch-mlir-opt -pass-pipeline='builtin.module(torch-raw-to-neuron-backend-pipeline)' -split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @pad_k160(
// CHECK: stablehlo.pad {{.*}}high = [0, 96]{{.*}} -> tensor<16x256xf8E4M3FN>
// CHECK: stablehlo.pad {{.*}}high = [0, 96]{{.*}} -> tensor<24x256xf8E4M3FN>
// CHECK: stablehlo.pad {{.*}}high = [0, 3]{{.*}} -> tensor<16x8xf8E8M0FNU>
// CHECK: stablehlo.pad {{.*}}high = [0, 3]{{.*}} -> tensor<24x8xf8E8M0FNU>
// CHECK: stablehlo.custom_call @__op$block_scaled_dot
// CHECK-SAME: -> tensor<16x24xbf16>
func.func @pad_k160(
    %a: !torch.vtensor<[16,160],f8E4M3FN>,
    %b: !torch.vtensor<[160,24],f8E4M3FN>,
    %sa: !torch.vtensor<[16,5],f8E8M0FNU>,
    %sb: !torch.vtensor<[24,5],f8E8M0FNU>) -> !torch.vtensor<[16,24],bf16> {
  %dtype = torch.constant.int 15
  %out = torch.operator "torch.neuron.mxfp8_scaled_mm"(%a, %b, %sa, %sb, %dtype)
      : (!torch.vtensor<[16,160],f8E4M3FN>, !torch.vtensor<[160,24],f8E4M3FN>,
         !torch.vtensor<[16,5],f8E8M0FNU>, !torch.vtensor<[24,5],f8E8M0FNU>, !torch.int)
      -> !torch.vtensor<[16,24],bf16>
  return %out : !torch.vtensor<[16,24],bf16>
}

// -----

// CHECK-LABEL: func.func @pad_k224(
// CHECK: stablehlo.pad {{.*}}high = [0, 32]{{.*}} -> tensor<16x256xf8E5M2>
// CHECK: stablehlo.pad {{.*}}high = [0, 32]{{.*}} -> tensor<24x256xf8E5M2>
// CHECK: stablehlo.pad {{.*}}high = [0, 1]{{.*}} -> tensor<16x8xf8E8M0FNU>
// CHECK: stablehlo.pad {{.*}}high = [0, 1]{{.*}} -> tensor<24x8xf8E8M0FNU>
// CHECK: stablehlo.custom_call @__op$block_scaled_dot
// CHECK-SAME: -> tensor<16x24xf32>
func.func @pad_k224(
    %a: !torch.vtensor<[16,224],f8E5M2>,
    %b: !torch.vtensor<[224,24],f8E5M2>,
    %sa: !torch.vtensor<[16,7],f8E8M0FNU>,
    %sb: !torch.vtensor<[24,7],f8E8M0FNU>) -> !torch.vtensor<[16,24],f32> {
  %dtype = torch.constant.int 6
  %out = torch.operator "torch.neuron.mxfp8_scaled_mm"(%a, %b, %sa, %sb, %dtype)
      : (!torch.vtensor<[16,224],f8E5M2>, !torch.vtensor<[224,24],f8E5M2>,
         !torch.vtensor<[16,7],f8E8M0FNU>, !torch.vtensor<[24,7],f8E8M0FNU>, !torch.int)
      -> !torch.vtensor<[16,24],f32>
  return %out : !torch.vtensor<[16,24],f32>
}

// -----

// CHECK-LABEL: func.func @pad_k384(
// CHECK: stablehlo.pad {{.*}}high = [0, 128]{{.*}} -> tensor<16x512xf8E4M3FN>
// CHECK: stablehlo.pad {{.*}}high = [0, 128]{{.*}} -> tensor<24x512xf8E4M3FN>
// CHECK: stablehlo.pad {{.*}}high = [0, 4]{{.*}} -> tensor<16x16xf8E8M0FNU>
// CHECK: stablehlo.pad {{.*}}high = [0, 4]{{.*}} -> tensor<24x16xf8E8M0FNU>
// CHECK: stablehlo.custom_call @__op$block_scaled_dot
// CHECK-SAME: -> tensor<16x24xbf16>
func.func @pad_k384(
    %a: !torch.vtensor<[16,384],f8E4M3FN>,
    %b: !torch.vtensor<[384,24],f8E4M3FN>,
    %sa: !torch.vtensor<[16,12],f8E8M0FNU>,
    %sb: !torch.vtensor<[24,12],f8E8M0FNU>) -> !torch.vtensor<[16,24],bf16> {
  %dtype = torch.constant.int 15
  %out = torch.operator "torch.neuron.mxfp8_scaled_mm"(%a, %b, %sa, %sb, %dtype)
      : (!torch.vtensor<[16,384],f8E4M3FN>, !torch.vtensor<[384,24],f8E4M3FN>,
         !torch.vtensor<[16,12],f8E8M0FNU>, !torch.vtensor<[24,12],f8E8M0FNU>, !torch.int)
      -> !torch.vtensor<[16,24],bf16>
  return %out : !torch.vtensor<[16,24],bf16>
}

// -----

// CHECK-LABEL: func.func @pad_k800(
// CHECK: stablehlo.pad {{.*}}high = [0, 224]{{.*}} -> tensor<16x1024xf8E4M3FN>
// CHECK: stablehlo.pad {{.*}}high = [0, 224]{{.*}} -> tensor<24x1024xf8E4M3FN>
// CHECK: stablehlo.pad {{.*}}high = [0, 7]{{.*}} -> tensor<16x32xf8E8M0FNU>
// CHECK: stablehlo.pad {{.*}}high = [0, 7]{{.*}} -> tensor<24x32xf8E8M0FNU>
// CHECK: stablehlo.custom_call @__op$block_scaled_dot
// CHECK-SAME: -> tensor<16x24xbf16>
func.func @pad_k800(
    %a: !torch.vtensor<[16,800],f8E4M3FN>,
    %b: !torch.vtensor<[800,24],f8E4M3FN>,
    %sa: !torch.vtensor<[16,25],f8E8M0FNU>,
    %sb: !torch.vtensor<[24,25],f8E8M0FNU>) -> !torch.vtensor<[16,24],bf16> {
  %dtype = torch.constant.int 15
  %out = torch.operator "torch.neuron.mxfp8_scaled_mm"(%a, %b, %sa, %sb, %dtype)
      : (!torch.vtensor<[16,800],f8E4M3FN>, !torch.vtensor<[800,24],f8E4M3FN>,
         !torch.vtensor<[16,25],f8E8M0FNU>, !torch.vtensor<[24,25],f8E8M0FNU>, !torch.int)
      -> !torch.vtensor<[16,24],bf16>
  return %out : !torch.vtensor<[16,24],bf16>
}

// -----

// CHECK-LABEL: func.func @pad_k640(
// CHECK: stablehlo.pad {{.*}}high = [0, 384]{{.*}} -> tensor<16x1024xf8E4M3FN>
// CHECK: stablehlo.pad {{.*}}high = [0, 384]{{.*}} -> tensor<24x1024xf8E4M3FN>
// CHECK: stablehlo.pad {{.*}}high = [0, 12]{{.*}} -> tensor<16x32xf8E8M0FNU>
// CHECK: stablehlo.pad {{.*}}high = [0, 12]{{.*}} -> tensor<24x32xf8E8M0FNU>
// CHECK: stablehlo.custom_call @__op$block_scaled_dot
// CHECK-SAME: -> tensor<16x24xbf16>
func.func @pad_k640(
    %a: !torch.vtensor<[16,640],f8E4M3FN>,
    %b: !torch.vtensor<[640,24],f8E4M3FN>,
    %sa: !torch.vtensor<[16,20],f8E8M0FNU>,
    %sb: !torch.vtensor<[24,20],f8E8M0FNU>) -> !torch.vtensor<[16,24],bf16> {
  %dtype = torch.constant.int 15
  %out = torch.operator "torch.neuron.mxfp8_scaled_mm"(%a, %b, %sa, %sb, %dtype)
      : (!torch.vtensor<[16,640],f8E4M3FN>, !torch.vtensor<[640,24],f8E4M3FN>,
         !torch.vtensor<[16,20],f8E8M0FNU>, !torch.vtensor<[24,20],f8E8M0FNU>, !torch.int)
      -> !torch.vtensor<[16,24],bf16>
  return %out : !torch.vtensor<[16,24],bf16>
}

// -----

// CHECK-LABEL: func.func @pad_k768(
// CHECK: stablehlo.pad {{.*}}high = [0, 256]{{.*}} -> tensor<16x1024xf8E4M3FN>
// CHECK: stablehlo.pad {{.*}}high = [0, 256]{{.*}} -> tensor<24x1024xf8E4M3FN>
// CHECK: stablehlo.pad {{.*}}high = [0, 8]{{.*}} -> tensor<16x32xf8E8M0FNU>
// CHECK: stablehlo.pad {{.*}}high = [0, 8]{{.*}} -> tensor<24x32xf8E8M0FNU>
// CHECK: stablehlo.custom_call @__op$block_scaled_dot
// CHECK-SAME: -> tensor<16x24xbf16>
func.func @pad_k768(
    %a: !torch.vtensor<[16,768],f8E4M3FN>,
    %b: !torch.vtensor<[768,24],f8E4M3FN>,
    %sa: !torch.vtensor<[16,24],f8E8M0FNU>,
    %sb: !torch.vtensor<[24,24],f8E8M0FNU>) -> !torch.vtensor<[16,24],bf16> {
  %dtype = torch.constant.int 15
  %out = torch.operator "torch.neuron.mxfp8_scaled_mm"(%a, %b, %sa, %sb, %dtype)
      : (!torch.vtensor<[16,768],f8E4M3FN>, !torch.vtensor<[768,24],f8E4M3FN>,
         !torch.vtensor<[16,24],f8E8M0FNU>, !torch.vtensor<[24,24],f8E8M0FNU>, !torch.int)
      -> !torch.vtensor<[16,24],bf16>
  return %out : !torch.vtensor<[16,24],bf16>
}

// -----

// CHECK-LABEL: func.func @keep_k1024(
// CHECK-NOT: stablehlo.pad
// CHECK: stablehlo.custom_call @__op$block_scaled_dot
// CHECK-SAME: tensor<16x1024xf8E4M3FN>, tensor<24x1024xf8E4M3FN>, tensor<16x32xf8E8M0FNU>, tensor<24x32xf8E8M0FNU>
// CHECK-NOT: stablehlo.pad
// CHECK: return
func.func @keep_k1024(
    %a: !torch.vtensor<[16,1024],f8E4M3FN>,
    %b: !torch.vtensor<[1024,24],f8E4M3FN>,
    %sa: !torch.vtensor<[16,32],f8E8M0FNU>,
    %sb: !torch.vtensor<[24,32],f8E8M0FNU>) -> !torch.vtensor<[16,24],bf16> {
  %dtype = torch.constant.int 15
  %out = torch.operator "torch.neuron.mxfp8_scaled_mm"(%a, %b, %sa, %sb, %dtype)
      : (!torch.vtensor<[16,1024],f8E4M3FN>, !torch.vtensor<[1024,24],f8E4M3FN>,
         !torch.vtensor<[16,32],f8E8M0FNU>, !torch.vtensor<[24,32],f8E8M0FNU>, !torch.int)
      -> !torch.vtensor<[16,24],bf16>
  return %out : !torch.vtensor<[16,24],bf16>
}
