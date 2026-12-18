import os
import torch
import torch_npu

lib_path = os.path.join(os.path.dirname(__file__), "_C.cpython-311-aarch64-linux-gnu.so")
torch.ops.load_library(lib_path)

npu_aes_ctr_decrypt = torch.ops.aes_ctr.decrypt
npu_aes_ctr_decrypt_out_async = torch.ops.aes_ctr.decrypt_out_async
npu_aes_ctr_workspace_size = torch.ops.aes_ctr.workspace_size
npu_memcpy_d2h_async = torch.ops.aes_ctr.memcpy_d2h_async
