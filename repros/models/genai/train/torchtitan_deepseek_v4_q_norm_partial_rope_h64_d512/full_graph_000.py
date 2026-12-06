class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 64, 512][32768, 512, 1]cuda:0", primals_2: "f32[16384, 1, 32][32, 32, 1]cuda:0", primals_3: "f32[16384, 1, 32][32, 32, 1]cuda:0"):
        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb11_partial_rope_cat/scripts/capture_torchtitan.py:135 in q_norm_partial_rope, code: q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + 1e-6)
        pow_1: "bf16[16384, 64, 512][32768, 512, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(primals_1, 2)
        mean: "bf16[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_1, [-1], True);  pow_1 = None
        add: "bf16[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean, 1e-06);  mean = None
        rsqrt: "bf16[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "bf16[16384, 64, 512][32768, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(primals_1, rsqrt)

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb11_partial_rope_cat/scripts/capture_torchtitan.py:136 in q_norm_partial_rope, code: nope, rope = torch.split(q, [q.shape[-1] - 2 * cos.shape[-1], 2 * cos.shape[-1]], dim=-1)
        split_with_sizes = torch.ops.aten.split_with_sizes.default(mul, [448, 64], -1);  mul = None
        getitem: "bf16[16384, 64, 448][32768, 512, 1]cuda:0" = split_with_sizes[0]
        getitem_1: "bf16[16384, 64, 64][32768, 512, 1]cuda:0" = split_with_sizes[1];  split_with_sizes = None

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb11_partial_rope_cat/scripts/capture_torchtitan.py:125 in rotate_pairs, code: a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        convert_element_type: "f32[16384, 64, 64][4096, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_1, torch.float32);  getitem_1 = None
        view: "f32[16384, 64, 32, 2][4096, 64, 2, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type, [16384, 64, 32, 2]);  convert_element_type = None
        unbind = torch.ops.aten.unbind.int(view, -1);  view = None
        getitem_2: "f32[16384, 64, 32][4096, 64, 2]cuda:0" = unbind[0]
        getitem_3: "f32[16384, 64, 32][4096, 64, 2]cuda:0" = unbind[1];  unbind = None

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb11_partial_rope_cat/scripts/capture_torchtitan.py:126 in rotate_pairs, code: return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).type_as(x)
        mul_1: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_2, primals_2)
        mul_2: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_3, primals_3)
        sub: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_1, mul_2);  mul_1 = mul_2 = None
        mul_3: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_2, primals_3);  getitem_2 = None
        mul_4: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_3, primals_2);  getitem_3 = None
        add_1: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_3, mul_4);  mul_3 = mul_4 = None
        unsqueeze: "f32[16384, 64, 32, 1][2048, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(sub, 3);  sub = None
        unsqueeze_1: "f32[16384, 64, 32, 1][2048, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_1, 3);  add_1 = None
        cat: "f32[16384, 64, 32, 2][4096, 64, 2, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze, unsqueeze_1], -1);  unsqueeze = unsqueeze_1 = None
        view_1: "f32[16384, 64, 64][4096, 64, 1]cuda:0" = torch.ops.aten.reshape.default(cat, [16384, 64, 64]);  cat = None
        convert_element_type_1: "bf16[16384, 64, 64][4096, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_1, torch.bfloat16);  view_1 = None

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb11_partial_rope_cat/scripts/capture_torchtitan.py:137 in q_norm_partial_rope, code: return torch.cat([nope, rotate_pairs(rope, cos, sin)], dim=-1)
        cat_1: "bf16[16384, 64, 512][32768, 512, 1]cuda:0" = torch.ops.aten.cat.default([getitem, convert_element_type_1], -1);  getitem = convert_element_type_1 = None
        return (cat_1, primals_1, primals_2, primals_3, rsqrt)
