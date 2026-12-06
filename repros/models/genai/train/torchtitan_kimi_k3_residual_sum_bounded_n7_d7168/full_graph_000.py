class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "Sym(s57)", primals_2: "bf16[16384, s57, 7168][7168*s57, 7168, 1]cuda:0", primals_3: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0", primals_4: "bf16[16384, 7168][7168, 1]cuda:0"):
        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb9_ask07c_bounded/scripts/capture_torchtitan.py:111 in residual_weighted_sum_bounded, code: torch._check(stack.size(1) <= 8)
        le: "Sym(s57 <= 8)" = primals_1 <= 8
        _assert_scalar = torch.ops.aten._assert_scalar.default(le, "Runtime assertion failed for expression s57 <= 8 on node 'le'");  le = _assert_scalar = None

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb9_ask07c_bounded/scripts/capture_torchtitan.py:105 in residual_weighted_sum, code: probs = torch.softmax(scores, dim=-1)
        amax: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.amax.default(primals_3, [-1], True)
        sub: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0" = torch.ops.aten.sub.Tensor(primals_3, amax)
        exp: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0" = torch.ops.aten.exp.default(sub);  sub = None
        sum_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div: "f32[16384, s57 + 1][s57 + 1, 1]cuda:0" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = None

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb9_ask07c_bounded/scripts/capture_torchtitan.py:106 in residual_weighted_sum, code: out = (probs[:, :-1, None] * stack.float()).sum(dim=1) + probs[:, -1:] * partial.float()
        slice_1: "f32[16384, s57][s57 + 1, 1]cuda:0" = torch.ops.aten.slice.Tensor(div, 1, 0, -1)
        unsqueeze: "f32[16384, s57, 1][s57 + 1, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_1, 2);  slice_1 = None
        convert_element_type: "f32[16384, s57, 7168][7168*s57, 7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_2, torch.float32)
        mul_2: "f32[16384, s57, 7168][7168*s57, 7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(unsqueeze, convert_element_type);  unsqueeze = convert_element_type = None
        sum_2: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_2, [1]);  mul_2 = None
        slice_2: "f32[16384, 1][s57 + 1, 1]cuda:0" = torch.ops.aten.slice.Tensor(div, 1, -1, 9223372036854775807);  div = None
        convert_element_type_1: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_4, torch.float32)
        mul_3: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_2, convert_element_type_1);  slice_2 = convert_element_type_1 = None
        add: "f32[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_2, mul_3);  sum_2 = mul_3 = None

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb9_ask07c_bounded/scripts/capture_torchtitan.py:107 in residual_weighted_sum, code: return out.to(stack.dtype)
        convert_element_type_2: "bf16[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add, torch.bfloat16);  add = None
        return (convert_element_type_2, primals_2, primals_3, primals_4, amax, sum_1, primals_1)
