class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 151936][151936, 1]cuda:0", primals_2: "i64[16384][1]cuda:0"):
        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb_inductor_cases/scripts/capture_torchtitan.py:77 in cross_entropy_and_logsumexp, code: logits = pred.float()
        convert_element_type: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32)

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb_inductor_cases/scripts/capture_torchtitan.py:78 in cross_entropy_and_logsumexp, code: lse = torch.logsumexp(logits, dim=-1)
        amax: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.amax.default(convert_element_type, [-1], True)
        abs_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.abs.default(amax)
        eq: "b8[16384, 1][1, 1]cuda:0" = torch.ops.aten.eq.Scalar(abs_1, inf);  abs_1 = None
        full_default: "f32[][]cuda:0" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.where.self(eq, full_default, amax);  eq = full_default = amax = None
        squeeze: "f32[16384][1]cuda:0" = torch.ops.aten.squeeze.dims(where, [-1])
        sub: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type, where);  where = None
        exp: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.exp.default(sub);  sub = None
        sum_1: "f32[16384][1]cuda:0" = torch.ops.aten.sum.dim_IntList(exp, [-1]);  exp = None
        log: "f32[16384][1]cuda:0" = torch.ops.aten.log.default(sum_1);  sum_1 = None
        add: "f32[16384][1]cuda:0" = torch.ops.aten.add.Tensor(log, squeeze);  log = squeeze = None

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb_inductor_cases/scripts/capture_torchtitan.py:79 in cross_entropy_and_logsumexp, code: target = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        unsqueeze: "i64[16384, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(primals_2, -1);  primals_2 = None
        gather: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.gather.default(convert_element_type, -1, unsqueeze);  convert_element_type = None
        squeeze_1: "f32[16384][1]cuda:0" = torch.ops.aten.squeeze.dim(gather, -1);  gather = None

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb_inductor_cases/scripts/capture_torchtitan.py:80 in cross_entropy_and_logsumexp, code: return (lse - target).sum() + 1e-4 * lse.square().sum()
        sub_1: "f32[16384][1]cuda:0" = torch.ops.aten.sub.Tensor(add, squeeze_1);  squeeze_1 = None
        sum_2: "f32[][]cuda:0" = torch.ops.aten.sum.default(sub_1);  sub_1 = None
        pow_1: "f32[16384][1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(add, 2)
        sum_3: "f32[][]cuda:0" = torch.ops.aten.sum.default(pow_1);  pow_1 = None
        mul: "f32[][]cuda:0" = torch.ops.aten.mul.Tensor(sum_3, 0.0001);  sum_3 = None
        add_1: "f32[][]cuda:0" = torch.ops.aten.add.Tensor(sum_2, mul);  sum_2 = mul = None
        return (add_1, primals_1, add, unsqueeze)
