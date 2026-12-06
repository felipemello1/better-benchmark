class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 151936][151936, 1]cuda:0", primals_2: "i64[16384][1]cuda:0"):
        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb4_loss_ce_lp/scripts/capture_torchtitan.py:85 in logprobs_and_entropy, code: logits = pred.float()
        convert_element_type: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32)

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb4_loss_ce_lp/scripts/capture_torchtitan.py:86 in logprobs_and_entropy, code: log_probs = F.log_softmax(logits, dim=-1)
        amax: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.amax.default(convert_element_type, [-1], True)
        sub: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type, amax);  convert_element_type = None
        exp: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.exp.default(sub)
        sum_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(exp, [-1], True);  exp = None
        log: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.log.default(sum_1);  sum_1 = None
        sub_1: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.sub.Tensor(sub, log);  sub = None

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb4_loss_ce_lp/scripts/capture_torchtitan.py:87 in logprobs_and_entropy, code: target_lp = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        unsqueeze: "i64[16384, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(primals_2, -1);  primals_2 = None
        gather: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.gather.default(sub_1, -1, unsqueeze)
        squeeze: "f32[16384][1]cuda:0" = torch.ops.aten.squeeze.dim(gather, -1);  gather = None

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb4_loss_ce_lp/scripts/capture_torchtitan.py:88 in logprobs_and_entropy, code: entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
        exp_1: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.exp.default(sub_1)
        mul: "f32[16384, 151936][151936, 1]cuda:0" = torch.ops.aten.mul.Tensor(exp_1, sub_1);  exp_1 = sub_1 = None
        sum_2: "f32[16384][1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul, [-1]);  mul = None
        neg: "f32[16384][1]cuda:0" = torch.ops.aten.neg.default(sum_2);  sum_2 = None

        # File: /data/users/felipemello/research_with_llms/frameworks_non_training/better-benchmark/.worktrees/bb4_loss_ce_lp/scripts/capture_torchtitan.py:89 in logprobs_and_entropy, code: return target_lp.sum() + 0.01 * entropy.sum()
        sum_3: "f32[][]cuda:0" = torch.ops.aten.sum.default(squeeze);  squeeze = None
        sum_4: "f32[][]cuda:0" = torch.ops.aten.sum.default(neg);  neg = None
        mul_1: "f32[][]cuda:0" = torch.ops.aten.mul.Tensor(sum_4, 0.01);  sum_4 = None
        add: "f32[][]cuda:0" = torch.ops.aten.add.Tensor(sum_3, mul_1);  sum_3 = mul_1 = None
        return (add, primals_1, amax, log, unsqueeze)
