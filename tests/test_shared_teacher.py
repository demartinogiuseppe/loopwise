"""uptrain's teacher shares the student's frozen tensors and still computes the original model."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import uptrain  # noqa: E402


def _build(share: bool):
    argv = ["uptrain", "--smoke", "--lora-r", "4", "--lora-init", "svd", "--hidden-kd", "trajectory"]
    if not share:
        argv.append("--no-share-teacher-weights")
    old, sys.argv = sys.argv, argv
    try:
        args = uptrain.parse()
    finally:
        sys.argv = old
    args.prelude, args.coda, args.core_layers = 2, 2, 2
    return uptrain.build_models(args, device=torch.device("cpu"))


def test_shared_teacher_matches_separate_copy():
    t_shared, s_shared, _ = _build(True)
    t_sep, s_sep, _ = _build(False)
    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        assert torch.allclose(t_shared(x).logits, t_sep(x).logits)
        assert torch.allclose(s_shared(x).logits, s_sep(x).logits)
    # the teacher keeps all original layers and its own config
    assert len(t_shared.model.layers) == t_shared.config.num_hidden_layers == 8
    # prelude/coda/embeddings are the same storage as the student's, nothing is trainable in the teacher
    student_ptrs = {p.data_ptr() for p in s_shared.parameters()}
    shared = [n for n, p in t_shared.named_parameters() if p.data_ptr() in student_ptrs]
    assert any(n.startswith("model.layers.0.") for n in shared)
    assert any(n.startswith("model.layers.7.") for n in shared)
    assert not any(p.requires_grad for p in t_shared.parameters())
