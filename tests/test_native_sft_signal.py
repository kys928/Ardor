import json
from pathlib import Path

import pytest
import torch

from Cerebrum.Cortex import neural_plasticity_training as trainer
from Cerebrum.Cortex.prefrontal_cortex import ArdorCore


TOKENIZER = Path(__file__).resolve().parents[1] / "Cerebrum/ProjectTokenizer/ardor_tokenizer/tokenizer_v9.json"


def load_rows(tmp_path, rows, context=128):
    path = tmp_path / "sft.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return trainer.SFTExampleDataset(path, TOKENIZER, seq_len=context)


@pytest.mark.parametrize("system", ["", "Answer in one word."])
def test_sft_uses_the_runtime_prefix_and_supervises_the_end_of_turn(tmp_path, system):
    prompt = "What color is a clear daytime sky?"
    dataset = load_rows(tmp_path, [{"prompt": prompt, "response": "Blue", "system": system}])
    tok = dataset.tok
    core = ArdorCore.__new__(ArdorCore)
    core.tokenizer, core.chat_turns, core.max_chat_turns = tok, [], 12
    prefix = tok.encode(core._build_chat_prompt(system, prompt)).ids[:-1]
    inputs, labels = dataset[0]
    assert inputs[:len(prefix)].tolist() == prefix
    assert prefix[-1] == tok.token_to_id("<|assistant|>")
    assert torch.all(labels[:len(prefix) - 1] == -100)
    target = labels[labels != -100].tolist()
    assert tok.decode(target, skip_special_tokens=True).strip() == "Blue"
    assert target[-1] == tok.token_to_id("<|eot|>")


def test_clipping_long_input_keeps_the_answer_and_trims_batch_padding(tmp_path):
    long_row = {"prompt": "Long context. " * 100 + "What color is the sky?", "response": "Blue"}
    dataset = load_rows(tmp_path, [long_row], context=24)
    inputs, labels = dataset[0]
    assert inputs[labels.ne(-100).nonzero()[0]].item() == dataset.sp["assistant_id"]
    assert dataset.tok.decode(labels[labels != -100].tolist()).strip() == "Blue"
    assert labels[-1].item() == dataset.sp["eot_id"]

    short_rows = [{"prompt": "What color is the sky?", "response": "Blue"}, {"prompt": "Say hi.", "response": "Hi"}]
    short_dataset = load_rows(tmp_path, short_rows)
    x, y = trainer.collate_sft([short_dataset[0], short_dataset[1]])
    assert x.shape == y.shape and x.shape[1] < short_dataset.seq_len
    assert y[:, -1].eq(short_dataset.sp["eot_id"]).any()
    assert y.ne(-100).sum().item() == sum(short_dataset[i][1].ne(-100).sum().item() for i in range(2))


def test_invalid_or_overlong_answer_fails_before_training(tmp_path):
    with pytest.raises(ValueError, match=r"sft\.jsonl:1: SFT response does not fit"):
        load_rows(tmp_path, [{"prompt": "Explain briefly.", "response": "Too long. " * 100}], context=32)
    with pytest.raises(ValueError, match=r"sft\.jsonl:1: SFT requires a nonempty prompt and response"):
        load_rows(tmp_path, [{"prompt": "Explain briefly.", "response": "   "}])


def test_masked_prompt_and_padding_do_not_create_repeated_target_ngrams():
    logits = torch.zeros(1, 13, 8, requires_grad=True)
    targets = torch.tensor([[-100] * 4 + [2, 3, 4] + [-100] * 6])
    assert trainer.repeated_ngram_unlikelihood_loss(logits, targets, ngram=2).item() == 0
    targets[:, 7:9] = torch.tensor([2, 3])
    loss = trainer.repeated_ngram_unlikelihood_loss(logits, targets, ngram=2)
    assert loss.item() == pytest.approx(-torch.log1p(torch.tensor(-1 / 8)).item())
    loss.backward()
    assert logits.grad[0, 8, 3] > 0
    assert logits.grad[0, :8].count_nonzero() == 0


def test_sft_warm_start_uses_parent_weights_and_resumes_its_own_progress():
    parent = torch.nn.Linear(2, 2)
    parent_optimizer = torch.optim.AdamW(parent.parameters())
    parent(torch.ones(1, 2)).sum().backward()
    parent_optimizer.step()
    checkpoint = {"model": parent.state_dict(), "optimizer": parent_optimizer.state_dict()}
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    previous_stage = {"stage": "lm_base", "step": 2000, "tokens_seen": 3_000_000_000, "best_val": 4.2}
    assert trainer.restore_training_state(model, optimizer, checkpoint, previous_stage, "sft") == (0, 0, float("inf"))
    assert not optimizer.state
    torch.testing.assert_close(model.weight, parent.weight)

    sft = {"stage": "sft", "step": 25, "tokens_seen": 1024, "best_val": 2.4}
    assert trainer.restore_training_state(model, optimizer, checkpoint, sft, "sft") == (25, 1024, 2.4)
    assert optimizer.state
