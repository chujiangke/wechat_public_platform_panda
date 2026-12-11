
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel


# ==========================================
# 1. Config
# ==========================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

DATA_PATH = "train.jsonl"
OUTPUT_DIR = "output"

BATCH_SIZE = 2
EPOCHS = 3
LR = 1e-5
MAX_LENGTH = 512

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Device:", DEVICE)


# ==========================================
# 2. Dataset
# ==========================================

class PreferenceDataset(Dataset):

    def __init__(self, path, tokenizer):

        self.data = []

        self.tokenizer = tokenizer

        with open(path, "r", encoding="utf-8") as f:

            for line in f:

                item = json.loads(line)

                self.data.append(item)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        item = self.data[index]

        prompt = item["prompt"]

        chosen = item["chosen"]

        rejected = item["rejected"]

        # 使用 Qwen Chat Template
        def format_text(answer):

            messages = [
                {
                    "role": "user",
                    "content": prompt
                },
                {
                    "role": "assistant",
                    "content": answer
                }
            ]

            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )

        chosen_text = format_text(chosen)

        rejected_text = format_text(rejected)

        return chosen_text, rejected_text


# ==========================================
# 3. Collator
# ==========================================

class PreferenceCollator:

    def __init__(self, tokenizer):

        self.tokenizer = tokenizer

    def __call__(self, batch):

        chosen_texts = [x[0] for x in batch]

        rejected_texts = [x[1] for x in batch]

        # 前半部分 chosen，后半部分 rejected
        texts = chosen_texts + rejected_texts

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        return inputs


# ==========================================
# 4. Reward Model
# ==========================================

class QwenRewardModel(nn.Module):

    def __init__(self, model_name):

        super().__init__()

        # Qwen Backbone
        self.backbone = AutoModel.from_pretrained(
            model_name
        )

        hidden_size = self.backbone.config.hidden_size

        print("Hidden Size:", hidden_size)

        # Reward Head
        self.reward_head = nn.Linear(
            hidden_size,
            1
        )

        # 初始化 Reward Head
        nn.init.normal_(
            self.reward_head.weight,
            mean=0.0,
            std=0.02
        )

        nn.init.zeros_(self.reward_head.bias)

    def forward(self, input_ids, attention_mask):

        # ----------------------------------
        # Qwen Transformer
        # ----------------------------------

        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )

        # 最后一层隐藏状态
        hidden_states = outputs.last_hidden_state

        # [B, T, H]

        # ----------------------------------
        # 取最后一个有效 Token
        # ----------------------------------

        # 兼容右侧 Padding
        last_indices = attention_mask.sum(dim=1) - 1

        batch_indices = torch.arange(
            hidden_states.size(0),
            device=hidden_states.device
        )

        last_hidden = hidden_states[
            batch_indices,
            last_indices
        ]

        # [B, H]

        # ----------------------------------
        # Reward Head
        # ----------------------------------

        reward = self.reward_head(last_hidden)

        # [B, 1]

        return reward.squeeze(-1)


# ==========================================
# 5. Pairwise Loss
# ==========================================

def reward_loss(rewards):

    batch_size = rewards.size(0) // 2

    chosen_reward = rewards[:batch_size]

    rejected_reward = rewards[batch_size:]

    # Bradley-Terry Loss
    loss = -F.logsigmoid(
        chosen_reward - rejected_reward
    ).mean()

    # 训练监控
    accuracy = (
        chosen_reward > rejected_reward
    ).float().mean()

    return loss, accuracy


# ==========================================
# 6. Training
# ==========================================

def train():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    # Dataset
    dataset = PreferenceDataset(
        DATA_PATH,
        tokenizer
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=PreferenceCollator(tokenizer)
    )

    # Model
    model = QwenRewardModel(
        MODEL_NAME
    ).to(DEVICE)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=0.01
    )

    # ----------------------------------
    # Training Loop
    # ----------------------------------

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        total_acc = 0.0

        for step, batch in enumerate(loader):

            input_ids = batch["input_ids"].to(DEVICE)

            attention_mask = batch["attention_mask"].to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            # Qwen Forward
            rewards = model(
                input_ids,
                attention_mask
            )

            # Pairwise Loss
            loss, accuracy = reward_loss(rewards)

            # Backward
            loss.backward()

            # Gradient Clipping
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item()

            total_acc += accuracy.item()

            if step % 10 == 0:

                print(
                    f"Epoch {epoch+1}/{EPOCHS} | "
                    f"Step {step} | "
                    f"Loss {loss.item():.4f} | "
                    f"Acc {accuracy.item():.4f}"
                )

        print(
            f"\nEpoch {epoch+1} "
            f"Loss: {total_loss / len(loader):.4f} "
            f"Acc: {total_acc / len(loader):.4f}"
        )

    # ----------------------------------
    # Save
    # ----------------------------------

    torch.save(
        model.state_dict(),
        os.path.join(OUTPUT_DIR, "reward_model.pt")
    )

    model.backbone.save_pretrained(
        os.path.join(OUTPUT_DIR, "backbone")
    )

    tokenizer.save_pretrained(
        os.path.join(OUTPUT_DIR, "backbone")
    )

    print("Reward Model Saved!")


# ==========================================
# 7. Inference
# ==========================================

def load_reward_model():

    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(OUTPUT_DIR, "backbone")
    )

    model = QwenRewardModel(
        os.path.join(OUTPUT_DIR, "backbone")
    )

    state = torch.load(
        os.path.join(OUTPUT_DIR, "reward_model.pt"),
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)

    model.to(DEVICE)

    model.eval()

    return model, tokenizer


def get_reward(model, tokenizer, prompt, answer):

    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        k: v.to(DEVICE)
        for k, v in inputs.items()
    }

    with torch.no_grad():

        reward = model(**inputs)

    return reward.item()


if __name__ == "__main__":

    train()

    model, tokenizer = load_reward_model()

    prompt = "如何保护个人信息？"

    answer = "使用强密码并开启双重认证。"

    score = get_reward(
        model,
        tokenizer,
        prompt,
        answer
    )

    print("Reward Score:", score)
