import math
import torch
import torch.nn as nn


class SelfAttentionModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.dropout = nn.Dropout(0.3)
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size, embedding_dim=128, padding_idx=0
        )

        self.query = nn.Linear(in_features=128, out_features=128)
        self.key = nn.Linear(in_features=128, out_features=128)
        self.value = nn.Linear(in_features=128, out_features=128)

        self.fc = nn.Linear(in_features=128, out_features=2)

    def forward(self, x):
        mask = (x != 0).unsqueeze(1)

        x = self.embedding(x)
        x = self.dropout(x)

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(128)
        attention_scores = attention_scores.masked_fill(~mask, float("-inf"))
        attention_weights = torch.softmax(attention_scores, dim=-1)

        shared_payload = torch.matmul(attention_weights, V)
        sentence_representation = shared_payload.mean(dim=1)
        sentence_representation = self.dropout(sentence_representation)

        logits = self.fc(sentence_representation)

        # print(f"Embedding shape: {x.shape}")
        # print(f"Query shape: {Q.shape}")
        # print(f"Key shape: {K.shape}")
        # print(f"Value shape: {V.shape}")
        # print(f"Attention scores shape: {attention_scores.shape}")
        # print(f"Attention weights shape: {attention_weights.shape}")
        # print(f"Shared payload shape before mean: {shared_payload.shape}")
        # print(
        #     f"Sentence representation shape after mean: {sentence_representation.shape}"
        # )
        # print(f"Logits shape: {logits.shape}")

        return logits


# input = torch.randint(0, 1000, (5, 10))

# model = SelfAttentionModel(vocab_size=10000)

# logits = model(input)
# print("Logits: ", logits)
