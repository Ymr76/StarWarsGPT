import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import sentencepiece as spm
from transformer_blocks import Block

# Hyperparameters
block_size = 16 
embedding_dim = 64
n_heads = 4  
n_layers = 2 
lr = 1e-3 
epochs = 1500  
batch_size = 32

class TinyGPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim) 
        self.position_embedding = nn.Embedding(block_size, embedding_dim) 
        self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)]) 
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size) 

    def forward(self, idx, targets=None):
        B, T = idx.shape 
        tok_emb = self.token_embedding(idx) 
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb  
        x = self.blocks(x) 
        x = self.ln_f(x)
        logits = self.head(x) 
        loss = None
        if targets is not None:
            B, T, C = logits.shape 
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T)) 
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

def get_batch(data, batch_size=16):
    ix = torch.randint(len(data) - block_size, (batch_size,))  
    x = torch.stack([data[i:i+block_size] for i in ix])  
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) 
    return x, y

def train_model(model_type, vocab_size):
    print(f"\n--- Training with {model_type} tokenizer ---")
    prefix = f"tokenizer_{model_type}"
    
    # Train SentencePiece
    # For character mode, vocab_size should be small enough but >= number of unique chars
    spm.SentencePieceTrainer.Train(
        input="corpus.txt",
        model_prefix=prefix,
        vocab_size=vocab_size,     
        model_type=model_type,
        character_coverage=1.0 if model_type == 'char' else 0.995
    )

    sp = spm.SentencePieceProcessor()
    sp.load(f"{prefix}.model")
    
    with open("corpus.txt", "r", encoding="utf-8") as f:
        text = f.read()
        
    ids = sp.encode(text, out_type=int) 
    data = torch.tensor(ids, dtype=torch.long) 
    
    actual_vocab_size = sp.get_piece_size() 
    print(f"Actual Vocab Size: {actual_vocab_size}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = TinyGPT(actual_vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    loss_history = []
    
    data = data.to(device)

    for step in range(epochs):
        xb, yb = get_batch(data, batch_size) 
        logits, loss = model(xb, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if step % 50 == 0:
            loss_history.append({"step": step, "loss": loss.item()})
        if step % 300 == 0:
            print(f"Step {step}, loss={loss.item():.4f}")

    # Generate sample text
    prompt = "Jedi"
    context = torch.tensor([sp.encode(prompt)], dtype=torch.long).to(device)
    # Ensure context is at most block_size
    context = context[:, -block_size:]
    out = model.generate(context, max_new_tokens=50)
    generated_text = sp.decode(out[0].tolist())

    return {
        "model_type": model_type,
        "loss_history": loss_history,
        "sample_generated": generated_text,
        "vocab_size": actual_vocab_size
    }

if __name__ == "__main__":
    experiments = [
        {"type": "bpe", "vocab": 500},
        {"type": "unigram", "vocab": 500},
        {"type": "char", "vocab": 150} # Reduced for character
    ]

    results = {}
    for exp in experiments:
        try:
            res = train_model(exp["type"], exp["vocab"])
            results[exp["type"]] = res
        except Exception as e:
            print(f"Error training {exp['type']}: {e}")

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
        
    print("Experiments completed and results saved to results.json")
