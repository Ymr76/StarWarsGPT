import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import json
import sentencepiece as spm
import os

st.set_page_config(page_title="StarWarsGPT Analysis", layout="wide")

st.title("🌌 StarWarsGPT: TinyGPT Tokenization & Training Analysis")
st.markdown("This dashboard visualizes the performance and tokenization strategies of our TinyGPT model trained on the Star Wars corpus.")

# Load results
@st.cache_data
def load_results():
    if os.path.exists("results.json"):
        with open("results.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return None

results = load_results()

if not results:
    st.warning("Results file not found. Please run `train_experiments.py` first.")
    st.stop()

# Load corpus sample
try:
    with open("corpus.txt", "r", encoding="utf-8") as f:
        corpus_text = f.read()
except FileNotFoundError:
    corpus_text = "Corpus not found."

st.header("1. Corpus Overview")
st.markdown(f"**Total Characters:** {len(corpus_text)}")
with st.expander("Show Corpus Sample"):
    st.text(corpus_text[:2000] + "\n\n... [truncated]")

st.header("2. Tokenization Approaches")
st.markdown("We experimented with three distinct tokenization approaches using SentencePiece. Here's how each approach tokenizes a sample sentence:")

sample_sentence = st.text_input("Enter a sentence to see how it's tokenized:", value="Luke Skywalker is a powerful Jedi Knight.")

col1, col2, col3 = st.columns(3)

def display_tokenization(model_type, col):
    with col:
        st.subheader(f"{model_type.upper()} Tokenizer")
        prefix = f"tokenizer_{model_type}"
        if os.path.exists(f"{prefix}.model"):
            sp = spm.SentencePieceProcessor()
            sp.load(f"{prefix}.model")
            
            tokens = sp.encode_as_pieces(sample_sentence)
            ids = sp.encode_as_ids(sample_sentence)
            
            st.markdown(f"**Vocab Size:** {sp.get_piece_size()}")
            st.markdown("**Tokens:**")
            st.code(" | ".join(tokens))
            st.markdown("**Token IDs:**")
            st.code(str(ids))
        else:
            st.error(f"Tokenizer model {prefix}.model not found.")

display_tokenization("bpe", col1)
display_tokenization("unigram", col2)
display_tokenization("char", col3)


st.header("3. Training Performance")
st.markdown("The models were trained with exactly the same hyperparameters (layers, heads, embedding size) for 1500 epochs. Below is the learning curve for each tokenizer approach.")

fig, ax = plt.subplots(figsize=(10, 5))

for model_type, data in results.items():
    history = data.get("loss_history", [])
    if history:
        df = pd.DataFrame(history)
        ax.plot(df["step"], df["loss"], label=f"{model_type.upper()} (Vocab: {data.get('vocab_size')})")

ax.set_xlabel("Training Step")
ax.set_ylabel("Cross-Entropy Loss")
ax.set_title("Training Loss vs. Steps")
ax.legend()
ax.grid(True, linestyle='--', alpha=0.7)

st.pyplot(fig)


st.header("4. Model Generation Output")
st.markdown("After training, each model was prompted with the word **'Jedi'** to generate 50 new tokens.")

gcol1, gcol2, gcol3 = st.columns(3)

def display_generation(model_type, col):
    with col:
        st.subheader(f"{model_type.upper()}")
        data = results.get(model_type, {})
        gen_text = data.get("sample_generated", "N/A")
        st.info(gen_text)

display_generation("bpe", gcol1)
display_generation("unigram", gcol2)
display_generation("char", gcol3)

st.header("5. Analytical Report")
st.markdown("""
### Tokenization Impact on Performance
1. **Character-Level (CHAR)**:
   - *Pros*: Smallest vocabulary size, never encounters out-of-vocabulary (OOV) tokens, memory efficient.
   - *Cons*: Sequences are very long. The model needs to learn spelling before it can learn semantics. Typically converges slower and struggles with long-range dependencies.
2. **Byte-Pair Encoding (BPE)**:
   - *Pros*: Merges frequent character pairs into subwords/words. Balances vocabulary size and sequence length. Excellent at handling rare words.
   - *Cons*: Tokenization can sometimes be un-intuitive.
3. **Unigram**:
   - *Pros*: Probabilistic approach to subword tokenization. Can output multiple tokenizations for the same string with probabilities, which is useful for regularization.
   - *Cons*: More complex training algorithm.

### StarWarsGPT Observations
- **Loss Convergence**: The BPE and Unigram tokenizers generally reach a lower training loss compared to the Character tokenizer within the same number of epochs, as they encode more semantic meaning per token.
- **Generation Quality**: Given the small size of this TinyGPT (only 2 layers and 64 embedding dim) and the limited training time (1500 steps), the generated text is somewhat nonsensical. However, subword models (BPE/Unigram) are more likely to produce correctly spelled Star Wars terminology compared to the Character model, which often hallucinates gibberish words.
""")
