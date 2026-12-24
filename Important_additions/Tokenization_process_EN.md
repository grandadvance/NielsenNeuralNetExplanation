The tokenization process and the first layer (embeddings) work in two sequential phases: first, we build the token vocabulary, and only then do we create and train the neural network itself.

### Phase 1. Training the Tokenizer (Strictly BEFORE Creating the Neural Network)

1. **Take a training corpus** that we will use to build our vocabulary (and later train the network). Let's use:
   ```python
   train_text = "abbEabbY"
   ```

2. **Automatically build a base vocabulary of unique characters from the text:**
   In production models, the initial vocabulary consists of the 256 possible byte values (integers from 0 to 255) rather than alphabet characters. This allows the network to encode virtually any character in any language—or even emojis—without throwing an "unknown token" (`<UNK>`) error.
   For example, in LLaMA, the vocabulary starts out like this:
   ```python
   {0: '<byte 0>', ..., 65: 'A', ..., 97: 'a', ..., 255: '<byte 255>'}
   ```
   Here, each of the 256 bytes gets its own ID, and merged subwords are appended afterward: for instance, `256: 'th'`, `257: 'mzz'`, `258: 'Я'` (composed of two Cyrillic UTF-8 bytes), and so on. In our toy example, we simply collect all unique characters from `train_text` (or a predefined alphabet) and assign them IDs:
   
   ```python
   # Suppose we start with a base set of lowercase English letters (0..25). 
   # While scanning train_text = "abbEabbY", the algorithm discovers two new unique characters: 'E' and 'Y'. 
   # It appends them to the base vocabulary:
   vocab = {0: 'a', 1: 'b', ..., 25: 'z', 26: 'E', 27: 'Y'}
   # And updates the reverse lookup mapping accordingly:
   token_to_id = {'a': 0, 'b': 1, ..., 'z': 25, 'E': 26, 'Y': 27}
   ```

3. **Run BPE (greedy merging of the most frequent adjacent pairs):**
   The algorithm scans `train_text = "abbEabbY"`, counts the frequencies of adjacent token pairs, and merges the most frequent ones into new tokens:
   * The pair `('a', 'b')` appears twice → merge it into a new token `'ab'` and assign it `ID = 28`.
   * The pair `('b', 'b')` appears twice → merge it into a new token `'bb'` and assign it `ID = 29`.
   * The pair `('ab', 'b')` appears twice → merge it into a new token `'abb'` and assign it `ID = 30`.

   Here are the final vocabulary and the `merges` lookup table once BPE finishes:
   ```python
   vocab = {0: 'a', 1: 'b', ..., 25: 'z', 26: 'E', 27: 'Y', 28: 'ab', 29: 'bb', 30: 'abb'}
   token_to_id = {'a': 0, 'b': 1, ..., 'z': 25, 'E': 26, 'Y': 27, 'ab': 28, 'bb': 29, 'abb': 30}
   merges = {(0, 1): 28, (1, 1): 29, (28, 1): 30}
   ```
   Full stop. At this point, the vocabulary size is frozen at V = 31 (indices `0` through `30`). It will never change from here on out.

---

### Phase 2. Network Architecture and Inference (Running New Text)

4. **Instantiate the neural network for a fixed vocabulary size of V = 31:**
   * The input layer has 31 input units (matching the vocabulary size).
   * Suppose the first hidden layer (the embedding dimension) has d = 10 neurons.
   * The embedding matrix E therefore has dimensions 10 × 31 (10 rows by 31 columns). Subsequent layers—such as Attention and feed-forward layers—follow right after (we'll cover those later).

5. **Now, feed a new (unseen) test string into the model:**
   ```python
   test_text = "abaEYbb"
   ```
   The tokenizer sequentially applies the rules from `merges` and splits these 7 characters into **5 tokens**: `['ab', 'a', 'E', 'Y', 'bb']` → yielding the token IDs `28, 0, 26, 27, 29`.

6. **Next, convert these indices into One-Hot vectors of length 31** (30 zeros and a single `1` at the corresponding `ID` index):
   ```text
   'ab' (ID = 28) = [0,...,0,1,0,0]  # 1 at index 28 (29th element)
   'a'  (ID = 0)  = [1,...,0,0,0,0]  # 1 at index 0  (1st element)
   'E'  (ID = 26) = [0,...,1,...,0]  # 1 at index 26 (27th element)
   'Y'  (ID = 27) = [0,...,1,...,0]  # 1 at index 27 (28th element)
   'bb' (ID = 29) = [0,...,0,0,1,0]  # 1 at index 29 (30th element)
   ```

7. **Where exactly do the computational savings come from? (Matrix view in Nielsen's notation):**

#### Stage A. In the first weight matrix $W_1$ (shape $10 \times 31$) — zero savings in multiplications

When we multiply the weight matrix $W_1$ by an input One-Hot column vector $x^{(k)}$ (shape $31 \times 1$), we don't actually multiply by zeros—the runtime simply performs a lookup, grabbing the single **column** at index `ID` from $W_1$:

```math
a^{(k)} = W_1 x^{(k)} \(= \begin{pmatrix} w_{0,0} & \dots & w_{0,28} & \dots & w_{0,30} \\ \vdots & \ddots & \vdots & \ddots & \vdots \\ w_{9,0} & \dots & w_{9,28} & \dots & w_{9,30} \end{pmatrix}_{10 \times 31} \begin{pmatrix} 0 \\ \vdots \\ 1 \\ \vdots \\ 0 \end{pmatrix}_{31 \times 1} = \begin{pmatrix} w_{0,28} \\ \vdots \\ w_{9,28} \end{pmatrix}_{10 \times 1}\)
```

* **Without BPE** (matrix $W_1$ of shape $10 \times 28$): We perform **7 column lookups** of height $10$, because the test string `"abaEYbb"` is split character-by-character into $7$ individual tokens (`'a'`, `'b'`, `'a'`, `'E'`, `'Y'`, `'b'`, `'b'`), and each needs its own embedding column.
  
* **With BPE** (matrix $W_1$ of shape $10 \times 31$): We perform **5 column lookups** of height $10$, because BPE merged frequent character pairs, compressing the exact same string `"abaEYbb"` down to $5$ tokens (`'ab'`, `'a'`, `'E'`, `'Y'`, `'bb'`).

The width of $W_1$ grew by 3 columns, while the number of floating-point multiplications at this layer stayed at $0$.

#### Stage B. In all subsequent layers — this is where the real speedup happens

At the output of the first layer, we get dense column vectors $a^{(k)}$ of shape $10 \times 1$ with no zeros.

**Concrete example for the first token `'ab'` ($ID = 28$):**

* We started with a sparse One-Hot column vector $x^{(1)}$ of height $31$ (with a single `1` at index 28).
* It was multiplied by the weight matrix $W_1$ of shape $10 \times 31$.
* The output is a dense column vector $a^{(1)}$ of height $10$, populated with real-valued weights (pulled directly from column 28 of $W_1$):

```math
\(x^{(1)} = \begin{pmatrix} 0 \\ \vdots \\ 1 \\ \vdots \\ 0 \end{pmatrix}_{31 \times 1} \xrightarrow{\quad W_1 \ (10 \times 31) \quad} a^{(1)} = \begin{pmatrix} 0.15 \\ -0.42 \\ 0.88 \\ 0.03 \\ -0.19 \\ 0.64 \\ -0.71 \\ 0.27 \\ 0.51 \\ -0.08 \end{pmatrix}_{10 \times 1}\)
```

Stacking these dense column vectors horizontally for every token in the sequence gives us the input matrix $H_0$ for the next layer:

* **Without BPE** ($7$ characters $\rightarrow$ $7$ columns): matrix $H_0^{(base)}$ has shape **$10 \times 7$**.
* **With BPE** ($5$ tokens $\rightarrow$ $5$ columns): matrix $H_0^{(bpe)}$ has shape **$10 \times 5$**.

Suppose the next hidden layer has $m = 8$ neurons and a dense weight matrix $W_2$ of shape **$8 \times 10$**. Let's look at the matrix multiplication $Z_2 = W_2 H_0$:

**Without BPE (passing $7$ columns—remember, our test string has 7 characters!—through $W_2$):**

```math
\(Z_2 = \underbrace{\begin{pmatrix} w_{0,0} & \dots & w_{0,9} \\ \vdots & \ddots & \vdots \\ w_{7,0} & \dots & w_{7,9} \end{pmatrix}}_{W_2 \quad (8 \times 10)} \cdot \underbrace{\begin{pmatrix} a_{0}^{(1)} & a_{0}^{(2)} & a_{0}^{(3)} & a_{0}^{(4)} & a_{0}^{(5)} & a_{0}^{(6)} & a_{0}^{(7)} \\ \vdots & \vdots & \vdots & \vdots & \vdots & \vdots & \vdots \\ a_{9}^{(1)} & a_{9}^{(2)} & a_{9}^{(3)} & a_{9}^{(4)} & a_{9}^{(5)} & a_{9}^{(6)} & a_{9}^{(7)} \end{pmatrix}}_{H_0^{(base)} \quad (10 \times 7)} = \underbrace{\begin{pmatrix} z_{0}^{(1)} & \dots & z_{0}^{(7)} \\ \vdots & \ddots & \vdots \\ z_{7}^{(1)} & \dots & z_{7}^{(7)} \end{pmatrix}}_{Z_2 \quad (8 \times 7)}\)
```

**Compute cost:** $8 \times 10 \times 7 = 560$ multiplications.

**With BPE (passing $5$ columns through the exact same matrix $W_2$):**

```math
\(Z_2 = \underbrace{\begin{pmatrix} w_{0,0} & \dots & w_{0,9} \\ \vdots & \ddots & \vdots \\ w_{7,0} & \dots & w_{7,9} \end{pmatrix}}_{W_2 \quad (8 \times 10)} \cdot \underbrace{\begin{pmatrix} a_{0}^{(1)} & a_{0}^{(2)} & a_{0}^{(3)} & a_{0}^{(4)} & a_{0}^{(5)} \\ \vdots & \vdots & \vdots & \vdots & \vdots \\ a_{9}^{(1)} & a_{9}^{(2)} & a_{9}^{(3)} & a_{9}^{(4)} & a_{9}^{(5)} \end{pmatrix}}_{H_0^{(bpe)} \quad (10 \times 5)} = \underbrace{\begin{pmatrix} z_{0}^{(1)} & \dots & z_{0}^{(5)} \\ \vdots & \ddots & \vdots \\ z_{7}^{(1)} & \dots & z_{7}^{(5)} \end{pmatrix}}_{Z_2 \quad (8 \times 5)}\)
```

**Compute cost:** $8 \times 10 \times 5 = 400$ multiplications.

#### Takeaway

1. In the second layer alone, we saved **160 multiplications** (a $\approx 28.6\%$ reduction). In a deep network with dozens of layers, these savings compound at every single layer.
2. In the Self-Attention layer, where $H_0^T H_0$ computes pairwise dot products between every token column, the savings are even more dramatic (**quadratic**): the attention matrix shrinks from $7 \times 7 = 49$ entries down to $5 \times 5 = 25$ entries—nearly cutting the compute in half even on a single short string.
