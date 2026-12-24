# %% [markdown]
# # 00 · PyTorch in one sitting (Appendix A)
# *Study notebook for* Build a Large Language Model (From Scratch) *by Sebastian Raschka*
#
# ![roadmap](../figures/roadmap_appA.png)
#
# | | |
# |---|---|
# | **Book** | Appendix A (sections A.1–A.9) |
# | **Summary** | [the chapter as one story](../docs/summaries/A-pytorch.md), also on [the illustrated scroll](https://rouaaguesmi1.github.io/undrestanding-llms/book.html#ch-A) |
# | **Video** | Raschka's free course, video 1 "Set up your code environment" ([playlist](https://www.youtube.com/playlist?list=PLTKMiZHVd_2IIEsoJrWACkIxLRdfMlw11)) |
# | **Time** | ~40 min, runs in seconds on any laptop |
# | **Why first?** | Every later chapter is "tensors + autograd + training loop" at a bigger scale |
#
# ## TL;DR
# 1. A **tensor** is an n-dimensional array (NumPy-like) that can live on a GPU. Almost every bug is a **shape** bug.
# 2. **Autograd** records every operation you do on tensors, so `loss.backward()` can compute how every weight should change.
# 3. A model is an `nn.Module`: layers in `__init__`, the computation in `forward`.
# 4. `Dataset` + `DataLoader` serve the data in shuffled mini-batches.
# 5. The **training loop** is always the same five lines: forward → loss → zero_grad → backward → step.
#
# ## The idea in plain words
# Think of a tensor as a spreadsheet that can have any number of dimensions. Autograd is like a
# tape recorder: while you compute, it writes down every step; when you call `backward()` it plays
# the tape in reverse and tells each weight "nudge yourself this way to make the loss smaller".
#
# ## You will be able to…
# - [ ] predict the shape of any matrix product before running it
# - [ ] explain what `requires_grad`, `.backward()` and `.grad` do
# - [ ] write a small `nn.Module`, a `Dataset`, and a full training loop from memory

# %%
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "llm_from_scratch").is_dir())
sys.path.insert(0, str(ROOT))

import torch
print("PyTorch", torch.__version__, "| CUDA available:", torch.cuda.is_available())

# %% [markdown]
# ## 1 · Tensors: everything is an array with a shape
# Rank 0 = scalar, rank 1 = vector, rank 2 = matrix, rank 3+ = "tensor". In this book you will mostly
# see rank-3 tensors shaped **(batch, tokens, embedding_dim)**.

# %%
scalar = torch.tensor(1)
vector = torch.tensor([1, 2, 3])
matrix = torch.tensor([[1, 2], [3, 4]])
cube = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
for name, t in [("scalar", scalar), ("vector", vector), ("matrix", matrix), ("3D", cube)]:
    print(f"{name:7s} ndim={t.ndim}  shape={tuple(t.shape)}  dtype={t.dtype}")

print(torch.tensor([1.0, 2.0]).dtype, "<- Python floats become float32 (the default for weights)")

# %% [markdown]
# Integers become `int64` (token IDs will be int64); floats become `float32`: 32-bit precision is
# plenty for deep learning and half the memory of float64. Convert with `.to(torch.float32)`.
#
# ### 🔮 Predict before you run
# What are the shapes of `a @ b`, `c @ d` and `c @ d.transpose(1, 2)`? Write your answers down, then run the cell.

# %%
a, b = torch.rand(2, 3), torch.rand(3, 4)
c, d = torch.rand(8, 5, 16), torch.rand(8, 5, 16)
print((a @ b).shape)                    # (2, 3) @ (3, 4): inner dims match
try:
    print((c @ d).shape)
except RuntimeError as err:
    print("c @ d fails:", str(err)[:70], "...")
print((c @ d.transpose(1, 2)).shape)    # batch of 8 (5x16)@(16x5) products: this IS attention's score shape

# %% [markdown]
# **Rule:** `@` multiplies the last two dimensions `(n, k) @ (k, m) -> (n, m)` and treats every
# dimension before them as a batch. `.view`/`.reshape` change the shape without changing the
# numbers; `.T` / `.transpose(i, j)` swap dimensions.

# %%
t = torch.arange(6)
print(t.view(2, 3))
print(t.view(2, 3).T)
print(t.view(3, -1).shape, "<- -1 means 'figure it out'")

# %% [markdown]
# ## 2 · Autograd: the chain rule, automated
# ![computation graph](../figures/appA_computation_graph.png)
#
# A single "neuron" doing logistic regression: `z = x1*w1 + b`, `a = sigmoid(z)`, loss = binary
# cross-entropy. We mark the weights with `requires_grad=True` so PyTorch records the graph.

# %%
import torch.nn.functional as F

y = torch.tensor([1.0])                              # true label
x1 = torch.tensor([1.1])                             # input feature
w1 = torch.tensor([2.2], requires_grad=True)         # weight
b = torch.tensor([0.0], requires_grad=True)          # bias
z = x1 * w1 + b
a = torch.sigmoid(z)
loss = F.binary_cross_entropy(a, y)

grad_w1, grad_b = torch.autograd.grad(loss, (w1, b), retain_graph=True)  # the manual way
print("manual:  ", grad_w1, grad_b)
loss.backward()                                                           # the usual way
print("backward:", w1.grad, b.grad)

# %% [markdown]
# Both print `-0.0898` and `-0.0817`. The gradient is negative: increasing `w1` would *decrease* the
# loss, so the optimizer will increase it (it steps *against* the gradient).
#
# ## 3 · A model is an `nn.Module`

# %%
class NeuralNetwork(torch.nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(num_inputs, 30), torch.nn.ReLU(),   # 1st hidden layer
            torch.nn.Linear(30, 20), torch.nn.ReLU(),           # 2nd hidden layer
            torch.nn.Linear(20, num_outputs),                   # output layer: raw scores = "logits"
        )

    def forward(self, x):
        return self.layers(x)

model = NeuralNetwork(50, 3)
print(model)
print("trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

# %% [markdown]
# ### 🔮 Predict: why 2,213?
# A `Linear(i, o)` has an `o × i` weight matrix plus `o` biases. Do the sum in your head first:
# `50·30+30 = 1,530`, `30·20+20 = 620`, `20·3+3 = 63` → **2,213**. You will do exactly this for
# GPT-2 in chapter 4 (163 million instead of 2 thousand).
#
# Output values are **logits** (any real number). `softmax` turns them into probabilities. Use
# `torch.no_grad()` when you only want predictions: no graph is recorded, which saves memory.

# %%
torch.manual_seed(123)
model = NeuralNetwork(50, 3)
X = torch.rand((1, 50))
with torch.no_grad():
    logits = model(X)
print("logits:", logits)
print("probabilities:", torch.softmax(logits, dim=1), "(sum to 1)")

# %% [markdown]
# ## 4 · Data: `Dataset` says *what* one example is, `DataLoader` says *how* to batch them

# %%
from torch.utils.data import DataLoader, Dataset

X_train = torch.tensor([[-1.2, 3.1], [-0.9, 2.9], [-0.5, 2.6], [2.3, -1.1], [2.7, -1.5]])
y_train = torch.tensor([0, 0, 0, 1, 1])
X_test = torch.tensor([[-0.8, 2.8], [2.6, -1.6]])
y_test = torch.tensor([0, 1])

class ToyDataset(Dataset):
    def __init__(self, X, y):
        self.features, self.labels = X, y

    def __getitem__(self, index):          # one (features, label) pair
        return self.features[index], self.labels[index]

    def __len__(self):
        return self.labels.shape[0]

train_ds, test_ds = ToyDataset(X_train, y_train), ToyDataset(X_test, y_test)
torch.manual_seed(123)
train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0, drop_last=True)
test_loader = DataLoader(test_ds, batch_size=2, shuffle=False, num_workers=0)
for i, (xb, yb) in enumerate(train_loader):
    print(f"batch {i + 1}:", xb.tolist(), yb.tolist())

# %% [markdown]
# 5 examples with `batch_size=2` and `drop_last=True` → 2 batches; the leftover single example is
# dropped (a tiny last batch makes the loss noisy). `shuffle=True` reshuffles every epoch.
#
# ## 5 · The training loop
# ![training loop](../figures/appA_training_loop.png)

# %%
torch.manual_seed(123)
model = NeuralNetwork(num_inputs=2, num_outputs=2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

num_epochs = 3
for epoch in range(num_epochs):
    model.train()
    for batch_idx, (features, labels) in enumerate(train_loader):
        logits = model(features)                    # 1 forward
        loss = F.cross_entropy(logits, labels)      # 2 loss (applies softmax internally)
        optimizer.zero_grad()                       # 3 forget the previous gradients
        loss.backward()                             # 4 compute new gradients
        optimizer.step()                            # 5 update the weights
        print(f"Epoch {epoch + 1}/{num_epochs} | batch {batch_idx + 1} | loss {loss:.2f}")
model.eval()

# %%
def compute_accuracy(model, dataloader):
    model.eval()
    correct, total = 0, 0
    for features, labels in dataloader:
        with torch.no_grad():
            predictions = torch.argmax(model(features), dim=1)
        correct += (predictions == labels).sum().item()
        total += len(labels)
    return correct / total

print("train accuracy:", compute_accuracy(model, train_loader))
print("test accuracy: ", compute_accuracy(model, test_loader))

# %% [markdown]
# ## 6 · Saving and loading
# Save the `state_dict` (a dictionary of weight tensors), not the whole object. Large files go to the
# cache folder outside this repository.

# %%
from llm_from_scratch.paths import CACHE_DIR

CACHE_DIR.mkdir(parents=True, exist_ok=True)
path = CACHE_DIR / "appA_toy_model.pth"
torch.save(model.state_dict(), path)

restored = NeuralNetwork(2, 2)                       # same architecture...
restored.load_state_dict(torch.load(path, weights_only=True))   # ...then the weights
print("same predictions:", torch.equal(restored(X_test), model(X_test)))

# %% [markdown]
# ## 7 · GPUs in one line
# Move the model **and** every batch to the same device with `.to(device)`. Mixing devices raises
# an error. The rest of the code stays identical.

# %%
from llm_from_scratch.paths import get_device

device = get_device(verbose=True)
model = model.to(device)
print(model(X_test.to(device)).device)

# %% [markdown]
# Training on several GPUs (Appendix A.9.3, `DistributedDataParallel`) splits each batch across
# devices and averages the gradients. It needs a script, not a notebook; it is not used in later chapters.
#
# ## 🐛 Bug zoo: run these and recognize the symptoms

# %%
# Bug 1: forgetting optimizer.zero_grad() -> gradients ADD UP across steps
w = torch.tensor([1.0], requires_grad=True)
for step in range(3):
    (w * 2).sum().backward()
    print(f"step {step}: w.grad = {w.grad.item()}  (should be 2.0 every time)")

# Bug 2: wrong dtype for class labels
try:
    F.cross_entropy(torch.rand(2, 3), torch.tensor([0.0, 2.0]))
except RuntimeError as err:
    print("\nfloat labels:", str(err)[:90])
print("fix: labels must be integer class indices, e.g. torch.tensor([0, 2])")

# Bug 3: dropout makes train mode non-deterministic
drop_net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.5))
x = torch.ones(1, 4)
drop_net.train()
print("\ntrain mode, same input twice:", torch.equal(drop_net(x), drop_net(x)))
drop_net.eval()
print("eval mode,  same input twice:", torch.equal(drop_net(x), drop_net(x)))

# %% [markdown]
# ## 🏋️ Exercises (book appendix A)
# **A.1–A.2 · Set up your environment.** Install PyTorch (CPU is enough for this whole repo; on an NVIDIA
# GPU pick the CUDA build at pytorch.org) and check that `import torch` works and which device you get.
#
# **A.3 · How many parameters does `NeuralNetwork(2, 2)` have?** Count by hand first.
# <details><summary>Solution</summary>
#
# `2·30+30 = 90`, `30·20+20 = 620`, `20·2+2 = 42` → **752**. Check: `sum(p.numel() for p in NeuralNetwork(2, 2).parameters())`.
# </details>
#
# **A.4 · When does a GPU beat the CPU?** Time `a @ b` for growing square matrices (`%timeit a @ b`)
# on both devices.
# <details><summary>Solution</summary>
#
# Small matrices are faster on the CPU (moving data and launching GPU kernels has a fixed cost).
# Around a few hundred to a thousand rows the GPU starts winning, and for large matrices it is
# typically 10–100× faster. The exact crossover depends on your hardware: measure it below.
# </details>

# %%
import time

for n in (64, 256, 1024):
    a_cpu, b_cpu = torch.rand(n, n), torch.rand(n, n)
    start = time.perf_counter()
    for _ in range(10):
        a_cpu @ b_cpu
    print(f"{n:5d} x {n:<5d} CPU: {(time.perf_counter() - start) / 10 * 1000:7.2f} ms per product")
# On a CUDA machine, repeat with .to("cuda") and call torch.cuda.synchronize() before stopping the clock.

# %% [markdown]
# ## 🧠 Self-test (answer out loud, then click)
# <details><summary>1. What does <code>loss.backward()</code> compute, and where does it store it?</summary>
# The gradient of the loss with respect to every tensor that has <code>requires_grad=True</code>; stored in each tensor's <code>.grad</code>.</details>
# <details><summary>2. Why <code>optimizer.zero_grad()</code> every step?</summary>
# <code>backward()</code> <i>adds</i> to <code>.grad</code>. Without resetting, old gradients leak into the new update.</details>
# <details><summary>3. Shape of <code>torch.rand(8, 6, 64) @ torch.rand(8, 64, 6)</code>?</summary>
# (8, 6, 6): a batch of 8 products of (6×64)·(64×6).</details>
# <details><summary>4. What is the difference between logits and probabilities?</summary>
# Logits are raw scores (any real number); softmax turns them into probabilities that are positive and sum to 1.</details>
# <details><summary>5. Why <code>model.eval()</code> and <code>torch.no_grad()</code> at evaluation time?</summary>
# <code>eval()</code> switches off dropout (deterministic outputs); <code>no_grad()</code> skips recording the graph (less memory, faster).</details>
#
# For spaced repetition across all chapters: `python study/quiz.py --chapter A`.
#
# ## 🔗 Connect the dots
# - **Chapter 2** builds a `Dataset`/`DataLoader` for text: same pattern as section 4.
# - **Chapter 3** is matrix products on (batch, tokens, dim) tensors: the shape rules of section 1.
# - **Chapter 5** reuses this exact training loop, with a GPT instead of a 3-layer network.
#
# ## 📚 Go deeper
# - [PyTorch "Learn the Basics" tutorial](https://pytorch.org/tutorials/beginner/basics/intro.html)
# - Raschka's free course *Deep Learning Fundamentals* (Lightning AI): units 1–4 cover this appendix in video form
# - [micrograd](https://github.com/karpathy/micrograd) by Andrej Karpathy: autograd in ~100 lines of Python, the best way to *see* backpropagation
