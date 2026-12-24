# Appendix A · Introduction to PyTorch

> **In one sentence:** PyTorch gives you tensors to hold the numbers, autograd to compute the gradients and ready-made building blocks for networks; put together, they make the short training loop that every later chapter reuses.

| Before | This appendix | Next |
|---|---|---|
| Nothing. Start here if PyTorch is new to you; the book suggests reading it first in that case. | Tensors, computation graphs, automatic gradients, a small network, data loaders, the training loop, saving, and GPUs. | [Chapter 1](1-understanding-llms.md) explains what an LLM is; chapter 2 starts feeding one with text. |

## The story of the appendix

### A.1 · What PyTorch is

PyTorch is three tools in one package:
- **a tensor library:** NumPy-style arrays that can also run on a GPU;
- **autograd:** an engine that computes gradients for you;
- **a deep learning library:** layers, loss functions and optimizers, ready to combine.

Deep learning is the part of machine learning that uses neural networks with many layers. Those layers learn useful features from raw data by themselves, where older methods needed features designed by hand. Installing PyTorch is one command; the pytorch.org site gives the right one for your computer, with or without GPU support.

### A.2 · Tensors

A tensor is a box of numbers with any number of dimensions:
- a **scalar** has none;
- a **vector** has one;
- a **matrix** has two;
- a batch of token embeddings, as in chapter 2, has three: examples × tokens × embedding size.

Every tensor also has a data type. Whole numbers default to 64-bit integers (`torch.int64`). Decimal numbers default to 32-bit floats (`torch.float32`), which are precise enough for deep learning, and half the memory and much faster than 64-bit ones.

A handful of operations come back in every chapter:
- `.shape` reads the dimensions;
- `.reshape()` or `.view()` changes them;
- `.T` transposes a matrix;
- `@` (the same as `.matmul()`) multiplies two matrices.

### A.3 · Models as computation graphs

Each calculation PyTorch runs is recorded as a graph: inputs and weights enter on one side, operations follow one another, and the loss comes out at the other end. The appendix uses the smallest model there is, a single neuron doing logistic regression:
1. multiply the input by a weight and add a bias: z = x1 · w1 + b;
2. squash z between 0 and 1 with the sigmoid: a = σ(z);
3. compare a with the true label using binary cross-entropy: that number is the loss.

![A computation graph: forward pass from left to right, gradients from right to left](../../figures/appA_computation_graph.png)

*The forward pass computes the loss from left to right; the backward pass sends the gradients from right to left, one chain-rule step per operation.*

<!-- viz: autograd -->

### A.4 · Automatic differentiation

Mark a weight with `requires_grad=True` and PyTorch tracks every value that depends on it. When you call `loss.backward()`, autograd walks the graph backwards with the chain rule. It leaves, in each weight's `.grad`, the answer to one question: if this weight grew a little, how much would the loss change? For the neuron above (x1 = 1.1, w1 = 2.2, b = 0, label 1) the book gets −0.0898 for w1 and −0.0817 for b. Both are negative, so raising either weight would lower the loss. You never write a derivative by hand, in this appendix or in the rest of the book.

### A.5 · A multilayer network

A PyTorch model is a class that inherits from `torch.nn.Module`:
- `__init__` creates the layers;
- `forward` says how data flows through them.

The appendix's network chains Linear(50 → 30), ReLU, Linear(30 → 20), ReLU and Linear(20 → 3) inside `nn.Sequential`. Counting every weight and bias gives (50·30 + 30) + (30·20 + 20) + (20·3 + 3) = **2,213** trainable parameters.

The network returns **logits**, raw scores that are not yet probabilities. Softmax would turn them into probabilities, but PyTorch's loss functions take the logits directly, which is more accurate numerically. When you only want predictions, wrap the call in `torch.no_grad()` so no graph is built and no memory is wasted.

### A.6 · Data loaders

Two classes split the data work:
- a **`Dataset`** answers two questions: how to fetch example number i (`__getitem__`), and how many examples there are (`__len__`);
- a **`DataLoader`** wraps the dataset. It shuffles the examples, groups them into batches and can prepare batches in parallel worker processes.

The toy data has five training examples of two features each, labelled 0, 0, 0, 1, 1. With `batch_size=2` and `drop_last=True`, an epoch gives two batches: the fifth example is dropped, so no batch is smaller than the others. A smaller last batch can make a training step noisy.

### A.7 · A typical training loop

The loop has the same five steps from here to chapter 7. For every batch of every epoch:
1. run the model to get logits;
2. compute the loss with `cross_entropy`;
3. clear the old gradients with `optimizer.zero_grad()`;
4. compute new gradients with `loss.backward()`;
5. move every weight a small step against its gradient with `optimizer.step()`.

`model.train()` and `model.eval()` switch layers such as dropout between their training and testing behaviour. The toy network uses plain SGD with a learning rate of 0.5. After three epochs it classifies all five training examples correctly, an accuracy of 1.0.

![The PyTorch training loop: five lines, repeated](../../figures/appA_training_loop.png)

*Forward, loss, zero the gradients, backward, step. Chapters 5, 6 and 7 reuse this loop and only change the model, the data and the loss.*

### A.8 · Saving and loading models

To save, call `torch.save(model.state_dict(), "model.pth")`. This writes every weight, keyed by layer name. To load, first build the same architecture, then call `model.load_state_dict(torch.load("model.pth"))`. The file holds numbers only, not code, so the class definition must exist when you load.

### A.9 · Training on GPUs

To use a GPU:
- choose a device: `"cuda"` when a GPU is available, `"mps"` on Apple silicon, `"cpu"` otherwise;
- move both the model and every batch to it with `.to(device)`.

Tensors on different devices cannot be combined; trying raises an error.

With several GPUs, **DistributedDataParallel** (DDP) trains in parallel:
- every GPU holds a full copy of the model;
- a `DistributedSampler` hands each GPU a different share of the data;
- after each backward pass the gradients are averaged across GPUs, so all copies stay identical.

The book runs this as a script rather than in a notebook, because DDP starts one process per GPU.

## The appendix in one picture

```mermaid
flowchart LR
  a["Tensors hold the numbers"] --> b["The graph records each operation"] --> c["Autograd computes the gradients"] --> d["nn.Module holds the layers"] --> e["DataLoader serves batches"] --> f["The loop: forward, loss, backward, step"]
```

## Numbers to remember

| Number | What it is |
|---|---|
| 3 | parts of PyTorch: tensor library, autograd, deep learning library |
| 2,213 | trainable parameters in the 50 → 30 → 20 → 3 network |
| −0.0898 and −0.0817 | gradients of the loss for w1 and b in the one-neuron example |
| 5 × 2 | the toy training set: five examples, two features each |
| 2 | batches per epoch with `batch_size=2` and `drop_last=True` |
| 0.5 and 3 | SGD learning rate and number of epochs; training accuracy reaches 1.0 |
| 32 bits | the default floating-point type, `torch.float32` |

## Easy to get wrong

- **Forgetting `optimizer.zero_grad()`.** PyTorch adds new gradients to the old ones, so every step would use the sum of all the gradients so far.
- **Applying softmax before `cross_entropy`.** The loss already contains a log-softmax: give it logits.
- **Model on the GPU, data on the CPU** (or the reverse). PyTorch raises an error that names two devices.
- **Evaluating in training mode.** Without `model.eval()`, dropout stays on and results change from run to run. Without `torch.no_grad()`, memory fills up with graphs nobody will use.
- **`view` on a tensor whose memory is not contiguous,** for example right after a transpose. It fails; `reshape` copies when it has to, and `.contiguous().view()` works too.
- **Saving the whole model object instead of its `state_dict`.** It ties the file to your exact code layout; the state dict is the portable choice.

## Check yourself

<details><summary>What are the three parts of PyTorch?</summary>

A tensor library that can run on GPUs, autograd for automatic gradients, and a deep learning library of layers, losses and optimizers.

</details>

<details><summary>Why does the network return logits rather than probabilities?</summary>

The loss functions take logits and apply log-softmax internally, which is more accurate numerically than taking the log of probabilities you computed yourself. Apply softmax only when you need actual probabilities, for example to show them.

</details>

<details><summary>Five examples, <code>batch_size=2</code>, <code>drop_last=True</code>: how many batches per epoch?</summary>

Two. The fifth example would form a batch of one, which `drop_last=True` drops.

</details>

<details><summary>Where does 2,213 come from?</summary>

Each linear layer has inputs × outputs weights plus one bias per output: 50·30 + 30 = 1,530, then 30·20 + 20 = 620, then 20·3 + 3 = 63. The total is 2,213.

</details>

<details><summary>What does a negative gradient for a weight tell you?</summary>

That increasing the weight slightly would decrease the loss. The optimizer therefore increases it: a step always goes against the gradient.

</details>

## Go further

- **Run it:** [notebook 00_pytorch_primer](../../notebooks/00_pytorch_primer.ipynb) builds each piece step by step, with predictions to make and bugs to find.
- **Read:** [PyTorch, Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html), the official tutorial.
- **Build:** [micrograd](https://github.com/karpathy/micrograd), autograd in about 100 lines, to see how `backward()` works inside.
- **Next:** [Chapter 1 · Understanding large language models](1-understanding-llms.md)
