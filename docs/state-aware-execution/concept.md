# State-Aware Execution

**Working name:** provisional; intended to give the idea a name for discussion, not to claim a new algorithm.

**Status:** theory only. No implementation or performance claims.

## Core idea

Carry facts about values alongside the dependency structure of a model, then use those facts to avoid computations whose contributions are already known.

An emitter would not merely translate an operator into arithmetic. It could also consume facts such as:

- An input is a known constant.
- An entire channel or block is zero.
- A value is known to be nonpositive.
- A particular contribution is therefore unnecessary for this execution.

“Awareness” means explicit dependency information and facts available to the compiler or runtime—not independent values communicating with every other value.

The goal is **not to predict the model’s answer, but to avoid computing parts of the answer that are already settled**.

Related established concepts include constant propagation, partial evaluation, abstract interpretation, and sparse execution. The proposed direction combines richer facts about an execution with kernels that can exploit those facts.

## 1. First problem: prove which work is unnecessary

Detecting a zero is not sufficient. We need an operator-specific rule proving what that zero allows us to omit without changing the result.

For inputs $X=0$, $Y=1$, and $Z=2$, a linear-layer output is:

$$
o_j = w_{jX}X + w_{jY}Y + w_{jZ}Z + b_j
$$

Knowing $X=0$ simplifies this to:

$$
o_j = w_{jY} + 2w_{jZ} + b_j
$$

This removes X’s multiplication and its contribution to the sum. It does **not** imply that:

- An output at X’s corresponding position is zero.
- The other outputs are known without considering the weights and bias.
- X’s coordinate can be removed from the logical shape of the operation.

This is a conditional simplification for an execution where X is known to be zero, not proof that the model never depends on X.

### Zero is not absence

Consider a mean:

$$
\operatorname{mean}(0,1,2)=1
$$

but:

$$
\operatorname{mean}(1,2)=1.5
$$

Skipping the addition of zero is valid. Removing that element from the population is not.

A sparse representation can omit storing an explicit zero while preserving its logical position and the original dimensions. That differs from deleting an argument or changing the operation’s domain.

**First requirement:** define the simplification rule for each supported operator, including which dimensions, counts, dependencies, and contributions must remain.

## 2. Second problem: determine when facts become available

A fixed model without stochastic operations already defines a deterministic mapping. Determinism alone does not reveal the result without performing the computation.

| When a fact is known | What it can enable |
| --- | --- |
| At model compilation: constant inputs or zero weights | Constant folding and removal of provably unnecessary operations |
| Before processing an input: known dimensions or guaranteed structure | Specialized kernels for that input class |
| During execution: an activation becomes zero | Runtime skipping, if discovering and exploiting the fact costs less than the work saved |

The runtime case is the main extension beyond ordinary constant folding: facts discovered during one operation influence how subsequent operations execute.

However, a subsequent kernel cannot use the fact that an activation is zero until something establishes it. Discovering that fact may itself require computation or memory access.

**Second requirement:** identify the source and lifetime of each fact, and account for the cost of discovering it. Facts about one input must not silently carry over to a different input.

## 3. Third problem: represent and propagate awareness

Track compact facts along the existing dependency graph rather than introducing all-to-all communication among values.

For example:

> This entire input channel is zero. Every convolution contribution from that channel can be omitted. Output bias and contributions from other channels remain.

Each operator needs rules for propagating, transforming, or invalidating those facts:

| Operator | Example inference |
| --- | --- |
| ReLU | A known nonpositive input produces zero, subject to the numerical contract |
| Multiplication | A zero operand can eliminate a product under appropriate numerical assumptions |
| Addition | A zero operand can be omitted; the other operand remains |
| Sigmoid | A zero input becomes $0.5$, so zero-ness does not propagate |
| Convolution | Zero inputs eliminate individual contributions, not necessarily complete outputs |

Unknown facts must remain unknown. Assuming a value is zero without proof turns equivalent execution into an approximation.

Facts also need a granularity: individual elements, blocks, channels, or entire tensors. Finer-grained knowledge can expose more opportunities but costs more to represent and exploit.

**Third requirement:** choose a compact representation with conservative propagation rules. A fact must remain valid everywhere it is used.

### Numerical equivalence needs an explicit contract

Mathematical identities do not always preserve floating-point behavior. For example, $0\times\infty$ produces NaN rather than zero. Signed zero and changes in accumulation order can also matter.

We must decide whether the intended guarantee is:

- Bit-for-bit equivalence under specified execution semantics; or
- Mathematical equivalence with an explicit floating-point tolerance and assumptions about supported values.

Skipping a zero contribution must satisfy the chosen contract, not merely look correct over ordinary real numbers.

## 4. Fourth problem: turn omitted mathematics into omitted instructions

Knowing that work is unnecessary does not automatically make execution faster.

A dense kernel that multiplies by a zero mask may still perform all the original arithmetic, plus mask handling. Checking every scalar individually can introduce branches, indexing overhead, and GPU divergence.

The necessary performance condition is:

$$
T_{\text{discover facts}} + T_{\text{track facts}} + T_{\text{remaining execution}}
< T_{\text{original execution}}
$$

Whole zero channels or suitably aligned blocks are a stronger starting point than scattered individual zeros. They can eliminate substantial contiguous work without requiring a decision for every multiplication.

Whether they actually help depends on how often such regions occur, how expensive their detection is, and how the hardware executes the remaining work.

**Fourth requirement:** use an execution strategy that genuinely avoids instructions or memory traffic, and demonstrate that the savings exceed all added overhead.

## Relationship to Halide and emitters

Halide can already exploit many compile-time facts. Merely adding another emitter does not create knowledge that is unavailable to the existing computation.

The additional mechanism would be:

1. A way to represent facts not already exploited by the ordinary pipeline.
2. Valid rules for carrying those facts across operator boundaries.
3. Specialized execution paths or schedules that benefit from them.

An emitter is one place to express these rules and generate the corresponding computation. The overall mechanism may also require graph-level analysis or runtime metadata; it is not necessarily confined to a single emitter.

### An unused emitter is not automatically harmless

A genuinely isolated, unselected emitter should leave the existing execution path unchanged. However, “never called” protects against its execution effects, not compilation failures, static initialization effects, or changes to operator registration and selection.

The relevant safety property is that introducing the emitter does not alter how existing models build or execute unless it is explicitly selected.

## First theoretical target

Start with one narrowly defined case:

> A fixed-weight convolution receiving a provably zero input channel or block. Preserve the original dimensions and bias; omit only the contributions proved to vanish.

Resolve the questions in this order:

1. **Equivalence:** exactly which contributions can be omitted, under which numerical assumptions?
2. **Knowledge:** how and when is the zero region established?
3. **Representation:** how does the consumer receive that fact without losing logical coordinates or dimensions?
4. **Execution:** what actual work can the kernel avoid?
5. **Economics:** under what sparsity and granularity conditions do the savings exceed the overhead?

Only after those questions are answered should the idea expand to more operators or more general facts.

The first milestone is therefore not a general “aware model.” It is a sound, narrowly scoped rule connecting **a known fact → a valid simplification → genuinely avoided work**.
