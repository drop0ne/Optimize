# Optimize 0.1.0 numerical contract

All operations use finite IEEE 754 binary64 inputs, round to nearest, masked
floating-point exceptions and no fast-math. Tests also disable contraction.
An instance handles one vector of n coordinates, 1 through 1,048,576. The
number of successful updates is bounded by 2^53 − 1. Gradients must be in the
same coordinate order as the parameters on every update.

## Settings

| Field | Default | Accepted values |
| --- | --- | --- |
| method | adam | lowercase name below, C uppercase with OPT_ prefix, C++ lowercase Method member |
| lr | 0.001 | positive learning rate |
| beta1 | 0.9 | from 0 inclusive to 1 exclusive |
| beta2 | 0.999 | from 0 inclusive to 1 exclusive |
| eps | 1e−8 | positive number added outside the square root |
| decay | 0 | nonnegative, zero outside adamw, lr × decay at most 1 |
| clip | 0 | nonnegative global L2 norm limit, zero disables clipping |

All fields must be valid even when a method leaves them unused. Python's
constructor takes n followed by these settings in table order. C and C++
configuration records use the same order.

## A single step

Initialize the count t to zero and both vectors m and v to zero. For each
attempt propose t + 1 as the new count k. When clipping is enabled and the
input gradient norm exceeds the limit, replace the entire gradient by its
unit direction times the limit. The implementations divide by the largest
absolute component before summing squares to handle norms outside binary64
range. The zero vector remains zero.

Write g for one resulting coordinate. The following table gives the proposed
moments and descent direction d. Unused moments stay zero.

| Method | New m | New v | d |
| --- | --- | --- | --- |
| gd | 0 | 0 | g |
| sgd | 0 | 0 | g |
| momentum | beta1 × m + g | 0 | new m |
| adagrad | 0 | v + g² | g / (√new_v + eps) |
| rmsprop | 0 | beta2 × v + (1 − beta2) × g² | g / (√new_v + eps) |
| adam | beta1 × m + (1 − beta1) × g | beta2 × v + (1 − beta2) × g² | bias-corrected direction below |
| adamw | same as adam | same as adam | same as adam |

For the Adam variants compute

~~~text
first  = new_m / (1 - beta1^k)
second = new_v / (1 - beta2^k)
d      = first / (sqrt(second) + eps)
~~~

Each proposed parameter is `(1 - lr * decay) * p - lr * d`. AdamW decay only
acts on the old parameter. Neither clipping nor moment updates include decay.
Use a separate optimizer for any group requiring different settings.

Commit all coordinates and advance the count only after checking the complete
update. On a reported error retain the last committed moments, count and
parameters. C also preserves the supplied output span. The C staging area is
private and can change on failure. A restored count at the bound is valid for
inspection and rejects every further update.

## Costs and limits

Time and working storage are linear in n. C preallocates five n-double arrays
in one block, up to 40 MiB plus metadata, with no step-time allocation. C++
and Python keep two moment vectors between updates and allocate staged vectors
on each call. Python also copies both inputs to validate and convert values.
Object overhead can be significant at the maximum length. Bound input
allocation in the caller.

The algorithms reject overflowing squared gradients, moment corrections and
updates even if an exact final answer would fit. Finite underflow, loss of
small changes and roundoff are possible, especially for tiny gradients and
beta values close to one. Arbitrary inputs can diverge or produce little
progress. There is no line search, learning-rate schedule, convergence test,
sparse support, optimizer state file format or general-purpose model trainer.
