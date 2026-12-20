# Which call plan survives a prevalence shift?

Choose the highest recall among policies that fit at both endpoints. Expected calls are linear in prevalence if conditional rates stay fixed. Actual daily volume can still exceed its expectation. The analysis uses the recorded Arena session.

| Calls per 1,000 | 26% churn | 21–31% churn | 16–36% churn |
|---|---|---|---|
| 250 | baseline | baseline | baseline |
| 300 | baseline | baseline | baseline |
| 350 | baseline | baseline | baseline |
| 400 | numeric_interactions_balanced | baseline | baseline |
| 450 | balance_probs | balance_probs | baseline |
| 500 | balance_probs | balance_probs | balance_probs |
| 550 | balance_probs | balance_probs | balance_probs |

[Try the interactive demo](https://himanshu748.github.io/tabpfn-workshop/serve/) · [Reproduce the comparison](https://github.com/himanshu748/tabpfn-workshop/blob/main/STUDIES.md)
