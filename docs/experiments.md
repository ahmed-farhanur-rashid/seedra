# Development experiments

The frozen plan contains 30 core runs and up to eight conditional repeats. The 23-row menu includes overlapping controls. [Run-by-run matrix](experiment_matrix.md) · [Commands and prerequisites](production.md)

The fixed development run order, measured controls and stop decision are recorded in the [phase-two experimental handover](phase_two.md). That earlier pilot is closed. [The current authorization](../configs/production/research_v2.json) applies to the revised partitions with both historical failures preserved.

The six class-aware controls use identical training and validation IDs. Missing values are imputed using training medians. Training-fitted standardized features enter multinomial logistic regression. Predictions, probabilities, mask status, class supports and confusion matrices are retained per control. The protected validation plot uses a monochrome scale.

The optional matrix executor reads explicit entries, seeds, max_runs and max_seconds, validates inputs, rejects duplicate identities and defaults to a preview. Execution requires an approved specification and a separate execution switch. The runner processes one job at a time and checks the deadline before jobs and individual minibatches. An active device operation or checkpoint write can finish after the deadline. An external hard timeout is needed for a strict wall-clock ceiling.

The inherited custom architectures remain accessible through Git. The research target of 95% exact joint accuracy is an aspiration. The engineering smoke runs provide no estimate of performance on the primary data.
