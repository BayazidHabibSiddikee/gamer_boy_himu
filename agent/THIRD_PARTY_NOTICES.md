# Third-party notices for the submission candidate

`gga_generalist_submission.ipynb` adapts the offline serving/setup cells from
Ertuğrul Özer's public **GGA Agent 0.429+** Kaggle notebook (Apache 2.0,
source SHA-256
`98ad710001edd27abb6e090bd9018c4d396350ed639f8ec9923ce270d771ad87`). Those
cells credit Daniel Franzen's Qwen serving work and the Tufa Labs Duck harness.
The applicable Apache 2.0 license text is in
[`third_party/Apache-2.0.txt`](third_party/Apache-2.0.txt).

The local agent, validator, and planner in this candidate are original project
files. It does not include the public notebook's sample-game solver modules or
its generated-Python controller.

The attached Intel W4A16 model and albucino MTP drafter are separate model
inputs under the Qwen Community License 1.0; retain their upstream license and
notices. The SGLang wheelhouse/cache bundle and its included dependencies must
be inventoried independently before publishing a final winning-source release.
