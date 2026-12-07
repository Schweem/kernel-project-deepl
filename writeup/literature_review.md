# Literature Review

## Prior work

**Stable-patch identification in Linux.** The stable rules (`Documentation/process/stable-kernel-rules.rst`) say a stable patch must already be upstream, be obviously correct, stay under 100 lines, and fix a real user-visible bug or add a device ID. The preferred path is a `Cc: stable@vger.kernel.org` line on the mainline commit. The same file names AUTOSEL as one of the stable team's backporting tools. It does not describe AUTOSEL's model.

**Levin's neural net (Edge, LWN, 2018).** At Open Source Summit 2018, Sasha Levin described a neural network that picks stable candidates. It used the 10,000 most common commit-message words, code metrics, the author, reviewers, and changed files. Its training label was whether a commit was already in a stable tree. Levin said stable tags miss fixes because authors are unsure and subsystems disagree, and he guessed only about half of bug fixes are tagged. He also said the training labels are incomplete for the same reason. That is the label-noise problem our hand audit measures.

**PatchNet (Hoang, Lawall, Tian, Oentaryo, and Lo, 2019).** A hierarchical CNN over the commit message and the diff, trained on a roughly balanced set: 42,408 stable and 39,995 non-stable patches from v3.0 to v4.12. On five chronological folds it reports accuracy 0.862 and F1 0.871, against 0.809 accuracy for Levin's feed-forward net and 0.626 for a keyword rule. The authors note that a perfect patch-only decision is impossible, because whether a fix applies to stable depends on facts outside the patch.

**PatchScope (Liu, Shi, et al., ISSTA 2025).** Only the abstract was available. It moves the task from "is this a stable patch" to "which LTS tree should take it" (5.10 or 6.6). An LLM first writes a description of the patch from its message and code change. A pretrained language model then encodes that description, and a two-stage classifier predicts the merge status. It uses a dynamically weighted loss for class imbalance. The abstract reports no numbers, so none are quoted here.

**Label shift (Lipton, Wang, and Smola, ICML 2018).** Black-box shift estimation estimates a new class mix from unlabeled data. It uses the confusion matrix of any classifier on held-out labeled data and the classifier's predicted-class shares on the new data. It assumes only the mix changes, not what each class looks like. We use it to ask whether the 2026 drift could be detected without labels.

**Commit classification more broadly (Levin and Yehudai, 2017).** This work classifies commits into maintenance activities (corrective, perfective, adaptive) across 11 projects and 1,151 hand-labeled commits. A keyword model on messages alone scores 56% accuracy. A random forest on keywords plus source-code change types scores 76.7%. Message-only models beat change-only models, and combining both helps most.

**Evaluation pitfalls.** Allamanis (2019) shows that duplicates across the train/test split inflate scores for models of code, and that higher-capacity models memorize them more readily. Kapoor and Narayanan (2022) name both duplicate leakage and temporal leakage, which is training on data from after the test period. They show that complex models which seemed to beat logistic regression often stopped doing so once leakage was removed.

## Which approaches work best

The architectures have moved from feed-forward nets over bag-of-words plus metadata (Levin, 2018), to CNNs over message and diff (PatchNet, 2019), to pretrained language models fed LLM-written patch descriptions (PatchScope, 2025). Each beats keyword rules by a wide margin. Every strong result uses more than the message: diffs, code metrics, or authorship. None of the sources reviewed here fine-tunes a pretrained transformer on the message alone and compares it with a tuned linear baseline on a future test period. A 2024 paper titled PatchBert suggests pretrained-model fine-tuning has been tried. We could not read it, so we say nothing about its method or results.

## How this project differs

- **Message only, and three classes.** We use the commit text with trailers removed, no diff, and predict `STABLE`, `FIX`, or `OTHER`. That separates "is it a fix" from "did it go to stable," which a binary stable label mixes together.
- **Labels from the commit's own trailers,** rather than membership in a stable tree. This is closer to the author's intent and does not depend on later stable-team picks. We then also score against the stable-tree outcome, the label PatchNet and Levin used, as a second check. Of settled test commits, the `Cc: stable` tag catches only 42% of what was actually backported.
- **A held-out future test set** (2026-05 to 2026-10) after a time split, plus a `seen_before` flag that removes exact repeats from the primary metric. Both follow the leakage guidance above. Our test period also has a drift in the label (13.8% `STABLE` vs. 5.3% in train) that the PatchNet window did not.
- **A pretrained transformer (DistilBERT) against a tuned TF-IDF baseline,** with the comparison the leakage papers ask for: same split, same scorer, and a bootstrap interval on the gap.
- **Not comparable to PatchNet's numbers.** Their set is balanced and uses diffs. Ours is imbalanced and message-only, and we report macro-F1. Our result does match their point about the ceiling: the backport decision often isn't in the text.

## References

1. Hoang, T., Lawall, J., Tian, Y., Oentaryo, R. J., and Lo, D. (2019). *PatchNet: Hierarchical Deep Learning-Based Stable Patch Identification for the Linux Kernel.* arXiv:1911.03576.
2. Edge, J. (2018, September 12). Machine learning and stable kernels. *LWN.net.* https://lwn.net/Articles/764647/
3. Levin, S., and Yehudai, A. (2017). *Boosting Automatic Commit Classification Into Maintenance Activities By Utilizing Source Code Changes.* PROMISE 2017. arXiv:1711.05340.
4. Allamanis, M. (2019). *The Adverse Effects of Code Duplication in Machine Learning Models of Code.* Onward! 2019. arXiv:1812.06469.
5. Kapoor, S., and Narayanan, A. (2022). *Leakage and the Reproducibility Crisis in ML-based Science.* arXiv:2207.07048.
6. Liu, R., Shi, H., Liu, S., Hu, C., Li, S., Shen, Y., Wang, R., Shi, X., and Jiang, Y. (2025). *PatchScope: LLM-Enhanced Fine-Grained Stable Patch Classification for Linux Kernel.* ISSTA 2025. DOI 10.1145/3728944. (Abstract only.)
7. Lipton, Z. C., Wang, Y.-X., and Smola, A. (2018). *Detecting and Correcting for Label Shift with Black Box Predictors.* ICML 2018. arXiv:1802.03916.
8. Gushchin, R. (2026, March 17). Introduce Sashiko (agentic review of Linux kernel changes). LKML. https://lkml.iu.edu/hypermail/linux/kernel/2603.2/03802.html
9. Edge, J. (2026, May 25). Reviewing kernel patches with LLMs. *LWN.net.* https://lwn.net/Articles/1073583/
10. Linux kernel documentation, `Documentation/process/stable-kernel-rules.rst`, at mainline `fa4ad798f6f6`.
