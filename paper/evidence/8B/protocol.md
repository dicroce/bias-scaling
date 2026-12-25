# Experiment 8B | Can a trained CNN recover dim shapes without learning?

Recorded before scoring. Freeze the three original CNNs from 8A at 500 updates (6901-6903). At inference multiply the first convolution's 16 biases by 1, 0.75, 0.5, 0.25, 0.125, 0.0625 or 0. Change no other parameter and do no fitting. Evaluate each fixed setting everywhere. Reuse the 8A independent-texture development panel at 0, -3, -6, -8, -10, -12, -16 stops, clean and three shared simulated sensor draws. Check every unchanged hit count against 8A and require chance on clean black inputs.

Primary paired contrast is zero versus original at -6 clean and noisy. Report daylight cost and compare with the 8A CNN trained without first bias. Report all settings, no level-specific selection. Count previously wrong predictions corrected and correct predictions lost. Average repeats within seed and give each seed equal weight. As a mechanism diagnostic compare the RMS of the clean first convolution response without bias to the RMS of its learned bias after subtracting each GroupNorm group's mean from each term separately (before normalization). This describes relative scale, not information content.

Exploratory follow-up using the same three students and development identities that motivated the question. No sealed data, new training or claim of camera validation.
