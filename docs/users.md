# Projects and research using VERSA

Explore how the community uses VERSA for speech synthesis, codec evaluation,
singing conversion, quality prediction, and challenge benchmarks. This is a
selected list, with links to papers, implementations, and evaluation protocols.

## Toolkits and integrations

| Project / Research | Publication / Year | How VERSA is used | Source |
| --- | --- | --- | --- |
| ESPnet (TTS recipes) | Toolkit docs | “TTS eval using VERSA” section in official docs | [ESPnet TTS Docs](https://github.com/espnet/espnet/tree/master/egs2/TEMPLATE/tts1#9-tts-eval-using-versa) |
| ESPnet-Codec | SLT 2024 | Released together with VERSA for codec evaluation | [Paper](https://arxiv.org/abs/2409.15897) · [GitHub](https://github.com/espnet/espnet/tree/master/egs2/TEMPLATE/codec1) |
| ESPnet-SpeechLM | NAACL 2025 | Tables report results from VERSA evaluations | [Report](https://arxiv.org/abs/2502.15218) |
| ESPnet-SDS: Unified toolkit and demo for spoken dialogue systems | NAACL 2025 | Using VERSA for speech synthesis evaluation | [Paper](https://arxiv.org/pdf/2503.08533) |

## Research papers

| Project / Research | Publication / Year | How VERSA is used | Source |
| --- | --- | --- | --- |
| WaveRVQ: Iterative Residual Vector Quantization in the Waveform Domain for Neural Audio Coding | 2026 preprint | Uses VERSA to score codec reconstructions with ScoreQ, UTMOS, SHEET-SSQA, PESQ, and Audiobox Aesthetics. | [Paper, §IV-B](https://arxiv.org/abs/2611.36921) |
| HaikuS2S: A Cascaded System For Responding In Verse | SLT 2026 demo | Uses VERSA to score synthesized haiku for intelligibility, emotion similarity, speech quality, and chroma alignment. | [Paper, §IV.2](https://arxiv.org/abs/2609.23951) |
| Iterate to Differentiate: Enhancing Discriminability and Reliability in Zero-Shot TTS Evaluation | Interspeech 2026 | Uses VERSA to compute WER, speaker similarity, DNSMOS, and UTMOSv2 for English speech across successive rounds of synthesis. | [Paper, §4.3](https://www.isca-archive.org/interspeech_2026/shen26d_interspeech.pdf) |
| PASQA: Pitch-Accent-Focused Speech Quality Assessment Model Trained on Synthetic Speech with Accent Errors | Interspeech 2026 | Runs baseline quality predictors through VERSA, including DNSMOS, NISQA, and UTMOSv2, to test how well their scores reflect Japanese pitch-accent errors. | [Paper, §3.1](https://www.isca-archive.org/interspeech_2026/kawamura26_interspeech.pdf) |
| YODAS v3: Over 1 Million Hours of High-Bandwidth, Stereophonic, Multilingual Speech | Interspeech 2026 | Measures STOI and WavLM speaker similarity with VERSA for codec reconstructions on YODAS v3 and LibriTTS. | [Paper, §4.2](https://www.isca-archive.org/interspeech_2026/chen26d_interspeech.pdf) |
| Investigating the Relationship between Objective AI-driven Metrics and Subjective MOS for In-the-Wild Speech | Interspeech 2026 | Runs reference-free UTMOSv2, DNSMOS P.835, DNSMOS Pro, and PLCMOS through VERSA and compares the scores with human ratings. | [Paper, §3.3](https://www.isca-archive.org/interspeech_2026/sanjotra26_interspeech.pdf) |
| Investigating Human-Model Discrepancies in Speech Quality Assessment via Acoustic and Prosodic Perturbations | Interspeech 2026 | Runs six MOS predictors through VERSA to compare their responses to acoustic and prosodic perturbations against Japanese listeners’ naturalness ratings. | [Paper, §3.4](https://www.isca-archive.org/interspeech_2026/takagi26_interspeech.pdf) |
| STACodec: Semantic Token Assignment for Balancing Acoustic Fidelity and Semantic Information in Audio Codecs | ICASSP 2026 | Evaluates LibriSpeech test-clean reconstructions using VERSA’s PESQ, STOI, ViSQOL, and RawNet3 speaker similarity metrics. | [Paper and venue](https://arxiv.org/abs/2602.06180) · [Evaluation, §3.4.1](https://arxiv.org/html/2602.06180v1) |
| BSCodec: A Band-Split Neural Codec for High-Quality Universal Audio Reconstruction | Findings of EACL 2026 | Uses VERSA’s default configurations for five speech reconstruction metrics and for ViSQOL on sound and music. | [Paper, §4.5](https://aclanthology.org/2026.findings-eacl.245.pdf) |
| VSSFlow: Unifying Video-conditioned Sound and Speech Generation via Joint Learning | Preprint, 2025; revised 2026 | Computes speaker similarity through VERSA to assess style alignment in video-conditioned speech generation. | [Paper, §4.1](https://arxiv.org/html/2509.24773v4) |
| PURE Codec: Progressive Unfolding of Residual Entropy for Speech Codec Learning | ASRU 2025 | Uses VERSA to evaluate codec reconstruction, perceptual quality, intelligibility, and speaker preservation on LibriSpeech test-clean. | [Paper, §IV-C](https://arxiv.org/html/2511.22687v1) · [ASRU program](https://2025.ieeeasru.org/program/technical-program-schedule/) |
| Assessing speech quality metrics for evaluation of neural audio codecs under clean speech conditions | Preprint, September 2025 | Computes objective scores with VERSA and compares 45 metrics against listening-test scores across 17 codec conditions. | [Paper, §3–4](https://arxiv.org/html/2509.24457v1) |
| ARECHO: Autoregressive Evaluation via Chain-Based Hypothesis Optimization for Speech Multi-Metric Estimation | NeurIPS 2025 | Builds training targets with 47 independent, 25 dependent, and 7 non-matching VERSA metrics for joint speech assessment. | [NeurIPS proceedings](https://proceedings.nips.cc/paper_files/paper/2025/hash/8176b51eec30bde51c29cbf47042f2e6-Abstract-Conference.html) · [Evaluation setup, §4.2](https://arxiv.org/html/2505.24518v1) |
| TITW: Text-To-Speech in the Wild | Interspeech 2025 | Used VERSA for MCD, UTMOS, DNSMOS, WER | [Paper](https://arxiv.org/abs/2409.08711) |
| TTSDS2: Resources and Benchmark for Evaluating Human-Quality Text to Speech Systems | SSW 2025; ICLR 2026 | Uses VERSA to compute most objective metrics in its comparison with human ratings. | [Paper](https://arxiv.org/abs/2506.19441) · [ICLR paper](https://openreview.net/pdf?id=uGai5lYHlV) |
| Scaling Zero-Shot TTS with Speaker-Agnostic Training | OpenReview 2025 | “We use VERSA … to calculate each metric” | [OpenReview](https://openreview.net/forum?id=kD2uy8rKnS) |
| Multi-stage Speech-Prompted Singing Voice Conversion | Interspeech 2025 | Objective evals via VERSA (CER, speaker sim., etc.) | [Paper](https://www.isca-archive.org/interspeech_2025/liu25h_interspeech.html) |
| Uni-VERSA: Versatile Speech Assessment with a Unified Network | Interspeech 2025 | Using VERSA to create data | [Paper](https://arxiv.org/abs/2505.20741) |
| Preference alignment improves language model-based TTS | ICASSP 2025 | Using VERSA to construct preference pairs | [Paper](https://arxiv.org/pdf/2409.12403) |
| Discrete Audio Tokens: More Than a Survey! | TMLR (2025) | Using VERSA for codec reconstruction evaluation | [Paper](https://arxiv.org/pdf/2506.10274) |
| Chain-of-Thought Training for Open E2E Spoken Dialogue Systems | Interspeech 2025 | Using VERSA for speech synthesis evaluation | [Paper](https://arxiv.org/pdf/2506.00722) |
| SCoT: Chain-of-Thought Reasoning in Streaming Full-Duplex End-to-End Spoken Dialogue Systems | 2025 preprint | Uses VERSA to compute UTMOS for generated responses in streaming full-duplex dialogue. | [Paper, §VI-A](https://arxiv.org/html/2510.02066) |
| MIKU-PAL: An Automated and Standardized Multi-Modal Method for Speech Paralinguistic and Affect Labeling | Interspeech 2025 | Using VERSA for expressive speech synthesis evaluation | [Paper](https://arxiv.org/pdf/2505.15772) |
| Scalable Spontaneous Speech Dataset (SSSD): Crowdsourcing Data Collection to Promote Dialogue Research | Interspeech 2025 | Using VERSA to analyze data quality and statistics | [Paper](https://www.isca-archive.org/interspeech_2025/sheikh25_interspeech.pdf) |
| OpusLM: A Family of Open Unified Speech Language Models | Interspeech 2025 | Using VERSA for speech synthesis evaluation | [Paper](https://arxiv.org/pdf/2506.17611) |

## Benchmarks and challenges

| Project / Research | Publication / Year | How VERSA is used | Source |
| --- | --- | --- | --- |
| MMGenre: Benchmarking Singing Voice Synthesis across Multiple Musical Genres | Interspeech 2026 | Uses VERSA’s Whisper-WER implementation to compute character error rate for lyric intelligibility in a benchmark covering 10 genres and 26 subgenres. | [Paper, §3.1.2](https://www.isca-archive.org/interspeech_2026/feng26_interspeech.pdf) |
| Environment-Resilient Speech Codec Benchmark | ASRU 2025 | Uses VERSA to compute PESQ, STOI, and SI-SDR when evaluating speech codecs in challenging acoustic environments. | [Paper, §3.1](https://arxiv.org/html/2505.22515v1#S3.SS1) · [ASRU program](https://2025.ieeeasru.org/program/technical-program-schedule/) |
| Uni-VERSA Benchmark | Interspeech 2025 | Annotated dataset using VERSA (default config) | [Paper](https://arxiv.org/abs/2505.20741) |
| URGENT Challenge 2026 — Track 2 | ICASSP 2026 | Speech quality assessment baseline built on Uni-VERSA-Ext, a learned multi-metric assessment model | [Official baseline](https://urgent-challenge.github.io/urgent2026/track2/#baseline) |
| CHiME-9 Challenge — Task 2 (ECHI) | CHiME 2026 | Uses VERSA for the official objective evaluation of enhanced conversations, scoring individual speaker streams and the summed conversation. | [CHiME-9 rules](https://www.chimechallenge.org/challenges/chime9/task2/rules) |
| LRAC Challenge | ICASSP 2026 | Uses VERSA for development-phase codec evaluation, including SCOREQ, UTMOS, SHEET-SSQA, Audiobox aesthetics, and PESQ | [Evaluation protocol](https://crowdsourcing.cisco.com/lrac-challenge/2025/evaluation) |
| Anker Innovations’ Transparency Codec (LRAC Track 1) | Challenge technical report, 2025 | Uses VERSA to evaluate 1 and 6 kbps reconstructions in clean, noisy, and reverberant conditions with SHEET-SSQA, reference-based ScoreQ, Audiobox AE-CE, UTMOS, and PESQ. | [Technical report, §3.3](https://crowdsourcing.cisco.com/lrac-challenge/2025/assets/files/2025_lrac_challenge_technical_report_track1_aitd_go.pdf) |
| Singing Voice Conversion Challenge 2025 | ICASSP 2026 | Uses VERSA for objective evaluation of singing conversion and correlation analysis against listening-test scores. | [Report, §2.4 and §4.2](https://arxiv.org/html/2509.15629v1) · [Challenge results](https://www.vc-challenge.org/) |
| The T12 System for AudioMOS Challenge 2025 | ASRU 2025 | CyberAgent uses VERSA metric outputs as features for an XGBoost audio aesthetics predictor, combined with KAN-based models in an ensemble. | [Paper](https://arxiv.org/abs/2512.05592) |
| Idiap kNN-TTS System for the Blizzard Challenge 2025 | Blizzard Challenge Workshop, 2025 | Uses VERSA for the team’s objective model selection and analysis alongside the challenge’s listening tests. | [Paper, §3.4.2](https://www.isca-archive.org/blizzard_2025/hermann25_blizzard.pdf) |

## Add your project

Using VERSA in a paper, toolkit, or benchmark? [Open a pull request](https://github.com/wavlab-speech/versa/pulls)
with the project title, publication or release year, a short description of how
VERSA is used, and a public paper, repository, or official evaluation protocol
that documents that use.
