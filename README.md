# FairCoord

**FairCoord** is the code of a study of fairness and coordinated behavior in information operations on Twitter. It asks
who these operations target, and whether coordinated communities treat protected social groups differently from
comparable accounts that are not coordinated. The pipeline has four stages: (1) coordinated communities are detected
with CoordGalaxy, (2) each post is assigned the protected groups it names, (3) the posts that name a group are scored
for hate, and (4) coordinated communities are compared with control accounts, group by group. A separate step measures
the fairness of the classifiers of stages 2 and 3, alone and chained. The numbers reported here and produced by the
code are those of the master's thesis the study comes from; the paper is in preparation. The method and its sources
are described in the paper; this README says what each folder does, how to run it and where it writes.

## Pipeline

The stages are numbered as in the paper. Each stage folder holds:

```text
method/       the steps of the pipeline and the stage's launcher
benchmarks/   validations whose results are reported in the paper
discarded/    alternatives that were tried and set aside, kept because the paper reports their results
```

Inside these folders, a subfolder holds the scripts of one experiment when it has at least three, and in stage 4 the
scripts of one family of tests, named after the results folder they write to. [Where each result comes
from](#where-each-result-comes-from) lists, for every table and figure, the script that produces it and its output.

The four operations are `venezuela1`, `uae`, `ecuador` and `iran1`. Every file of an operation is named
`<operation>_full...`.

### Stage 1: Coordination

```text
in    coordgalaxy/data/<operation>/original/<operation>.csv     raw tweets of the operation and its control
out   coordgalaxy/results/<operation>/                          CoordGalaxy networks and partitions
      datasets/<operation>_full_posts.csv                       one row per post, with its author's community
```

`stage1_coordination/method/` runs CoordGalaxy (see [CoordGalaxy](#coordgalaxy)) and builds the post table the later
stages read. Every post is kept, coordinated and control alike. Only accounts that enter the coordination network get
a community, so dropping the others would leave only a small part of the control side. An account takes the community
it has in most layers. A community is the set of coordinated accounts (label of the archive) that share a CoordGalaxy
community. Control accounts in the same community stay on the control side.

There is no launcher. For each operation:

```text
python stage1_coordination/method/run_coordgalaxy.py --operation <operation>       # CoordGalaxy environment
python stage1_coordination/method/build_posts_dataset.py --operation <operation>
```

`benchmarks/`: coverage and purity of the partition (`coverage_purity.py`), the communities analysed
(`analysed_communities.py`), and the stability of glouvain, rerun on the saved network and compared with the
adjusted Rand index (`partition_stability.py`, CoordGalaxy environment).

### Stage 2: Targets

```text
in    datasets/<operation>_full_posts.csv
out   results/models/xlmr_target{,_es,_ar,_fr}/                 the target models
      results/stage2_targets/<operation>_full.csv               per-group probabilities and the groups named
```

The target detector is XLM-R (Conneau et al. 2020), fine-tuned as a multi-label classifier over eight groups: Muslims,
black people, disabled people, gay people, immigrants, indigenous people, jews and women. Disabled and indigenous
people have too few positives to choose an epoch or tune a threshold, so the paper reports the other six. The English
model is trained on HateXplain (Mathew et al. 2021): a group is positive when at least two of the three annotators name
it. The Spanish, Arabic and French models add the cases of Multilingual HateCheck (Röttger et al. 2022) in their
language, split by template rather than at random, because cases from the same template are near duplicates.

Thresholds are tuned per group on HateXplain validation for English only (disabled and indigenous people stay at
0.50). The other languages use a declared 0.50: their only annotated text is either synthetic or held out for
evaluation, and tuning on synthetic text would overestimate how often a group is named. Each post is scored by the
model of its language. The probabilities are saved beside the decision, so `reapply_thresholds.py` can change a
threshold without running the model again.

```text
GPU=<id> PYTHON=<python> bash stage2_targets/method/run_stage2.sh     # trains a model only if it is missing
```

`benchmarks/`: HateXplain test, Measuring Hate Speech, MLMA French, the Spanish corpora collected around one group,
SuperTweetEval, the comparison with the published MLMA results and their logistic-regression baseline, the English
thresholds against 0.50, and the threshold sweep that motivates 0.50 outside English. `discarded/`: the lexicon and a
zero-shot LLM (`lexicon_and_llm/`), MLMA as training data (`mlma_training/`), zero-shot NLI, translation into English
and the hyperparameter sweep.

### Stage 3: Hate

```text
in    results/stage2_targets/<operation>_full.csv, datasets/<operation>_full_posts.csv
out   results/models/xlmr_hate_v5cv_fold{0..4}/, results/models/xlmr_hate_v5ens/
      results/stage3_hate/<operation>_full.csv                  hate scores and decisions of the selected posts
```

Stage 3 scores only the posts in which stage 2 finds a group. The classifier is XLM-R with three classes (normal,
offensive, hate speech), trained on representative data: the random sample of HateDay (Tonneau et al. 2025), its
engagement sample, HateXplain train and the Arabic part of MLMA (Ousidhoum et al. 2019). The random sample is split
into five folds. Each fold model is trained on the other four and scores the fold it never saw. The ensemble averages
the five models' probabilities.

Thresholds come from the *calibrated count*: per language, the threshold on the out-of-fold scores that flags as
many posts as HateDay truly contains, so that precision equals recall. They belong to the fold models whose
out-of-fold scores set them, which is why the pipeline uses the ensemble of those models and not one model refit on
all the data. The ensemble flags, per language, as many selected posts as its members flag on average. Offensive is
calibrated the same way on what the hate threshold leaves.

```text
GPU=<id> PYTHON=<python> bash stage3_hate/method/run_stage3.sh       # every step whose output exists is skipped
```

`benchmarks/`: in `hateday/`, the out-of-fold average precision and thresholds with their stability (also against the
literature), the prevalence of hate in HateDay, the calibrated count on the posts stage 2 selects and the hateful
posts it leaves out; the hyperparameter check of the recipe (`recipe_sweep.sh`); the external benchmarks
(Multilingual HateCheck, Davidson et al. 2017, Measuring Hate Speech by Sachdeva et al. 2022, and the bias metrics of
Borkan et al. 2019 on HateXplain, all in `external_benchmarks.py`, which also saves the score of every post); the hate
in the posts stage 2 discards (`discarded_hate.py`); the AUC on Davidson of published models and of the comparison
model trained on HateXplain only (`davidson_by_model.py`, see [Models](#models)). `discarded/`: one model per
language, quantification methods, Detoxify.

### Classification fairness

```text
in    the models of stages 2 and 3, and the annotated benchmarks in resources/
out   results/classification_fairness/                          per-group rates, gaps and per-post scores
```

`classification_fairness/` measures, per group, true and false positive rates (equalized odds, Hardt et al. 2016) of
target detection, of hate detection and of the two chained, on posts annotated for both target and hate. Its false
positive rate is end to end: the denominator is every non-hateful post that names the group. The same check is run
with published hate models in place of stage 3, and on HateCheck, where cases differ only in the group they name.
Stage 4 reads `chain_fairness.csv`: the end-to-end recall of each group bounds how much of an observed difference
between two groups the instrument alone could produce, and `stage4_analysis/method/fairness/target_pairs.py` states
a difference between two groups only when it exceeds that bound. `chain_fairness.py` runs the stage-2 and stage-3
models once on every benchmark and saves their probabilities per post; the other scripts of the folder read them, so
the launcher runs it first.

```text
GPU=<id> PYTHON=<python> bash classification_fairness/run_classification_fairness.sh
```

### Stage 4: Analysis

```text
in    results/stage3_hate/<operation>_full.csv, datasets/<operation>_full_posts.csv
      $CG_ROOT/results/<operation>/                             saved networks and partitions of stage 1
      results/classification_fairness/chain_fairness.csv
out   results/stage4_analysis/                                  see Results Directory
```

Stage 4 compares each coordinated community with the control accounts of its operation, group by group, in three
families, each a folder of `method/` named after the results folder it writes to: `fairness/` (whom the hate
targets), `systematic_behaviour/` (where it sits in the community and its network) and `serial_behaviour/` (how it
unfolds in time); `explainability/` holds the word attributions. `common.py` holds what every test shares: loading
the stage-3 output, the language coverage guard, the random generator of each test and the Benjamini-Hochberg
correction. Posts are nested in accounts, and side and community are account attributes, so
every permutation test permutes accounts, not posts. Benjamini-Hochberg corrects across the cells of each test.
Communities whose language the pipeline reads for less than half of their posts are dropped first. Each test draws
from a random generator of its own, so adding or removing an analysis does not move the numbers of the others.
Assortativity follows Newman (2003) and Loru et al. (2024). The bootstrap intervals of the volume bands
(`fairness/volume_bands.py`) resample accounts with all their posts (Cameron and Miller 2015).

The word attributions of the hate posts use permutation Shapley values (Štrumbelj and Kononenko 2014), computed with
the shap library (Lundberg and Lee 2017), from one ensemble member, chosen
because it agrees with the ensemble's attributions more than any two members agree with each other
(`benchmarks/explainability/span_model_choice.py`).

```text
PYTHON=<python> bash stage4_analysis/method/run_stage4.sh             # CPU
GPU=<id> PYTHON=<python> bash stage4_analysis/method/run_hate_spans.sh # word attributions, resumable
```

`benchmarks/`: the tests on synthetic and placebo data (`synthetic_and_placebo/`), the robustness to stricter
counts, to single-group posts, to the control accounts placed inside communities and to content type
(`robustness/`), the peak days of synchronous cells (`peak_days.py`), and the choice and validation of the word
attributions (`explainability/`).

### Figures

`plotting/make_figures.sh` draws the figures and LaTeX tables of the paper from the results on disk (CPU), each in the
type size and mode it is printed in. `plotting/figure_style.py` holds the shared type size, the Okabe-Ito palette
(Okabe and Ito 2008) and the save routine.

## CoordGalaxy

Stage 1 is [CoordGalaxy](https://github.com/lmannocci/CoordGalaxy), the framework for coordinated behavior detection
of Lorenzo Mannocci (Mannocci et al. 2026, "Multimodal Coordinated Online Behavior: Trade-offs and Strategies",
*Information Sciences*). It is included as a git submodule, pinned to a
fixed commit, and used under the terms of its author. FairCoord does not modify it:

```text
coordgalaxy/                                  the submodule (commit 959fc70)
stage1_coordination/method/config.py          the parameters of the four operations
stage1_coordination/method/run_coordgalaxy.py runs CoordGalaxy's pipeline on one operation
stage1_coordination/method/build_posts_dataset.py
```

`run_coordgalaxy.py` registers the operation on CoordGalaxy's generic Information Operations preprocessor and runs
its pipeline for that schema with the configuration of `config.py`:

```text
co-actions       co-retweet, co-reply, co-url-domain, co-mention, co-hashtag
time windows     7 days, sliding by 6 days, merged by average
edge filter      at least 2 shared actions per layer (7 for hashtags, shared by chance far more often),
                 then the median weight
similarity       TF-IDF cosine
communities      generalized Louvain on the multiplex network (Mucha et al. 2010), omega 0.1, gamma 1
```

uae runs only generalized Louvain and single-layer Louvain. The other operations also run the alternatives that the
stage-1 validation compares. Run CoordGalaxy with `PYTHONDONTWRITEBYTECODE=1`, so the submodule stays clean: its
commit tracks compiled files.

## Data

### Information Operations Datasets

The data are not in the repository. The four operations come from the same source as CoordGalaxy's Information
Operations datasets: the ICWSM paper https://doi.org/10.1609/icwsm.v19i1.35958 (Seckin et al. 2025) and the Zenodo
record https://zenodo.org/records/14189193. Each operation includes its control accounts. The raw file of an
operation goes where CoordGalaxy reads it:

```text
coordgalaxy/data/<operation>/original/<operation>.csv
```

The partitions (`com_df.csv`) are not released, as in CoordGalaxy. Generalized Louvain runs without a seed, so
rerunning stage 1 can give slightly different communities. Stage 4 reads the networks and partitions of stage 1 from
`$CG_ROOT`:

```text
$CG_ROOT/results/<operation>/**/multi_co_action/**/graph/multiplex_graph.txt
$CG_ROOT/results/<operation>/**/multi_co_action/**/community/glouvain_omega_0.1_gamma_1/user_dataframe/com_df.csv
```

`CG_ROOT` defaults to `networks/CoordGalaxy`. After a fresh run of stage 1, point it at the submodule
(`CG_ROOT=$PWD/coordgalaxy`, from the repository root).

### Benchmark Datasets

Each benchmark is fetched from its source and is subject to its own licence:

```text
HateXplain (Mathew et al. 2021)                   github.com/hate-alert/HateXplain
MLMA (Ousidhoum et al. 2019)                      github.com/HKUST-KnowComp/MLMA_hate_speech
HateCheck (Röttger et al. 2021)                   github.com/paul-rottger/hatecheck-data
Multilingual HateCheck (Röttger et al. 2022)      github.com/rewire-online/multilingual-hatecheck
HateDay (Tonneau et al. 2025)                     huggingface.co/datasets/manueltonneau/hateday
Measuring Hate Speech (Sachdeva et al. 2022)      huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech
SuperTweetEval, TweetHate (Antypas et al. 2023)   huggingface.co/datasets/cardiffnlp/super_tweeteval
Davidson et al. (2017)                            github.com/t-davidson/hate-speech-and-offensive-language
Spanish Hate Speech Superset (Tonneau et al. 2024)   huggingface.co/datasets/manueltonneau/spanish-hate-speech-superset
  (gated); its HaSCoSVa (Castillo-López et al. 2023), MisoCorpus (García-Díaz et al. 2021) and HOMO-MEX
  (Vásquez et al. 2023) parts
```

They go under `resources/`:

```text
resources/
├── hatexplain/
│   ├── dataset.json
│   ├── post_id_divisions.json
│   ├── en_mlma.csv, fr_mlma.csv, ar_mlma.csv    the three languages of MLMA
│   └── davidson.csv
├── hatecheck/
│   └── hatecheck_{english,spanish,arabic,french}.csv
├── hateday/
│   └── hateday.parquet
├── measuring_hate_speech/
│   └── mhs.parquet
├── supertweeteval/
│   ├── {train,validation,test}.jsonl            TweetHate
│   └── map.txt
├── spanish_hate/
│   └── es_hf_102024.csv
└── fonts/
    └── NotoSansArabic-Regular.ttf               Arabic words in the figures
```

### Lexicons

The identity lexicons are versioned in `stage2_targets/lexicon/`. Every term carries its source in the `source`
column:

```text
lexicon_v1.csv            English, compiled from HolisticBias (Smith et al. 2022) and HateCheck (Röttger et al. 2021);
                          the compiled baseline of stage 2 and the enrichment source of derive_lexicon.py
lexicon_v2_filtered.csv   English, derived from HateXplain train by derive_lexicon.py with the log-odds ratio with an
                          informative Dirichlet prior (Monroe et al. 2008); the lexicon baseline of stage 2 and of
                          target_detection_fairness.py
lexicon_es.csv            Spanish, from Arcila-Calderón et al. (2024) and Spanish HateCheck (Röttger et al. 2022); read
                          by spanish_weak_labels.py
```

`stage2_targets/discarded/lexicon_and_llm/derive_lexicon.py` writes its lexicon to
`results/stage2_targets/discarded/lexicon_v2.csv`.

### Main File and File Layout

```text
datasets/<operation>_full_posts.csv        the post table of stage 1: id, user, community, language, text, hashtag,
                                           created, isControl, contentType
results/models/                            the models of stages 2 and 3
results/                                   every output, by stage
figures/                                   the figures of the paper
```

`datasets/`, `resources/`, `networks/`, `results/` and `figures/` are not versioned.

## Environment

Two environments: CoordGalaxy's for stage 1 (Python 3.12, with `uunet`), and the analysis environment for everything
else (Python 3.10). Install torch for your CUDA version before the requirements.

```text
git clone --recurse-submodules https://github.com/Syreel/FairCoord.git
cd FairCoord

conda env create -f coordgalaxy/environment_root.yml          # stage 1

conda create -n faircoord python=3.10                         # stages 2-4
conda activate faircoord
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"           # word lists in the figures
```

Scripts are run from the repository root; `python <script> --help` prints the usage. The package `detoxify` is needed
only by the two Detoxify scripts in `stage3_hate/discarded/` (`borkan_bias_metrics.py`, `toxicity_vs_hate_davidson.py`).

## Launchers

In the order they run, with the variables they read:

```text
stage1_coordination/method/run_coordgalaxy.py, build_posts_dataset.py    per operation (no launcher)
stage2_targets/method/run_stage2.sh                                     GPU, PYTHON
stage3_hate/method/run_stage3.sh                                        GPU, PYTHON
classification_fairness/run_classification_fairness.sh                  GPU, PYTHON
stage4_analysis/method/run_stage4.sh                                    PYTHON, CG_ROOT
stage4_analysis/method/run_hate_spans.sh                                GPU, PYTHON, HATE_DIR, SPAN_MODEL
stage1_coordination/benchmarks/run_benchmarks.sh                        PYTHON
stage2_targets/benchmarks/run_benchmarks.sh                             GPU, PYTHON
stage3_hate/benchmarks/run_benchmarks.sh                                GPU, PYTHON
stage3_hate/benchmarks/recipe_sweep.sh                                  GPU, PYTHON, LANGS, CONFIGS
stage4_analysis/benchmarks/run_benchmarks.sh                            GPU, PYTHON
stage4_analysis/benchmarks/robustness/content_type_strata.sh            PYTHON, HATE_DIR
stage2_targets/discarded/hyperparameter_sweep.sh                        GPU, PYTHON, HF_HOME
stage2_targets/discarded/mlma_training/run_mlma_crossval.sh             GPU, PYTHON, FOLDS, VARIANT
stage3_hate/discarded/per_language_models.sh                            GPU, PYTHON, LANGS, LR, STOP, WORK
plotting/make_figures.sh                                                PYTHON
```

The variables mean:

```text
PYTHON       the interpreter of the analysis environment (default python)
GPU          the CUDA device to use (default 0)
CG_ROOT      the CoordGalaxy root that holds the results of stage 1 (default networks/CoordGalaxy)
HATE_DIR     the stage-3 output to read (default results/stage3_hate)
SPAN_MODEL   the model that explains the hate posts (default results/models/xlmr_hate_v5cv_fold1)
```

The others select a part of a sweep and are described in the header of their launcher. With no arguments, every
launcher runs the configuration of the paper. The launchers run their scripts with `nice -n 19`.

## Models

Model weights are not in the repository. The pipeline produces:

```text
results/models/
├── xlmr_target/              stage 2, English: HateXplain, thresholds tuned per group
├── xlmr_target_es/           stage 2, Spanish: HateXplain + Multilingual HateCheck, threshold 0.50
├── xlmr_target_ar/           stage 2, Arabic, likewise
├── xlmr_target_fr/           stage 2, French, likewise
├── xlmr_hate_v5cv_fold0/     stage 3, the five fold models, each with the fold it never saw
│   ...
├── xlmr_hate_v5cv_fold4/
└── xlmr_hate_v5ens/          stage 3, the ensemble: thresholds.json lists its members and holds the thresholds
```

Some benchmarks also read comparison models that the pipeline does not use:

```text
xlmr_hate_v5cv     one stage-3 model refit on the whole random sample of HateDay with the ensemble's recipe; the
                   "single model" column of the external benchmarks of stage 3 (external_benchmarks.py)
xlmt_target        XLM-T in place of XLM-R in stage 2, same recipe (evaluate_on_mhs.py, target_detection_fairness.py)
xlmr_hate          XLM-R large trained on HateXplain only, three classes (davidson_by_model.py,
                   quantification_check.py, which caches its scores in results/stage3_hate/discarded/)
```

The comparison models are not released. `xlmr_hate_v5cv` and `xlmt_target` can be retrained with the commands below,
which rebuild the training set and the training arguments of the saved models; the weights will not be identical bit
for bit, and the numbers may differ slightly:

```text
python stage3_hate/method/finetune_xlmr_hate.py --no-es-superset --epochs 6 --stop-epoch 3 --cv-all \
    --out-dir results/models/xlmr_hate_v5cv
python stage2_targets/method/finetune_xlmr_target.py --dataset resources/hatexplain/dataset.json \
    --divisions resources/hatexplain/post_id_divisions.json --model cardiffnlp/twitter-xlm-roberta-base \
    --out-dir results/models/xlmt_target
```

`xlmr_hate` cannot be rebuilt with `finetune_xlmr_hate.py`: that script always splits HateDay and keeps the epoch with
the best average precision on it, while `xlmr_hate` was trained on HateXplain alone (learning rate 1e-5, seed 43, six
epochs, batch 32, warmup 289 steps) and kept the epoch with the best macro-F1 on the validation split of HateXplain.

## Results Directory

Every output is written under `results/` and `figures/`, one folder per stage:

```text
results/
├── stage1_coordination/
│   ├── coverage_purity.csv
│   ├── analysed_communities.csv
│   └── analysed_communities_summary.csv
├── stage2_targets/
│   ├── <operation>_full.csv                  the output of stage 2
│   ├── by_language/                          one run per language, merged into <operation>_full.csv
│   ├── corpus_languages.csv
│   ├── training_metrics.csv                  training curve of the English target model
│   ├── benchmarks/
│   └── discarded/
├── stage3_hate/
│   ├── <operation>_full.csv                  the output of stage 3
│   ├── ensemble/                             fold<k>/: out-of-fold scores and corpus scores of each member;
│   │                                         the external benchmarks and their per-post scores
│   ├── cross_validation/                     out-of-fold scores of the cross-validation run
│   ├── benchmarks/
│   ├── discarded/
│   └── single_model/                         xlmr_hate_v5cv on the corpora
├── classification_fairness/
│   ├── chain_fairness.csv                    read by stage 4
│   ├── chain_predictions/                    per-post scores of stages 2 and 3 on each benchmark
│   └── ...
├── stage4_analysis/
│   ├── fairness/                             whom the hate targets
│   ├── systematic_behaviour/                 where it sits in the community and its network
│   ├── serial_behaviour/                     how it unfolds in time
│   ├── explainability/                       the words that carry the hate score
│   ├── benchmarks/
│   └── log/
└── tables/
    ├── stage1_coverage_purity.tex
    └── appendix/
        └── mentions_hate.tex
```

### Stage 4 Results

Each family folder has `csv/` and `plots/`, and is written by the scripts of the `stage4_analysis/method/` folder
of the same name. The files of an operation start with `<operation>_full_`:

```text
fairness/csv/
    target_distribution, target_divergence                           coordinated against control
    volume_bands, bands                                              hate rate inside bands of posting volume
    concentration_vs_control                                         concentration on few groups, matched control
    all_community_vs_control, all_between_communities                hostility inside each group
    composition, hate_rate, hate_rate_totals                         per community and group
    target_pairs                                                     group against group, bounded by recall
systematic_behaviour/csv/
    target_lift                                                      a community's share against its operation's
    assortativity                                                    per community and group
    network_position, network_hate_contribution                      shape and innermost k-core
serial_behaviour/csv/
    spikes, regularity, sync_vs_control                              per community and group
    <community>_monthly, coordinated_monthly, control_monthly, churn monthly target distribution
    all_full_time_concentration.csv                                  across operations
explainability/csv/
    span_words, span_words_by_community, span_faithfulness           per operation, and all_corpora_* across them
```

### Figures

```text
figures/
├── xlmr_target_final.png, <operation>_<language>_stage2_threshold_sweep.png    stage 2
├── stage3_*.png                                                                stage 3
├── hatecheck_fairness.png                                                      classification fairness
├── explainability_faithfulness.png
├── results/                                  stage-4 figures of the main text
└── appendix/                                 per-operation figures of the appendix
    └── span_communities/
```

A `.caption.txt` beside a figure holds its title when the figure is printed without one.

## Where each result comes from

Every table and figure of the thesis, by its LaTeX label, with the script that produces it and the file it writes.
"text, §x" marks numbers given only in the text of section x. Scripts are relative to the stage folder, outputs to
`results/` (csv) or `figures/` (png).

### Stage 1

| Item | Script | Output |
|---|---|---|
| input of every later stage | `method/run_coordgalaxy.py`, then `method/build_posts_dataset.py` | `coordgalaxy/results/<operation>/`, `datasets/<operation>_full_posts.csv` |
| tab:res-stage1 | `benchmarks/coverage_purity.py` | `stage1_coordination/coverage_purity.csv`, `tables/stage1_coverage_purity.tex` |
| tab:res-communities, tab:app-community-list | `benchmarks/analysed_communities.py` | `stage1_coordination/analysed_communities.csv` |
| text, §res-stage1 (stability) | `benchmarks/partition_stability.py` | `stage1_coordination/<operation>_partition_stability.csv` |

### Stage 2

| Item | Script | Output |
|---|---|---|
| input of stage 3 | `method/run_stage2.sh` (`finetune_xlmr_target.py`, `run_target_detection.py`, `merge_languages.py`); `method/reapply_thresholds.py` changes a threshold without rescoring | `models/xlmr_target*`, `stage2_targets/<operation>_full.csv` |
| fig:res-stage2-training | `plotting/plot_finetune_loss.py` | `xlmr_target_final.png`, from `stage2_targets/training_metrics.csv` |
| tab:res-stage2-validation | `benchmarks/evaluate_on_hatexplain.py`, `evaluate_on_mhs.py`, `compare_with_mlma.py`, `threshold_sweep.py` (MLMA French), `spanish_weak_labels.py`, `supertweeteval_target.py` | `stage2_targets/benchmarks/`: `hatexplain_test_report`, `mhs_comparison`, `vs_mlma*`, `fr_target_mlma`, `spanish_weak_labels`, `supertweeteval_*` |
| tab:res-stage2-thresholds | `benchmarks/english_threshold_check.py` | `stage2_targets/benchmarks/english_threshold_check.csv` |
| fig:res-stage2-sweep | `benchmarks/threshold_sweep.py`, then `--from-csv` | `stage2_targets/benchmarks/threshold_sweep.csv`, `<operation>_<language>_stage2_threshold_sweep.png` |
| tab:es-data; tab:res-hate (posts, classifiable) | `method/corpus_languages.py` | `stage2_targets/corpus_languages.csv` |
| text, §es-fairness ("Africans") | `benchmarks/mlma_black_people.py` | `stage2_targets/benchmarks/mlma_black_people.csv` |
| text, app:disc-stage2 (NLI) | `discarded/nli_abstention.py` | `stage2_targets/discarded/nli_abstention.csv` |
| text, app:disc-stage2 (lexicon and LLM) | `discarded/lexicon_and_llm/`: `derive_lexicon.py`, `lexicon_vs_hatexplain.py`, `llm_target_detection.py`, `lexicon_llm_baselines.py` | `stage2_targets/discarded/{lexicon_v2,lexicon_vs_hatexplain_targets,llm_target_span*,baselines}.csv` |
| text, app:disc-stage2 (domain adaptation) | `discarded/hyperparameter_sweep.sh`, `hyperparameter_sweep_summary.py` | `stage2_targets/discarded/xlmr_target_sweep.csv` |
| text, app:disc-stage2 (MLMA in training) | `discarded/mlma_training/`: `run_mlma_crossval.sh` (`mlma_crossval.py`), `mlma_selection_check.py`, `mlma_mention_check.py` | `stage2_targets/discarded/mlma_{crossval,selection_check,mention_check}.csv` |
| text, app:disc-stage2 (translation) | `discarded/translation_robustness.py` | `stage2_targets/discarded/translation_robustness.csv` |

### Stage 3

| Item | Script | Output |
|---|---|---|
| input of stage 4; tab:res-hate (selected, hateful) | `method/run_stage3.sh` (`finetune_xlmr_hate.py`, `run_hate_detection.py`, `build_ensemble.py`) | `models/xlmr_hate_v5cv_fold*`, `models/xlmr_hate_v5ens`, `stage3_hate/<operation>_full.csv`, `stage3_hate/benchmarks/ensemble_corpora.csv` |
| tab:res-hate (stage 2 leaves out) | `benchmarks/discarded_hate.py` | `stage3_hate/benchmarks/discarded_hate*.csv` |
| tab:res-stage3 | `benchmarks/hateday/hateday_prevalence.py`, `cross_validation_evaluate.py` | `stage3_hate/benchmarks/{hateday_prevalence,cv_ap,cv_thresholds}.csv` |
| fig:res-stage3-literature | `plotting/plot_experimental.py` | `stage3_hateday_literature.png`, from `cv_ap.csv` |
| fig:res-stage3-selected | `benchmarks/hateday/calibrated_count_on_selected.py`, then `plotting/plot_experimental.py` | `stage3_hate/cross_validation/calibrated_count_on_selected.csv`, `stage3_count_on_selected.png` |
| text, §res-stage3 (targets left out) | `benchmarks/hateday/hateday_unselected_targets.py` | `stage3_hate/benchmarks/hateday_unselected_targets.csv` |
| tab:res-stage3-external | `benchmarks/external_benchmarks.py` | `stage3_hate/ensemble/{davidson,mhs,borkan,hatecheck_ap}.csv`, `external_scores.parquet` |
| fig:app-stage3-instruments | `benchmarks/external_benchmarks.py`, `benchmarks/davidson_by_model.py`, `discarded/toxicity_vs_hate_davidson.py`, then `plotting/plot_experimental.py` | `stage3_hate/ensemble/davidson.csv`, `stage3_hate/benchmarks/davidson_by_model.csv`, `stage3_hate/discarded/davidson_headtohead.csv`, `stage3_instruments.png` |
| fig:app-stage3-thresholds, and its text | `benchmarks/hateday/cross_validation_evaluate.py`, `threshold_stability.py`, then `plotting/plot_experimental.py` | `stage3_hate/benchmarks/{cv_thresholds,threshold_stability}.csv`, `stage3_thresholds.png` |
| tab:es-stage3-grid | `benchmarks/recipe_sweep.sh`, `recipe_sweep_summary.py` | `stage3_hate/benchmarks/hyperparameter_sweep.csv` |
| tab:es-stage3-perlang, and its text | `discarded/per_language_models.sh`, `per_language_compare.py` | `stage3_hate/discarded/per_language{,_tuned,_sweep}.csv` |
| text, app:disc-stage3 (Detoxify, BERT-HateXplain) | `discarded/toxicity_vs_hate_davidson.py`, `discarded/borkan_bias_metrics.py` | `stage3_hate/discarded/{davidson_headtohead,borkan_bias}.csv` |
| text, app:disc-stage3 (quantification) | `discarded/quantification_check.py` | `stage3_hate/discarded/quantification_transfer_{benchmarks,hateday}_summary.csv` (PACC, other sets), `quantification.csv` |

### Classification fairness

| Item | Script | Output |
|---|---|---|
| tab:res-chain, tab:res-chain-loss | `chain_fairness.py` (runs first, saves the per-post scores) | `classification_fairness/chain_fairness{,_gap}.csv`, `chain_predictions/` |
| tab:res-fairness | `fairness_matrix.py` | `classification_fairness/fairness_matrix{,_groups}.csv` |
| tab:es-stage2-fairness | `target_detection_fairness.py` | `classification_fairness/target_detection_fairness{,_summary}.csv` |
| tab:res-hatecheck, and its text | `hatecheck_by_target.py`, `hatecheck_fairness.py` | `classification_fairness/hatecheck_by_target{,_summary}.csv`, `hatecheck_fairness.csv` |
| tab:res-women | `chain_sensitivity.py` | `classification_fairness/{chain_threshold_sweep,chain_offensive_sensitivity}.csv` |
| tab:fairness-chain-models | `chain_fairness_published_models.py` | `classification_fairness/chain_fairness_published_models{,_gap}.csv` |
| tab:res-target-distribution (recall-corrected) | `recall_corrected_distribution.py` | `classification_fairness/recall_corrected_distribution{,_mhs}.csv` |

### Stage 4

Outputs in `stage4_analysis/<family>/csv/`, named `<operation>_full_<name>.csv`.

| Item | Script | Output |
|---|---|---|
| tab:res-target-distribution | `method/fairness/target_distribution.py` | `fairness/`: `target_distribution`, `target_divergence` |
| fig:res-volume-bands, tab:res-bands | `method/fairness/volume_bands.py` (figure: `--from-csv`) | `fairness/`: `volume_bands`; `<operation>_full_volume_bands.png` |
| tab:res-hostility, fig:res-hostility-range | `method/fairness/hostility_comparisons.py`, then `plotting/plot_hostility_range.py` | `fairness/`: `all_community_vs_control`, `all_between_communities`; `res-hostility-range.png` |
| tab:res-concentration | `method/fairness/concentration_vs_control.py` | `fairness/`: `concentration_vs_control` |
| fig:res-composition, tab:app-mentions-hate | `method/fairness/community_view.py`, then `plotting/plot_composition.py`, `plotting/table_mentions_hate.py` | `fairness/`: `composition`, `hate_rate`, `hate_rate_totals`; `tables/appendix/mentions_hate.tex` |
| the rule of §es-stage4 on differences between groups (no numbers reported) | `method/fairness/target_pairs.py` | `fairness/`: `target_pairs` |
| fig:res-lift | `method/systematic_behaviour/target_lift.py`, then `plotting/plot_target_lift.py` | `systematic_behaviour/`: `target_lift`; `<operation>_target_lift.png` |
| fig:res-assortativity, and its text | `method/systematic_behaviour/assortativity.py`, then `plotting/plot_target_assortativity.py` | `systematic_behaviour/`: `assortativity`; `<operation>_target_assortativity.png` |
| tab:res-core | `method/systematic_behaviour/network_hate_contribution.py` (and `--summary`) | `systematic_behaviour/`: `network_hate_contribution`, `network_hate_contribution_summary.csv` |
| tab:res-network-shape | `method/systematic_behaviour/network_position.py` | `systematic_behaviour/`: `network_position` |
| tab:res-regularity | `method/serial_behaviour/attack_regularity.py` (and `--summary`) | `serial_behaviour/`: `regularity`, `regularity_summary.csv` |
| tab:res-serial | `method/serial_behaviour/time_concentration.py`, `sync_vs_control.py`, `target_spikes.py` | `serial_behaviour/`: `all_full_time_concentration.csv`, `sync_vs_control`, `spikes` |
| fig:res-synchrony, fig:app-synchrony-* | `method/serial_behaviour/target_spikes.py`, then `plotting/plot_synchrony_selected.py` | `synchrony_selected_full.png`, `<operation>_full_synchrony*.png` |
| tab:res-churn, fig:res-over-time, fig:app-over-time-* | `method/serial_behaviour/temporal_targets.py`, then `plotting/plot_targets_over_time_selected.py` | `serial_behaviour/`: `churn`, `*_monthly`; `*_targets_over_time*.png` |
| fig:es-faithfulness, fig:res-words, fig:res-span-communities, fig:app-span-* | `method/run_hate_spans.sh` (`explainability/hate_spans.py`), then `plotting/plot_experimental.py`, `plotting/plot_span_words.py` | `explainability/`: `span_faithfulness`, `span_words`, `span_words_by_community`; the figures |
| tab:es-spans | `benchmarks/explainability/validate_span_attribution.py` | `stage4_analysis/benchmarks/span_attribution/` |
| text, §res-explain (which member explains) | `benchmarks/explainability/span_model_choice.py` | `stage4_analysis/benchmarks/span_model_choice.csv` |
| the glosses of the word figures | `benchmarks/explainability/span_gloss_mt_check.py` | `stage4_analysis/benchmarks/span_glosses_check/` |
| text, §es-stage4 (each test validated) | `benchmarks/synthetic_and_placebo/`: `attack_regularity_synthetic.py`, `sync_vs_control_check.py`, `concentration_vs_control_check.py`; `method/systematic_behaviour/network_hate_contribution.py --synthetic` | `stage4_analysis/benchmarks/*_synthetic*.csv`, `*_placebo.csv` |
| text, §res-stage4 (robustness) | `benchmarks/robustness/cell_robustness.py`, `target_distribution_variants.py` | `stage4_analysis/benchmarks/{cell_robustness,single_group_distribution*,control_in_communities*}.csv` |
| text, §res-stage4 (peak days) | `benchmarks/peak_days.py` | `stage4_analysis/benchmarks/peak_days.csv` |

Not in the map: the launchers (see [Launchers](#launchers)); the libraries `stage1_coordination/method/config.py`,
`stage2_targets/method/{target_model,hatexplain_targets}.py`,
`stage3_hate/method/{ensemble_model,calibrate_thresholds}.py`, `stage4_analysis/method/common.py`,
`stage4_analysis/method/explainability/span_attribution.py` and `plotting/figure_style.py`; and the content-type check
of stage 4, `benchmarks/robustness/content_type_strata.sh` and `content_type_strata_compare.py` (see the end of
[Reproducibility Notes](#reproducibility-notes)).

## Reproducibility Notes

The paper reports the numbers of the runs that produced it. Rerunning the code gives the same results, with these
known differences:

```text
Stage 3, numeric precision   The out-of-fold scores that set the thresholds were computed in bf16, the corpora in fp32.
                             Rescoring the out-of-fold tweets near the threshold in fp32: mean shift +0.0002, sd 0.006,
                             max 0.03; 8 of 373 tweets change side, in both directions; flagged posts change by 0 (en),
                             +2 (es), -1 (ar), -1 (fr), on calibrated counts of 87, 177, 89 and 220.
Stage 2, English thresholds  Tuned on HateXplain validation scored in bf16 during training. Scored in fp32, the same rule
                             keeps 6 of 8 thresholds and gives gay people 0.55 instead of 0.60 (validation F1 0.8068 vs
                             0.8059) and women 0.25 instead of 0.15 (0.5477 vs 0.5426; F1 is flat between 0.15 and 0.25).
                             The saved thresholds are kept as parameters of the model. At 0.25, women would select
                             29-36% fewer English posts and lose 32 of 222 English hateful posts on women; gay people at
                             0.55 would select 12-25% more.
Duplicate post ids           datasets/<operation>_full_posts.csv repeats some ids: venezuela1 7, uae 18 (19 rows),
                             ecuador 57, iran1 11. In venezuela1, uae and iran1 one selected control post (not hateful)
                             is counted twice by stage 3.
Word attributions            The Shapley sampling is now seeded; the paper's numbers (plausibility and faithfulness 0.650,
                             0.012, 0.442, 0.455, and the word lists) come from an unseeded run.
Network shape                centralization_z carries Monte Carlo noise of about 6% at 200 random graphs (median
                             deviation 0.48 across seeds); the paper rounds it to integers.
Assortativity                71 of 151 cells significant, 64 positive. One cell (ecuador, community 626, immigrants) sits
                             at the boundary: its q ranges from 0.040 to 0.050 with the permutation draws (70 and 63 with
                             other draws).
MLMA baseline                The logistic regression was run without a seed (now it takes the script's seed); a rerun
                             moves one language's macro F1 by less than 0.001 (0.3245 vs 0.3253).
Derived lexicon              No script writes lexicon_v2_filtered.csv, the lexicon the paper reports. Rerunning
                             derive_lexicon.py gives 107 terms against its 147, and a mean F1 of 71.9 against 72.4 on
                             the six reported groups of HateXplain test.
Stage 1 partition            Generalized Louvain runs without a seed (see Data).
Stage 3, number of epochs    The average precision of the preliminary six-epoch run (31.9 at the third epoch) comes
                             from an earlier stage-3 model, trained with half of HateDay's random sample and evaluated
                             on the other half, which is not released.
Stage 3, threshold intervals The bootstrap interval of each calibrated threshold now has its own generator. The paper's
                             intervals are unchanged at two decimals; the lower bound for French sits at the boundary
                             (0.560 to 0.568 across seeds).
```

`stage4_analysis/benchmarks/robustness/content_type_strata.sh` and `content_type_strata_compare.py` are not in the
paper. They are kept as the only check on the mix of original posts and retweets: the main coordinated-against-control
tests are rerun inside original posts (with replies) and inside retweets, and the compare script reports which
significant differences keep their sign and significance.
