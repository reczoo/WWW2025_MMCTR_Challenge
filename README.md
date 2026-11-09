## WWW2025_MMCTR_Challenge

The MMCTR challenge is organized by the WebConf 2025 EReL@MIR workshop, which contains two sub-tasks: multimodal item embedding and multimodal CTR prediction. The first task centers on developing multimodal representation learning and fusion methods tailored for recommendation tasks, while the second focuses on designing CTR prediction models that effectively utilize embedding features to enhance recommendation accuracy. The two challenge tasks are designed to promote potential solutions with practical value and insights for industrial applications. 


The MMCTR challenge website: https://www.codabench.org/competitions/5372


This baseline is built on top of [FuxiCTR](https://github.com/reczoo/FuxiCTR), a configurable, tunable, and reproducible framework recommended by [the ACM RecSys Conference](https://github.com/ACMRecSys/recsys-evaluation-frameworks) . We open source the baseline solution code to help beginers get familar with FuxiCTR and quickly get started on this task.



### New Updates
+ Note (2026-10-16): We have confirmed that the MicroLens_1M_x1 version contains leaked label information, which led to inflated AUC scores on the leaderboard. We have updated the benchmark dataset to the MicroLens_1M_x2 version. Please use the new version for experiments and submissions.
+ Note (2026-10-16): For the ongoing Research Phase #2, The leaderboard will no longer distinguish between the two sub-tasks and will evaluate all submissions uniformly. Regardless of whether predictions are obtained under Task 1 or Task 2 settings, submissions must use `Task1&2` as the column name and AUC_Task1&2 will be the only metric used for leaderboard ranking. 




### Data Preparation

1. Download the datasets: [MicroLens_1M_x2](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2/files)

2. Unzip the data files to the `data` directory

    ```bash
    cd ~/WWW2025_MMCTR_Challenge/data/
    find -L .

    .
    ./MicroLens_1M_x2
    ./MicroLens_1M_x2/train.parquet
    ./MicroLens_1M_x2/valid.parquet
    ./MicroLens_1M_x2/test_unlabeled.parquet
    ./MicroLens_1M_x2/item_info.parquet
    ./MicroLens_1M_x2/item_raw_feature.parquet
    ```

### Environment

We run the experiments on a P100 GPU server with 16G GPU memory and 750G RAM.

Please set up the environment as follows. 

+ torch==2.13.0
+ fuxictr==2.3.10

```
conda create -n fuxictr python==3.12.3
pip install -r requirements.txt
source activate fuxictr
```

### How to Run

1. Train the model on train and validation sets:

    ```
    python run_param_tuner.py --config config/DIN_microlens_mmctr_tuner_config_01.yaml --gpu 0
    ```

    In this config file, you can tune the hyper-parameters accordingly by specifying hyper-parameters as a list for grid search as follows. You could also modify the hyper-parameters directly, e.g., `net_dropout: 0.2`.

    ```
    embedding_dim: [32, 64]
    embedding_regularizer: [1.e-6, 1.e-7]
    net_regularizer: 0
    net_dropout: 0.1
    dnn_hidden_units: [[1024, 512, 256]]
    din_use_softmax: true
    learning_rate: 1.e-3
    batch_size: 8192
    ```



2. Make predictions on the test set:

    After model training, you can obtain the result file `DIN_microlens_mmctr_tuner_config_01.csv`. Find the best validation AUC from the result csv file, and obtain the corresponding `experiment_id`. Then you can run predictions on the test set.

    ```
    python prediction.py --config config/DIN_microlens_mmctr_tuner_config_01 --expid DIN_MicroLens_1M_x1_XXX --gpu 0
    ```

    After finishing prediction, you can submit the solution file `submission/DIN_MicroLens_1M_x1_XXX.zip`.

3. Make a submission to [the leaderboard](https://www.codabench.org/competitions/5372/#/results-tab).


### Potential Improvements

+ To build the baseline, we simply reuse the DIN model, which is popular for sequential user interest modeling for CTR prediction. We encourage participants to explore some other alternatives for Challenge Task 2.
+ We currently only take extracted text and image embeddings from Bert and CLIP. We encourage participants to explore some new LLMs/MLLMs for multimodal item embedding. Item embedding models can also be trained via sequential modeling or contrastive learning.
+ We only concatenate text and image embeddings and apply PCA for dimensionality reduction. It is interesting to explore other methods for fusing multimodal embedding features.

### Citation
🔥 Please cite the following FuxiCTR paper:

+ Jieming Zhu, Jinyang Liu, Shuai Yang, Qi Zhang, Xiuqiang He. [Open Benchmarking for Click-Through Rate Prediction](https://arxiv.org/abs/2009.05794). *The 30th ACM International Conference on Information and Knowledge Management (CIKM)*, 2021.

  