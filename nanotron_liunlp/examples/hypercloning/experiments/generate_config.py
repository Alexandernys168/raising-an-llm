import os

from nanotron.config import (
    AdamWOptimizerArgs,
    CheckpointsArgs,
    Config,
    DataArgs,
    DatasetStageArgs,
    GeneralArgs,
    HyperCloningInit,
    LlamaConfig,
    LoggingArgs,
    LRSchedulerArgs,
    ModelArgs,
    OptimizerArgs,
    ParallelismArgs,
    PretrainDatasetsArgs,
    RandomInit,
    TokenizerArgs,
    TokensArgs,
)

num_training_steps = 10000
steps_per_data_stage = 1599
checkpoints_path = "./checkpoints/experiments/data_bucket_Original_Sorted/x2_x2_x2_x2/4th"
checkpoint_interval = 1000
wandb_project = "hypercloning_experiments"
wandb_run_name = "x2_x2_x2_x2_4th_data_bucket_Original"

model_config = LlamaConfig(
    lm_head_normalization_factor=8,
    bos_token_id=2,
    eos_token_id=3,
    hidden_act="silu",
    hidden_size=384,
    initializer_range=0.02,
    intermediate_size=1280,
    max_position_embeddings=1024,
    num_attention_heads=16,
    num_hidden_layers=12,
    num_key_value_heads=8,
    pad_token_id=0,
    pretraining_tp=1,
    rms_norm_eps=1e-05,
    rope_scaling=None,
    tie_word_embeddings=True,
    use_cache=True,
    vocab_size=8192,
)

# Uncomment either of these and modify accordingly depending on
# what initialization method you want to use.

# init_method = RandomInit(std=0.025)

init_method = HyperCloningInit(
    path="checkpoints/experiments/data_bucket_Original_Sorted/x2_x2_x2_x2/3rd/10000",
    up_projection_cloning_factor=2,
    embedding_dimension_cloning_factor=2,
    snr_db=5,
)

learning_rate = LRSchedulerArgs(
    learning_rate=0.0005, 
    lr_warmup_steps=2, 
    lr_warmup_style="linear", 
    lr_decay_style="cosine", 
    lr_decay_steps=num_training_steps,
    min_decay_lr=0.0005,
)

optimizer = OptimizerArgs(
    zero_stage=0,
    weight_decay=0.01,
    clip_grad=1.0,
    accumulate_grad_in_fp32=True,
    learning_rate_scheduler=learning_rate,
    optimizer_factory=AdamWOptimizerArgs(
        adam_eps=1e-08,
        adam_beta1=0.9,
        adam_beta2=0.95,
        torch_adam_is_fused=True,
    ),
)

parallelism = ParallelismArgs(
    dp=1,
    pp=1,
    tp=1,
    pp_engine="1f1b",
    tp_mode="REDUCE_SCATTER",
    tp_linear_async_communication=True,
)

tokens = TokensArgs(
    sequence_length=1024, 
    train_steps=num_training_steps, 
    micro_batch_size=10, 
    batch_accumulation_per_replica=1,
    limit_test_batches=0,
    limit_val_batches=0,
    val_check_interval=-1,
)

data_stages = []
for i, training_step in enumerate(range(1, num_training_steps, steps_per_data_stage)):
    epoch_num = i+1
    data_stages.append(DatasetStageArgs(
        name="Epoch " + str(epoch_num),
        start_training_step=training_step,
        data=DataArgs(
            dataset=PretrainDatasetsArgs(
                dataset_overwrite_cache=False,
                dataset_processing_num_proc_per_process=12,
                hf_dataset_config_name=None,
                hf_dataset_or_datasets="Raising-an-llm/babylm-10m-easy-medium-hard-sorted",
                hf_dataset_splits="train",
                text_column_name="text",
                #filter_args
            ),
            seed=epoch_num,
            num_loading_workers=1,
        ),
    ))

seed = 42
config = Config(
    general=GeneralArgs(
        project=wandb_project, 
        run=wandb_run_name + "_%date_%jobid", 
        seed=seed
    ),
    checkpoints=CheckpointsArgs(
        checkpoints_path=checkpoints_path, 
        checkpoint_interval=checkpoint_interval
    ),
    parallelism=parallelism,
    model=ModelArgs(
        init_method=init_method, 
        model_config=model_config
    ),
    tokenizer=TokenizerArgs("./tokenizer/artifacts/"),
    optimizer=optimizer,
    logging=LoggingArgs(),
    tokens=tokens,
    data_stages=data_stages,
    profiler=None,
)

if __name__ == "__main__":
    dir = os.path.dirname(__file__)
    config.save_as_yaml(f"{dir}/4th.yaml")
