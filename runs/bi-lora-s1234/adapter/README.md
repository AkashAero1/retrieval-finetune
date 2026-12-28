---
tags:
- sentence-transformers
- sentence-similarity
- feature-extraction
- dense
- generated_from_trainer
- dataset_size:2525
- loss:MultipleNegativesRankingLoss
base_model: sentence-transformers/all-MiniLM-L6-v2
widget:
- source_sentence: default chrome profile names
  sentences:
  - 3. Assuming that you did not add a personal profile to Chrome, you should see
    two profiles; one likely labeled **Person 1** and the other **gitlab.com**.
  - 1. Navigate to the `Profile` tab on your mobile app.
  - "5. Open the encrypted partition.\n\n ```bash\n sudo cryptsetup luksOpen /dev/sdX1\
    \ encrypted_usb # Replace sdX1 with your partition\n ```\n\n - Enter the passphrase\
    \ you set in the previous step."
- source_sentence: spend company money like own
  sentences:
  - 1. Understand that the guidelines of Spending Company Money, especially the part
    about spending it like it is your own money, still applies for all expenses.
  - 1. The company can accommodate custom requests. It is OK to stay longer on your
    trip. However, the extra days will not be covered by the company or customer.
  - 1. Spending Company money includes travel and expenses.
- source_sentence: access request business justification details
  sentences:
  - 1. Public sharing of information (over need-to-know access).
  - "3. Select the following options:\n\n - Who the access is for\n - Permission needed\n\
    \ - Access length\n - Business justification -- \"why\" the access is needed"
  - "2. Open Disk Utility:\n\n - Navigate to Applications > Utilities > Disk Utility,\
    \ or...\n\n - Search for \"Disk Utility\" using Spotlight (press Cmd + Space and\
    \ type \"Disk Utility\")"
- source_sentence: code development standard scope
  sentences:
  - 1. There is a dropdown in the "pay type" column, with the default being Regular.
    There are also options for Overtime, Vacation, Sick, and Bereavement. Choose the
    appropriate pay type for your time.
  - '## Scope


    This standard applies to anyone developing code at GitLab in support of GitLab''s
    production applications. For in depth view of development process, see product
    development flow.'
  - '# Software Development Lifecycle Standard'
- source_sentence: How must customer data be separated within organization accounts?
  sentences:
  - 2. Logically separating customer data by organization account using unique identifiers
    (within an organization account, unique user accounts are supported).
  - "1. Choose a strong passphrase that is:\n\n - At least 12 characters long\n\n\
    \ - A mix of uppercase, lowercase, numbers, and special characters\n\n - Not based\
    \ on easily guessable personal information"
  - 1. Logical segregation of customer data;
pipeline_tag: sentence-similarity
library_name: sentence-transformers
metrics:
- cosine_accuracy@5
- cosine_precision@5
- cosine_recall@5
- cosine_ndcg@10
- cosine_mrr@10
- cosine_map@10
model-index:
- name: SentenceTransformer based on sentence-transformers/all-MiniLM-L6-v2
  results:
  - task:
      type: information-retrieval
      name: Information Retrieval
    dataset:
      name: val
      type: val
    metrics:
    - type: cosine_accuracy@5
      value: 0.9453125
      name: Cosine Accuracy@5
    - type: cosine_precision@5
      value: 0.1890625
      name: Cosine Precision@5
    - type: cosine_recall@5
      value: 0.9453125
      name: Cosine Recall@5
    - type: cosine_ndcg@10
      value: 0.8651091477404756
      name: Cosine Ndcg@10
    - type: cosine_mrr@10
      value: 0.8277147404100527
      name: Cosine Mrr@10
    - type: cosine_map@10
      value: 0.827714740410053
      name: Cosine Map@10
---

# SentenceTransformer based on sentence-transformers/all-MiniLM-L6-v2

This is a [sentence-transformers](https://www.SBERT.net) model finetuned from [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). It maps inputs to a 384-dimensional dense vector space and can be used for semantic textual similarity, semantic search, paraphrase mining, classification, clustering, and more.

## Model Details

### Model Description
- **Model Type:** Sentence Transformer
- **Base model:** [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) <!-- at revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 -->
- **Maximum Sequence Length:** 256 tokens
- **Output Dimensionality:** 384 dimensions
- **Similarity Function:** Cosine Similarity
- **Supported Modality:** Text
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/huggingface/sentence-transformers)
- **Hugging Face:** [Sentence Transformers on Hugging Face](https://huggingface.co/models?library=sentence-transformers)

### Full Model Architecture

```
SentenceTransformer(
  (0): Transformer({'transformer_task': 'feature-extraction', 'modality_config': {'text': {'method': 'forward', 'method_output_name': 'last_hidden_state'}}, 'module_output_name': 'token_embeddings', 'architecture': 'BertModel'})
  (1): Pooling({'embedding_dimension': 384, 'pooling_mode': 'mean', 'include_prompt': True})
  (2): Normalize({'module_input_name': 'sentence_embedding', 'module_output_name': 'sentence_embedding'})
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```
Then you can load this model and run inference.
```python
from sentence_transformers import SentenceTransformer

# Download from the 🤗 Hub
model = SentenceTransformer("sentence_transformers_model_id")
# Run inference
queries = [
    'How must customer data be separated within organization accounts?',
]
documents = [
    '2. Logically separating customer data by organization account using unique identifiers (within an organization account, unique user accounts are supported).',
    '1. Logical segregation of customer data;',
    '1. Choose a strong passphrase that is:\n\n - At least 12 characters long\n\n - A mix of uppercase, lowercase, numbers, and special characters\n\n - Not based on easily guessable personal information',
]
query_embeddings = model.encode_query(queries)
document_embeddings = model.encode_document(documents)
print(query_embeddings.shape, document_embeddings.shape)
# [1, 384] [3, 384]

# Get the similarity scores for the embeddings
similarities = model.similarity(query_embeddings, document_embeddings)
print(similarities)
# tensor([[0.7767, 0.4912, 0.1114]])
```

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

## Evaluation

### Metrics

#### Information Retrieval

* Dataset: `val`
* Evaluated with [<code>InformationRetrievalEvaluator</code>](https://sbert.net/docs/package_reference/sentence_transformer/evaluation.html#sentence_transformers.sentence_transformer.evaluation.InformationRetrievalEvaluator)

| Metric             | Value      |
|:-------------------|:-----------|
| cosine_accuracy@5  | 0.9453     |
| cosine_precision@5 | 0.1891     |
| cosine_recall@5    | 0.9453     |
| **cosine_ndcg@10** | **0.8651** |
| cosine_mrr@10      | 0.8277     |
| cosine_map@10      | 0.8277     |

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 2,525 training samples
* Columns: <code>anchor</code>, <code>positive</code>, and <code>negative</code>
* Approximate statistics based on the first 100 samples:
  |          | anchor                                                                            | positive                                                                             | negative                                                                            |
  |:---------|:----------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------|
  | type     | string                                                                            | string                                                                               | string                                                                              |
  | modality | text                                                                              | text                                                                                 | text                                                                                |
  | details  | <ul><li>min: 6 tokens</li><li>mean: 11.87 tokens</li><li>max: 21 tokens</li></ul> | <ul><li>min: 35 tokens</li><li>mean: 112.06 tokens</li><li>max: 256 tokens</li></ul> | <ul><li>min: 10 tokens</li><li>mean: 68.14 tokens</li><li>max: 256 tokens</li></ul> |
* Samples:
  | anchor                                                                                  | positive                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | negative                                                                                                                                                                                                                                                                                                                                            |
  |:----------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
  | <code>What screen reader options are available for accommodation requests?</code>       | <code>### Accommodation Tools<br><br>GitLab provides a range of accessibility and accommodation tools designed to support team members and ensure an inclusive, productive work environment.<br><br>The following table lists accessibility solutions that can be requested as needed.<br><br>\| **Solution Name** \| **Category** \| **Availability** \|<br>\|\|\|\|<br>\| Hearing Aids \| Hearing Aids \| Accommodation \|<br>\| Humanware Braile Devices \| Braile Device \| Accommodation \|<br>\| Humanware Magnifier \| Magnifier \| Accommodation \|<br>\| Be My Eyes \| Screen Reader \| Accommodation \|<br>\| TapTapSee \| Screen Reader \| Accommodation \|<br>\| Lookout By Google \| Screen Reader \| Accommodation \|<br>\| Seeing AI \| Screen Reader \| Accommodation \|<br>\| Supersense \| Screen Reader \| Accommodation \|<br>\| Cash Reader \| Screen Reader \| Accommodation \|<br>\| AccessNote \| Screen Reader \| Accommodation \|<br>\| Big Digital Clock \| Screen Reader \| Accommodation \|<br>\| Aipoly Vision \| Screen Reader \| Accommodation \|<br>\| My Vision Helper \| Screen Reader \| Accommodation \|</code> | <code>### Access & Accommodations<br><br>Team members can explore available adjustments, assistive tools, and country-specific processes through the following resources:<br><br>- Accessibility & Accommodations Handbook<br>- Global Accessibility and Accommodations Policy<br>- Contact **Team Member Relations** via Compass<br><br>---</code> |
  | <code>available screen reader accommodation tools</code>                                | <code>### Accommodation Tools<br><br>GitLab provides a range of accessibility and accommodation tools designed to support team members and ensure an inclusive, productive work environment.<br><br>The following table lists accessibility solutions that can be requested as needed.<br><br>\| **Solution Name** \| **Category** \| **Availability** \|<br>\|\|\|\|<br>\| Hearing Aids \| Hearing Aids \| Accommodation \|<br>\| Humanware Braile Devices \| Braile Device \| Accommodation \|<br>\| Humanware Magnifier \| Magnifier \| Accommodation \|<br>\| Be My Eyes \| Screen Reader \| Accommodation \|<br>\| TapTapSee \| Screen Reader \| Accommodation \|<br>\| Lookout By Google \| Screen Reader \| Accommodation \|<br>\| Seeing AI \| Screen Reader \| Accommodation \|<br>\| Supersense \| Screen Reader \| Accommodation \|<br>\| Cash Reader \| Screen Reader \| Accommodation \|<br>\| AccessNote \| Screen Reader \| Accommodation \|<br>\| Big Digital Clock \| Screen Reader \| Accommodation \|<br>\| Aipoly Vision \| Screen Reader \| Accommodation \|<br>\| My Vision Helper \| Screen Reader \| Accommodation \|</code> | <code>### Access & Accommodations<br><br>Team members can explore available adjustments, assistive tools, and country-specific processes through the following resources:<br><br>- Accessibility & Accommodations Handbook<br>- Global Accessibility and Accommodations Policy<br>- Contact **Team Member Relations** via Compass<br><br>---</code> |
  | <code>Which Slack channel should employees visit to request accommodation tools?</code> | <code>Digital Clock \| Screen Reader \| Accommodation \|<br>\| Aipoly Vision \| Screen Reader \| Accommodation \|<br>\| My Vision Helper \| Screen Reader \| Accommodation \| If you need access to any of these tools, please reach out in the `#enterprise-applications` Slack channel for assistance. The Enterprise Team will then coordinate with Team Member Relations team (TMR) for any accommodation-related requests.</code>                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | <code>## How to Attend (for Team Members)<br><br>Invitations will be posted in Slack to team members located within a 60-minute radius of an event.<br>To join, RSVP in the Slack thread and come ready to connect and share.<br><br>---</code>                                                                                                     |
* Loss: [<code>MultipleNegativesRankingLoss</code>](https://sbert.net/docs/package_reference/sentence_transformer/losses.html#multiplenegativesrankingloss) with these parameters:
  ```json
  {
      "scale": 20.0,
      "similarity_fct": "cos_sim",
      "gather_across_devices": false,
      "directions": [
          "query_to_doc"
      ],
      "partition_mode": "joint",
      "hardness_mode": null,
      "hardness_strength": 0.0
  }
  ```

### Training Hyperparameters
#### Non-Default Hyperparameters

- `per_device_train_batch_size`: 32
- `learning_rate`: 0.0003
- `warmup_steps`: 0.1
- `weight_decay`: 0.01
- `fp16`: True
- `load_best_model_at_end`: True
- `seed`: 1234
- `data_seed`: 1234
- `batch_sampler`: no_duplicates

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `per_device_train_batch_size`: 32
- `num_train_epochs`: 3
- `max_steps`: -1
- `learning_rate`: 0.0003
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: None
- `warmup_steps`: 0.1
- `optim`: adamw_torch_fused
- `optim_args`: None
- `weight_decay`: 0.01
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `optim_target_modules`: None
- `gradient_accumulation_steps`: 1
- `average_tokens_across_devices`: True
- `max_grad_norm`: 1.0
- `label_smoothing_factor`: 0.0
- `bf16`: False
- `fp16`: True
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `activation_checkpointing`: False
- `activation_checkpointing_kwargs`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `use_cache`: False
- `neftune_noise_alpha`: None
- `torch_empty_cache_steps`: None
- `auto_find_batch_size`: False
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `include_num_input_tokens_seen`: no
- `log_level`: passive
- `log_level_replica`: warning
- `disable_tqdm`: False
- `project`: huggingface
- `trackio_space_id`: None
- `trackio_bucket_id`: None
- `trackio_static_space_id`: None
- `per_device_eval_batch_size`: 8
- `prediction_loss_only`: True
- `eval_on_start`: False
- `eval_do_concat_batches`: True
- `eval_use_gather_object`: False
- `eval_accumulation_steps`: None
- `include_for_metrics`: []
- `batch_eval_metrics`: False
- `save_only_model`: False
- `save_on_each_node`: False
- `enable_jit_checkpoint`: False
- `push_to_hub`: False
- `hub_private_repo`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_always_push`: False
- `hub_revision`: None
- `load_best_model_at_end`: True
- `ignore_data_skip`: False
- `restore_callback_states_from_checkpoint`: False
- `full_determinism`: False
- `seed`: 1234
- `data_seed`: 1234
- `use_cpu`: False
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `parallelism_config`: None
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `dataloader_prefetch_factor`: None
- `dataloader_multiprocessing_context`: None
- `dataloader_in_order`: True
- `remove_unused_columns`: True
- `label_names`: None
- `train_sampling_strategy`: random
- `length_column_name`: length
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `ddp_static_graph`: None
- `ddp_backend`: None
- `ddp_timeout`: 1800
- `fsdp`: None
- `fsdp_config`: None
- `deepspeed`: None
- `debug`: []
- `skip_memory_metrics`: True
- `do_predict`: False
- `resume_from_checkpoint`: None
- `local_rank`: -1
- `prompts`: None
- `batch_sampler`: no_duplicates
- `multi_dataset_batch_sampler`: proportional
- `router_mapping`: {}
- `learning_rate_mapping`: {}
- `warmup_ratio`: None

</details>

### Training Logs
| Epoch   | Step    | Training Loss | val_cosine_ndcg@10 |
|:-------:|:-------:|:-------------:|:------------------:|
| -1      | -1      | -             | 0.7550             |
| 0.2532  | 20      | 0.4275        | -                  |
| 0.5063  | 40      | 0.2432        | -                  |
| 0.7595  | 60      | 0.2412        | -                  |
| 1.0     | 79      | -             | 0.8627             |
| 1.0127  | 80      | 0.1821        | -                  |
| 1.2658  | 100     | 0.1438        | -                  |
| 1.5190  | 120     | 0.1763        | -                  |
| 1.7722  | 140     | 0.1488        | -                  |
| **2.0** | **158** | **-**         | **0.8651**         |
| 2.0253  | 160     | 0.1346        | -                  |
| 2.2785  | 180     | 0.1141        | -                  |
| 2.5316  | 200     | 0.1165        | -                  |
| 2.7848  | 220     | 0.1232        | -                  |
| 3.0     | 237     | -             | 0.8638             |
| -1      | -1      | -             | 0.8651             |

* The bold row denotes the saved checkpoint.

### Training Time
- **Training**: 1.9 minutes
- **Evaluation**: 35.4 seconds
- **Total**: 2.5 minutes

### Framework Versions
- Python: 3.12.3
- Sentence Transformers: 6.3.0
- Transformers: 5.27.1
- PyTorch: 2.16.0+cu132
- Accelerate: 1.16.0
- Datasets: 5.2.0
- Tokenizers: 0.23.3

## Additional Resources

- [Training and Finetuning Embedding Models with Sentence Transformers](https://huggingface.co/blog/train-sentence-transformers): the end-to-end guide for training or finetuning Sentence Transformer models.
- [Introduction to Matryoshka Embedding Models](https://huggingface.co/blog/matryoshka): variable-size embeddings that can be truncated with minimal quality loss.
- [Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper Retrieval](https://huggingface.co/blog/embedding-quantization): post-training compression of embedding vectors.
- [Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/multimodal-sentence-transformers): use text, image, audio, and video models through the same API.
- [Training and Finetuning Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-multimodal-sentence-transformers): train multimodal embedding models, with a Visual Document Retrieval walkthrough.

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

#### MultipleNegativesRankingLoss
```bibtex
@misc{oord2019representationlearningcontrastivepredictive,
      title={Representation Learning with Contrastive Predictive Coding},
      author={Aaron van den Oord and Yazhe Li and Oriol Vinyals},
      year={2019},
      eprint={1807.03748},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/1807.03748},
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->