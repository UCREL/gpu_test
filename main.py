import logging
import math
from enum import Enum
from typing import Any

import datasets
import evaluate
import torch
import typer
from accelerate import Accelerator
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedTokenizerFast,
)
from typing_extensions import Annotated

logger = logging.getLogger(__name__)


class MixedPrecision(str, Enum):
    """
    The mixed precision values that the HuggingFace Accelerator class
    initialization method accepts for the parameter `mixed_precision`:
    https://huggingface.co/docs/accelerate/en/package_reference/accelerator
    """

    NO = "no"
    FP16 = "fp16"
    BF16 = "bf16"


def tokenize_function(
    example: dict[str, list[str]], tokenizer: PreTrainedTokenizerFast
) -> dict[str, list[Any]]:
    """
    Tokenizes two sentences together for the tasks that are sentence pair 
    tasks like paraphrase detection or hypothesis-premise entailment.
    
    A HuggingFace dataset map function to be used in batch mode.

    Args:
        example (dict[str, list[str]]): A dictionary that contains two keys 
            `sentence1` and `sentence2` whereby both will be tokenized together 
            whereby they will be separated with a special token usuall <SEP>.
        tokenizer (PreTrainedTokenizerFast): The tokenizer that will be used to 
            tokenizer the two sentences.
    Returns:
        The tokenized sentences which are represented by the following keys:
        'input_ids', 'token_type_ids', 'attention_mask'.
    """
    tokenized_output = tokenizer(
        example["sentence1"], example["sentence2"], truncation=True
    )
    return tokenized_output


def log_results(
    results: dict[str, float], split_name: str, epoch: int | None = None
) -> None:
    """
    Logs each metric, it's value, and the split it is associated with.

    Args:
        results (dict[str, float]): A dictionary where keys are the name of the 
            metric and the value is the metric value.
        split_name (str): The dataset split associated to the metric, e.g. test
        epoch (int | None): The training epoch associated with the results, if 
            None this will not be logged.
    Returns:
        None
    """
    logger.info("-" * 50)
    for metric, metric_value in results.items():
        logging_string = (
            f"split: {split_name} metric: {metric} value: {metric_value:.4f}"
        )
        if epoch is not None:
            logging_string = f"epoch: {epoch} {logging_string}"
        logger.info(logging_string)
    logger.info("-" * 50)


def main(
    base_model: Annotated[
        str,
        typer.Option(
            help="Base model to train. The default (BAAI/bge-small-en-v1.5) model is only 34 million parameters."
        ),
    ] = "BAAI/bge-small-en-v1.5",
    verbose: Annotated[
        bool, typer.Option(help="If True logging will be verbose")
    ] = False,
    cpu: Annotated[
        bool, typer.Option(help="If True train on CPU only even if GPU is available")
    ] = False,
    mixed_precision: Annotated[
        MixedPrecision, typer.Option(help="Whether to use mixed precision training")
    ] = MixedPrecision.NO,
    epochs: Annotated[int, typer.Option(help="Number of epochs to train for")] = 4,
    batch_size: Annotated[
        int, typer.Option(help="Batch size of the model for training and evaluating")
    ] = 64,
):
    """
    Trains the base model on ~10% of the Google Research PAWS dataset.
    The dataset is a paraphrase dataset that contains 66,000 samples of which
    we only use ~5,000 for training and keep the original validation and test sets
    that contain 8,000 samples each. The dataset can be found here:
    https://huggingface.co/datasets/google-research-datasets/paws and the paper
    here: https://arxiv.org/pdf/1904.01130. We are going to measure the performance
    using accuracy and F1.

    It takes at least 8-15 epochs to start getting F1 scores > 0.6 with the
    default configuration.

    NOTE: If you use the CPU it will be very slow.
    NOTE: This script will download the model, it's tokenizer, and the data 
    required to train the model.
    """

    logging_level = logging.INFO
    if verbose:
        logging_level = logging.DEBUG
    logging.basicConfig(level=logging_level)

    accelerator = Accelerator(cpu=cpu, mixed_precision=mixed_precision.value)

    batch_size = batch_size
    training_samples = 5_000
    validation_samples = 8_000
    test_samples = 8_000

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    raw_datasets = datasets.load_dataset(
        "google-research-datasets/paws", "labeled_final", streaming=True
    )
    train_dataset = raw_datasets["train"].take(training_samples)
    validation_dataset = raw_datasets["validation"]
    test_dataset = raw_datasets["test"]

    dataset_info = datasets.load_dataset_builder(
        "google-research-datasets/paws", "labeled_final"
    )
    dataset_features = dataset_info.info.features
    number_classes = dataset_features["label"].num_classes

    sub_sample_datasets = datasets.IterableDatasetDict(
        {"train": train_dataset, "validation": validation_dataset, "test": test_dataset}
    )

    sub_sample_datasets_tokenized = sub_sample_datasets.map(
        tokenize_function, fn_kwargs={"tokenizer": tokenizer}, batched=True
    )
    formatted_dataset = sub_sample_datasets_tokenized.rename_column("label", "labels")
    training_columns = ["input_ids", "token_type_ids", "attention_mask", "labels"]
    all_columns = list(next(iter(formatted_dataset["train"])).keys())
    columns_to_remove = list(set(all_columns).difference(set(training_columns)))
    formatted_dataset = formatted_dataset.remove_columns(columns_to_remove)

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer, pad_to_multiple_of=8, return_tensors="pt"
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=number_classes
    )
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-5)

    train_dataloader = DataLoader(
        formatted_dataset["train"], batch_size=batch_size, collate_fn=data_collator
    )
    validation_dataloader = DataLoader(
        formatted_dataset["validation"], batch_size=batch_size, collate_fn=data_collator
    )
    test_dataloader = DataLoader(
        formatted_dataset["test"], batch_size=batch_size, collate_fn=data_collator
    )

    train_dataloader, validation_dataloader, test_dataloader, model, optimiser = (
        accelerator.prepare(
            train_dataloader, validation_dataloader, test_dataloader, model, optimiser
        )
    )

    number_epochs = epochs
    number_training_steps_per_epoch = math.ceil(training_samples / batch_size)
    number_validation_steps_per_epoch = math.ceil(validation_samples / batch_size)
    number_test_steps_per_epoch = math.ceil(test_samples / batch_size)
    number_training_steps = number_training_steps_per_epoch * number_epochs

    logger.info(f"Training on device: {accelerator.device}")
    logger.info(f"Training with precision level/type: {accelerator.mixed_precision}")
    logger.info(f"Training with {accelerator.num_processes} CPU processes")
    logger.info(f"Training for {number_epochs} epochs")
    logger.info(f"Training for {number_training_steps:,} steps")

    train_progress_bar = tqdm(range(number_training_steps))
    clf_metrics = evaluate.combine(["accuracy", "f1"])

    for epoch_index in range(number_epochs):
        model.train()
        for batch in train_dataloader:
            outputs = model(**batch)
            loss = outputs.loss
            accelerator.backward(loss)

            optimiser.step()
            optimiser.zero_grad()
            train_progress_bar.update(1)

        validation_progress_bar = tqdm(range(number_validation_steps_per_epoch))
        model.eval()
        with torch.inference_mode(True):
            for batch in validation_dataloader:
                batch_predictions = model(**batch)
                logits = batch_predictions.logits
                label_predictions = torch.argmax(logits, dim=-1).tolist()
                labels = batch.labels.tolist()
                clf_metrics.add_batch(predictions=label_predictions, references=labels)
                validation_progress_bar.update(1)
        validation_progress_bar.clear()
        result = clf_metrics.compute()
        log_results(result, "validation", epoch_index)

    test_progress_bar = tqdm(range(number_test_steps_per_epoch))
    with torch.inference_mode(True):
        for batch in test_dataloader:
            batch_predictions = model(**batch)
            logits = batch_predictions.logits
            label_predictions = torch.argmax(logits, dim=-1).tolist()
            labels = batch.labels.tolist()
            clf_metrics.add_batch(predictions=label_predictions, references=labels)
            test_progress_bar.update(1)
    test_progress_bar.clear()
    result = clf_metrics.compute()
    log_results(result, "test", number_epochs - 1)


if __name__ == "__main__":
    typer.run(main)
