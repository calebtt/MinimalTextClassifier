# MinimalTextClassifier

A minimal binary text classifier for .NET that runs a fine-tuned DeBERTa model on ONNX Runtime, with Python scripts to fine-tune the model on your own examples.

## What it does

- `MinimalTransformerClassifier` loads an ONNX sequence-classification model plus a SentencePiece tokenizer (`models/spm.model`) and returns a score for a piece of text with `ClassifyText`.
- `train_model.py` fine-tunes `microsoft/deberta-v3-small` for two classes from `positive_examples.txt` and `negative_examples.txt`, then exports and int8-quantizes it to ONNX.
- `Program.cs` is a console harness: it can launch training, loads `deberta_v3_small_fine_tuned_int8.onnx`, and scores every example line against a 0.5 cutoff.
- The sample data trains a classifier that tells apart utterances addressed to a voice assistant by name from sentences that only mention the name. Swap in your own labelled lines for another task.
- `create_onnx_model.py` exports the base DeBERTa model to ONNX without fine-tuning.

## Tech stack

C# on .NET 8, ONNX Runtime (GPU package), `Microsoft.ML.Tokenizers`, Serilog. Python 3 with PyTorch, Hugging Face `transformers` and `datasets`, scikit-learn, and `onnxruntime` quantization.

## Build and run

```bash
pip install torch transformers datasets scikit-learn onnxruntime
dotnet run --project MinimalTextClassifierTrainAndTest.csproj
```

Answer `Y` at the prompt to run training first. Training runs `train_model.py` with `python`, and the program then loads the quantized model and runs the test pass.

## Status

Small working example. The training data is a few hundred lines, and there are no unit tests.
